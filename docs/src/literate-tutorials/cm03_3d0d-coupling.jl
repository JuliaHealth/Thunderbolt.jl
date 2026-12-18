# # [Mechanics Tutorial 3: Coupling with Lumped Blood Circuits](@id mechanics-tutorial_3d0dcoupling)
# ![Pressure Volume Loop](3d0d-pv-loop.gif)
#
# This tutorial shows how to couple 3d chamber models with 0d fluid models.
#
# ## Introduction
#
# In this tutorial we will reproduce a simplified version of the model presented by [RegSalAfrFedDedQar:2022:cem](@citet).
#
# !!! warning
#     The API for 3D-0D coupling is work in progress and is hence subject to potential breaking changes.
#
# ## Commented Program
# We start by loading Thunderbolt and LinearSolve to use a custom direct solver of our choice.
using Thunderbolt, LinearSolve
# Finally, we try to approach a valid initial state by solving a simpler model first.
using OrdinaryDiffEqTsit5, OrdinaryDiffEqOperatorSplitting

fluid_model_init = RSAFDQ2022LumpedCicuitModel()
u0 = zeros(Thunderbolt.num_states(fluid_model_init))
Thunderbolt.default_initial_state!(u0, fluid_model_init)
prob = ODEProblem((du, u, p, t) -> Thunderbolt.lumped_driver!(du, u, t, [], p), u0, (0.0, 100*fluid_model_init.THB), fluid_model_init)
sol = solve(prob, Tsit5())
# #plot(sol, idxs=[1,2,3,4], tspan=(99*fluid_model_init.THB, 100*fluid_model_init.THB))

## Precomputed initial guess
u₀fluid = sol.u[end]
@info "Total blood volume: $(sum(u₀fluid[1:4])) + $(fluid_model_init.Csysₐᵣ*u₀fluid[5]) + $(fluid_model_init.Csysᵥₑₙ*u₀fluid[6]) + $(fluid_model_init.Cpulₐᵣ*u₀fluid[7]) + $(fluid_model_init.Cpulᵥₑₙ*u₀fluid[8])"

# We now generate the mechanical subproblem as in the [first tutorial](@ref mechanics-tutorial_simple-active-stress)
scaling_factor = 3.7;
# !!! warning
#     Tuning parameter until all bugs are fixed in this tutorial :)
mesh = generate_ideal_lv_mesh(16,4,19;
    inner_radius = scaling_factor*0.7,
    outer_radius = scaling_factor*1.0,
    longitudinal_upper = 0.4,
    apex_inner = scaling_factor* 1.3,
    apex_outer = scaling_factor*1.5,
    with_valvular_plane = true,
)

coordinate_system = compute_lv_coordinate_system(mesh; subdomains = ["myocardium"])
microstructure    = create_microstructure_model(
    coordinate_system,
    LagrangeCollection{1}()^3,
    ODB25LTMicrostructureParameters();
    subdomains = ["myocardium"],
);
passive_material_model = Guccione1991PassiveModel()
active_material_model  = Guccione1993ActiveModel()
function calcium_profile_function(x::LVCoordinate,t_global)
    linear_interpolation(t,y1,y2,t1,t2) = y1 + (t-t1) * (y2-y1)/(t2-t1)
    ca_peak(x)                          = 1.0
    t = t_global % 800.0
    if 0 ≤ t ≤ 120.0
        return linear_interpolation(t,        0.0, ca_peak(x),   0.0, 120.0)
    elseif t ≤ 272.0
        return linear_interpolation(t, ca_peak(x),        0.0, 120.0, 272.0)
    else
        return 0.0
    end
end
calcium_field = AnalyticalCoefficient(
    calcium_profile_function,
    coordinate_system,
)
sarcomere_model = CaDrivenInternalSarcomereModel(ConstantStretchModel(), calcium_field)
active_stress_model = ActiveStressModel(
    passive_material_model,
    active_material_model,
    sarcomere_model,
    microstructure,
)
weak_boundary_conditions = (RobinBC(1.0, "Epicardium"),NormalSpringBC(100.0, "Base"))
solid_model = QuasiStaticModel(:displacement, active_stress_model, weak_boundary_conditions);
# The mesh was generated with a valvular plane, a meshed cap closing the basal orifice, so that the
# chamber volume is the divergence-theorem integral over a *closed* surface and stays the cavity
# volume however the base moves. The cap stands for the closed mitral valve together with its
# annulus, and the chamber pressure of the coupler below acts on its ventricular face, so it has to
# carry that pressure without bulging: it is a *stiff* isotropic closure, `α = 16000` giving a
# Young's modulus of about 80 MPa, four orders of magnitude above the myocardial small-strain shear
# modulus -- a fibrous rather than a muscular structure. At peak systolic pressure (≈ 14.6 kPa here)
# that holds the cap's deflection relative to the annulus ring to ≈ 1.3 % of the cavity radius.
#
# `mpU` is set equal to `α`, i.e. a Poisson ratio of ≈ 0.29: the cap is a closure and not tissue, so
# there is no reason to make it nearly incompressible, and a compressible one spares the single
# element the plate is thick from volumetric locking. There is no active stress and no
# microstructure.
#
# !!! warning
#     A cap at tissue stiffness is by far the most compliant part of the chamber. It then takes up
#     the volume change that the wall should be doing, and the ventricle never builds systolic
#     pressure at all -- the mitral valve of the 0D circuit stays open and the chamber just fills.
valvular_plane_model = QuasiStaticModel(
    :displacement,
    PK1Model(
        BioNeoHookean(; α = 16000.0, mpU = SimpleCompressionPenalty(16000.0)),
        NoMicrostructureModel(),
    ),
);

# The solid model is now couple with the circuit model by adding a Lagrange multipliers constraining the 3D chamber volume to match the chamber volume in the 0D model.
fluid_model = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false)
coupler = LumpedFluidSolidCoupler(
    [
        ChamberVolumeCoupling(
            "LVChamberSurface",
            :Vₗᵥ,
            :pₗᵥ,
            :pₗᵥ,
        )
    ],
    :displacement,
)
# The structural model is keyed by the subdomain it lives on, exactly as for an uncoupled mechanics
# problem. Note that the subdomain map goes *inside* the coupled model: `RSAFDQ2022Split` annotates
# the whole 3D-0D problem, so it is not itself something that lives on a subdomain. The cap is a
# subdomain of the coupled problem like the wall is: the tying facets are the whole closed surface,
# so the chamber pressure acts on the cap too and the coupler is added to both models.
coupled_model = RSAFDQ2022Model(
    Dict("myocardium" => solid_model, "valvular-plane" => valvular_plane_model),
    fluid_model,
    coupler,
);
# !!! todo
#     Once we figure out a nicer way to do this we should add more detailed docs here.

# Now we semidiscretize the model spatially as usual with finite elements and annotate the model with a stable split.
# There is no Dirichlet condition: the epicardial Robin spring already pins every rigid body mode,
# and the base is left to the pericardial spring above rather than clamped, because the cap is what
# makes the chamber volume well defined while the base moves.
spatial_discretization_method = FiniteElementDiscretization(
    Dict(:displacement => LagrangeCollection{1}()^3),
)
splitform = semidiscretize(
    RSAFDQ2022Split(coupled_model),
    spatial_discretization_method,
    mesh,
)

dt₀ = 1.0
dtvis = 10.0
tspan = (0.0, 3*800.0)
# This speeds up the CI #hide
tspan = (0.0, 10.0);    #hide

# The remaining code is very similar to how we use SciML solvers. The 3D-0D operator assembles
# into a block matrix, structural block and chamber-pressure block, so the inner solver is a
# Schur complement solve around a factorization of the structural block.
chamber_solver = HomotopyPathSolver(
    NewtonRaphsonSolver(;
        max_iter=10,
        tol=1e-2,
        inner_solver=SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization())
    )
)
blood_circuit_solver = Tsit5()
timestepper = LieTrotterGodunov((chamber_solver, blood_circuit_solver))

# The coupled problem publishes every quantity it holds by name, so the pre-paced circuit state can be
# transferred one state at a time instead of by slicing the solution vector.
u₀ = create_initial_condition(splitform)
for (sym, val) in zip(Thunderbolt.state_symbols(fluid_model), u₀fluid)
    setvariable!(u₀, splitform, sym, val)
end
# !!! tip
#     `solution_variable_names(splitform)` lists what is available here: the displacement field, the
#     chamber pressure `:pₗᵥ` introduced by the coupler, and the twelve circuit states.

problem = OperatorSplittingProblem(splitform, u₀, tspan)
integrator = init(problem, timestepper, dt=dt₀, verbose=true; dtmax=10.0);

## f2 = Figure()
## axs = [
##     Axis(f2[1, 1], title="LV"),
##     Axis(f2[1, 2], title="RV"),
##     Axis(f2[2, 1], title="LA"),
##     Axis(f2[2, 2], title="RA")
## ]

## vlv = Observable(Float64[])
## plv = Observable(Float64[])

## vrv = Observable(Float64[])
## prv = Observable(Float64[])

## vla = Observable(Float64[])
## pla = Observable(Float64[])

## vra = Observable(Float64[])
## pra = Observable(Float64[])

## lines!(axs[1], vlv, plv)
## lines!(axs[2], vrv, prv)
## lines!(axs[3], vla, pla)
## lines!(axs[4], vra, pra)
## for i in 1:4
##     xlims!(axs[1], 0.0, 180.0)
##     ylims!(axs[1], 0.0, 180.0)
## end
## display(f2)
# !!! todo
#     recover online visualization of the pressure volume loop

# Now we can finally solve the coupled problem in time.
# The displacement field and the chamber quantities are all reached by name, so the loop never touches
# the internals of the split. The descriptor is looked up once, outside the loop.
io = ParaViewWriter("CM03_3d0d-coupling");
displacement = solution_variable(splitform, :displacement)
for (u, t) in TimeChoiceIterator(integrator, tspan[1]:dtvis:tspan[2])
    store_timestep!(io, t, mesh) do file
        Thunderbolt.store_timestep_field!(file, t, u, displacement)
    end

    ## The chamber pressure is a genuine unknown of the coupled problem, and the chamber volume is a
    ## state of the 0D circuit, so both can simply be read out by name.
    ## Note that `:Vₗᵥ` is the *0D* volume; the tying constrains it to match the 3D chamber volume at
    ## convergence, but the two differ along the homotopy path.
    @info "$t: pₗᵥ = $(getvariable(u, splitform, :pₗᵥ)), Vₗᵥ = $(getvariable(u, splitform, :Vₗᵥ))"
    ## if t > 0.0
    ##     append!(vlv.val, getvariable(u, splitform, :Vₗᵥ))
    ##     append!(plv.val, getvariable(u, splitform, :pₗᵥ))
    ##     notify(vlv)
    ##     notify(plv)
    ## end
    ## TODO plot other chambers
end
# ## Monolithic alternative
# Without the `RSAFDQ2022Split` annotation the same model is discretized into one problem, in which
# the chamber pressure and the states of the circuit are unknowns next to the displacement. The
# coupling is then resolved within every time step instead of being lagged by one.
monolithicform = semidiscretize(coupled_model, spatial_discretization_method, mesh)
# The volume of the chamber is now a constraint between two unknowns of one problem, so it has to
# hold initially. The default initial condition starts the circuit from the volume of the mesh, and
# the remaining circuit states are taken from the pre-paced state.
u₀ = create_initial_condition(monolithicform)
for (sym, val) in zip(Thunderbolt.state_symbols(fluid_model), u₀fluid)
    sym == :Vₗᵥ || setvariable!(u₀, monolithicform, sym, val)
end
# The circuit is integrated in time within this problem, so it is stepped by a time integrator
# instead of by load stepping. The linear solver again eliminates the unknowns outside the mesh
# around a factorization of the structural block.
monolithic_solver = BackwardEulerSolver(;
    inner_solver = NewtonRaphsonSolver(;
        max_iter = 10,
        tol = 1e-2,
        inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
    ),
)
monolithic_problem = QuasiStaticProblem(monolithicform, u₀, tspan)
monolithic_integrator = init(monolithic_problem, monolithic_solver, dt = dt₀, verbose = true);
for (u, t) in TimeChoiceIterator(monolithic_integrator, tspan[1]:dtvis:tspan[2])
    @info "$t: pₗᵥ = $(getvariable(u, monolithicform, :pₗᵥ)), Vₗᵥ = $(getvariable(u, monolithicform, :Vₗᵥ))"
end

# !!! tip
#     If you want to see more details of the solution process launch Julia with Thunderbolt as debug module:
#     ```
#     JULIA_DEBUG=Thunderbolt julia --project --threads=auto my_simulation_runner.jl
#     ```

#md # ## References
#md # ```@bibliography
#md # Pages = ["cm03_3d0d-coupling.md"]
#md # Canonical = false
#md # ```

#md # ## [Plain program](@id mechanics-tutorial_3d0dcoupling-plain-program)
#md #
#md # Here follows a version of the program without any comments.
#md # The file is also available here: [`cm03_3d0d-coupling.jl`](cm03_3d0d-coupling.jl).
#md #
#md # ```julia
#md # @__CODE__
#md # ```
