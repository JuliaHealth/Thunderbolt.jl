using Test, Thunderbolt, OrdinaryDiffEqTsit5, OrdinaryDiffEqOperatorSplitting
using LinearSolve
using OrdinaryDiffEqNonlinearSolve
using ModelingToolkit
using SciCompDSL
using DynamicQuantities
# Named rather than `using`d: the MTK stack in this module exports a lot, and an explicit import
# cannot become ambiguous with it.
import BlockArrays: BlockMatrix, blocklengths, blocks
import SciMLIterators: TimeChoiceIterator
import SparseArrays: SparseMatrixCSC, nnz, nzrange, rowvals
import Tensors: Tensors, Tensor, det, tdot, tr, ⊗
include(joinpath(@__DIR__, "..", "testfixtures.jl"))

# The 3D-0D coupled path, whole and in pieces.
#
# The transient solves below assert that the coupled problem converges, which a wrong Jacobian or a
# dropped coupling term can survive. The operator testsets after them pin the structure the solver
# rests on -- the dof layout, the tying-facet coverage, the coupling sparsity, the chamber-volume
# identities and the analytic tying tangent -- on the very same model, at a state that is
# deliberately not a solution.

function calcium_profile_function(x::LVCoordinate, t_global)
    linear_interpolation(t, y1, y2, t1, t2) = y1 + (t-t1) * (y2-y1)/(t2-t1)
    ca_peak(x)                              = 1.0
    t                                       = t_global % 800.0
    if 0 ≤ t ≤ 120.0
        return linear_interpolation(t, 0.0, ca_peak(x), 0.0, 120.0)
    elseif t ≤ 272.0
        return linear_interpolation(t, ca_peak(x), 0.0, 120.0, 272.0)
    else
        return 0.0
    end
end

# The volume buffer of the term closing the chamber rows of the split's 3D function.
prescribed_volumes(f) = Thunderbolt._algebraic_term(f.integrator, f.dh).volumes

# The single-chamber ideal LV, built once and shared by every testset in this file: what the operator
# testsets pin is then the model that is solved, not a look-alike.
scaling_factor = 3.9
ideal_lv_mesh = generate_ideal_lv_mesh(
    6,
    1,
    2;
    inner_radius        = scaling_factor * 0.7,
    outer_radius        = scaling_factor * 1.0,
    longitudinal_upper  = 0.4,
    apex_inner          = scaling_factor * 1.3,
    apex_outer          = scaling_factor * 1.5,
    with_valvular_plane = true,
)
ideal_lv_cs = compute_lv_coordinate_system(ideal_lv_mesh; subdomains = ["myocardium"])
ideal_lv_constitutive_model = ActiveStressModel(
    Guccione1991PassiveModel(),
    SimpleActiveStress(),
    Thunderbolt.CaDrivenInternalSarcomereModel(
        PelceSunLangeveld1995Model(),
        AnalyticalCoefficient(calcium_profile_function, ideal_lv_cs),
    ),
    create_microstructure_model(
        ideal_lv_cs,
        LagrangeCollection{1}()^3,
        ODB25LTMicrostructureParameters(αendo = deg2rad(80.0), αepi = deg2rad(-65.0));
        subdomains = ["myocardium"],
    ),
)

"""
    ideal_lv_3d0d_form(fluid_model, coupler; material = ideal_lv_constitutive_model, fqrcs, split = true)

The semidiscretized 3D-0D problem on `ideal_lv_mesh`, as operator split or as one monolithic problem.
The boundary conditions and the valvular plane are fixed; the material, the circuit and the coupling
that ties it to the chamber surface are what vary between call sites.
"""
function ideal_lv_3d0d_form(
    fluid_model,
    coupler;
    material = ideal_lv_constitutive_model,
    fqrcs = Dict{Symbol, Any}(),
    split = true,
)
    # No Dirichlet condition: the epicardial Robin spring pins the rigid body modes, and the base is
    # left free to move -- the valvular plane is what keeps the chamber volume well defined then.
    solid_model =
        QuasiStaticModel(:d, material, (RobinBC(0.1, "Epicardium"), NormalSpringBC(0.1, "Base")))
    # The cap closing the basal orifice: a stiff isotropic closure that carries the chamber pressure
    # on its ventricular face without bulging, compressible so the single element it is thick does
    # not lock. Same parameters as the `cm03_3d0d-coupling` tutorial, which states the contract.
    valvular_plane_model = QuasiStaticModel(
        :d,
        PK1Model(
            BioNeoHookean(; α = 16000.0, mpU = SimpleCompressionPenalty(16000.0)),
            NoMicrostructureModel(),
        ),
    )
    coupled_model = RSAFDQ2022Model(
        Dict("myocardium" => solid_model, "valvular-plane" => valvular_plane_model),
        fluid_model,
        coupler,
    )
    return semidiscretize(
        split ? RSAFDQ2022Split(coupled_model) : coupled_model,
        FiniteElementDiscretization(Dict(:d => LagrangeCollection{1}()^3); fqrcs),
        ideal_lv_mesh,
    )
end

ideal_lv_3d0d_splitform(fluid_model, coupler; kwargs...) =
    ideal_lv_3d0d_form(fluid_model, coupler; kwargs...)

function test_solve_contractile_ideal_lv_3D0D(u0fluid, fluid_model, coupler, tmax, Δt)
    tspan = (0.0, tmax)

    splitform = ideal_lv_3d0d_splitform(fluid_model, coupler)

    # Create sparse matrix and residual vector
    chamber_solver = HomotopyPathSolver(
        NewtonRaphsonSolver(;
            max_iter = 10,
            tol = 1e-2,
            # The (1,1) block is the structural Jacobian, invertible; the (2,2) block is zero by
            # construction (the prescribed volume's row is constant in `u`) -- exactly the saddle
            # point `SchurComplementLinearSolver` factors.
            inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
        ),
    )
    blood_circuit_solver = Tsit5()
    timestepper = LieTrotterGodunov((chamber_solver, blood_circuit_solver))

    u₀ = zeros(solution_size(splitform))
    u₀solid_view = @view u₀[OS.get_solution_indices(splitform, 1)]
    u₀fluid_view = @view u₀[OS.get_solution_indices(splitform, 2)]
    u₀fluid_view .= u0fluid

    problem = OperatorSplittingProblem(splitform, u₀, tspan)
    integrator = init(problem, timestepper, dt = Δt, verbose = true; dtmax = 10.0);
    solve!(integrator)
    @test integrator.sol.retcode == ReturnCode.Success
    @test integrator.u ≉ u₀

    return integrator
end

# The state is drawn here rather than from `Random`: a failure of the testsets below has to be
# reproducible across Julia versions, which the `rand` stream does not promise. Knuth's LCG, taking
# the top 53 bits of each word.
function _pinned_uniform(n::Int, seed::Integer)
    u = Vector{Float64}(undef, n)
    x = UInt64(seed)
    for i = 1:n
        x = 0x5851f42d4c957f2d * x + 0x14057b7ef767814f
        u[i] = Float64(x >> 11) / 9007199254740992.0
    end
    return u
end

@testset "3D0D Coupled" begin
    fluid_model_init = RSAFDQ2022LumpedCicuitModel()
    u0 = zeros(Thunderbolt.num_states(fluid_model_init))
    Thunderbolt.default_initial_state!(u0, fluid_model_init)
    prob = ODEProblem(
        (du, u, p, t) -> Thunderbolt.lumped_driver!(du, u, t, [], p),
        u0,
        (0.0, 10*fluid_model_init.THB),
        fluid_model_init,
    )
    sol = solve(prob, Tsit5())

    @test !any(isnan.(ideal_lv_cs.u_apicobasal))
    @test !any(isnan.(ideal_lv_cs.u_transmural))
    @test !any(isnan.(ideal_lv_cs.u_rotational))

    test_solve_contractile_ideal_lv_3D0D(
        sol.u[end],
        RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false),
        LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)], :d),
        1.0,
        1.0,
    )

    @mtkcompile rsafdq2022mtk_init = Thunderbolt.mtk_models().RSAFDQ2022CircuitMTK()
    τ = 800.0# TODO query ...?
    prob = ODEProblem(rsafdq2022mtk_init, [], (0.0, 10*τ))
    sol = solve(prob, Tsit5())
    @mtkcompile rsafdq2022mtk =
        Thunderbolt.mtk_models().RSAFDQ2022CircuitMTK(; lv_pressure_given = false)
    mtk_circuit = MTKLumpedCicuitModel(
        rsafdq2022mtk,
        Dict(unknowns(rsafdq2022mtk) .=> sol.u[end]),
        [rsafdq2022mtk.external_input_lv_p],
    )
    mtk_coupler = LumpedFluidSolidCoupler(
        [
            ChamberVolumeCoupling(
                "LVChamberSurface",
                rsafdq2022mtk.Vₗᵥ,
                rsafdq2022mtk.external_input_lv_p,
                :pₗᵥ,
            ),
        ],
        :d,
    )
    test_solve_contractile_ideal_lv_3D0D(sol.u[end], mtk_circuit, mtk_coupler, 1.0, 1.0)

    # The monolithic form evaluates the circuit's right-hand side with the pressure unknowns, which
    # a ModelingToolkit circuit does not offer.
    @test_throws "MTKLumpedCicuitModel" ideal_lv_3d0d_form(mtk_circuit, mtk_coupler; split = false)
end

@testset "3D0D prescribed chamber volume" begin
    coupler = LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :V, :p, :pₗᵥ)], :d)
    probe = ideal_lv_3d0d_splitform(Thunderbolt.DummyLumpedCircuitModel(t -> 0.0), coupler)
    f = probe.functions[1]
    # The 3D problem starts from the volume its undeformed mesh encloses.
    V₀ = only(prescribed_volumes(f))

    T, Δt = 4.0, 1.0
    smoothstep(τ) = (τ = clamp(τ, 0.0, 1.0); τ * τ * (3 - 2τ))
    V(t) = V₀ * (1 - 0.01 * smoothstep(t / T))

    tmax = T + 2Δt
    integrator = test_solve_contractile_ideal_lv_3D0D(
        [V(0.0)],
        Thunderbolt.DummyLumpedCircuitModel(V),
        coupler,
        tmax,
        Δt,
    )

    # The 0D state is the prescribed volume itself, not an approximation chasing it.
    @test only(getvariable(integrator.u, probe, :V)) ≈ V(tmax) rtol = 1e-12
    # The 3D problem follows it, within the tolerance of its Newton solve, and the pressure is its answer.
    u₃ᴰ = integrator.u[1:Thunderbolt.solution_size(f)]
    V³ᴰ = Thunderbolt.compute_chamber_volume(f, u₃ᴰ, "LVChamberSurface", :d)
    @test V³ᴰ ≈ V(tmax) atol = 1e-2
    @test only(getvariable(integrator.u, probe, :pₗᵥ)) != 0.0
end

# A material with an internal variable on the 3D-0D coupled path. Its local problem has a closed form,
#
#   W(F, Q) = a/2 (I₁ - 3) + μ/2 (I₁ - 3 - Q)² + c/2 Q² + κ/2 (J - 1)² - a ln J,
#   0 = ∂W/∂Q  ⇒  Q = μ/(μ + c) (I₁ - 3),
#
# and condensing it leaves the hyperelastic energy with `μc/(μ + c)/2 (I₁ - 3)²` in place of the two
# terms in `Q`. So the condensed solve has a reference that shares none of its machinery.
Base.@kwdef struct CondensedEnergy
    a::Float64 = 2.0
    μ::Float64 = 8.0
    c::Float64 = 4.0
    κ::Float64 = 100.0
end
struct ReducedEnergy
    m::CondensedEnergy
end

function Thunderbolt.Ψ(F, coefficients, e::ReducedEnergy)
    (; a, μ, c, κ) = e.m
    I₁ = tr(tdot(F))
    J = det(F)
    return a / 2 * (I₁ - 3) + μ * c / (μ + c) / 2 * (I₁ - 3)^2 + κ / 2 * (J - 1)^2 - a * log(J)
end

_frozen_energy(F, Q, (; a, μ, c, κ)) =
    a / 2 * (tr(tdot(F)) - 3) +
    μ / 2 * (tr(tdot(F)) - 3 - Q)^2 +
    c / 2 * Q^2 +
    κ / 2 * (det(F) - 1)^2 - a * log(det(F))

const CondensedPK1 = PK1Model{<:CondensedEnergy}

Thunderbolt.internal_variable_evolution(::CondensedPK1) = Thunderbolt.SteadyStateEvolution()
Thunderbolt.default_initial_state!(uq, ::CondensedPK1) = fill!(uq, 0.0)
Thunderbolt.gather_internal_variable_infos(::CondensedPK1) =
    (Thunderbolt.InternalVariableInfo(:Q, 1),)

function Thunderbolt.solve_local_state!(
    F,
    coefficients,
    m::CondensedPK1,
    state_cache,
    geometry_cache,
    qp,
    time,
    Qflat,
)
    (; μ, c) = m.material
    Qflat[1] = μ / (μ + c) * (tr(tdot(F)) - 3)
    return nothing
end

function Thunderbolt.solve_local_constraint(
    F,
    coefficients,
    m::CondensedPK1,
    state_cache,
    geometry_cache,
    qp,
    time,
    Qflat,
)
    Thunderbolt.solve_local_state!(F, coefficients, m, state_cache, geometry_cache, qp, time, Qflat)
    # ∂P/∂Q = -2μF and dQ/dF = 2μ/(μ + c) F
    (; μ, c) = m.material
    return Qflat, -4μ^2 / (μ + c) * (F ⊗ F)
end

Thunderbolt.stress_function(m::CondensedPK1, F::Tensor{2}, coefficients, Q::AbstractVector) =
    Tensors.gradient(X -> _frozen_energy(X, Q[1], m.material), F)
function Thunderbolt.stress_and_tangent(
    m::CondensedPK1,
    F::Tensor{2},
    coefficients,
    Q::AbstractVector,
)
    ∂²W∂F², ∂W∂F = Tensors.hessian(X -> _frozen_energy(X, Q[1], m.material), F, :all)
    return ∂W∂F, ∂²W∂F²
end

coupled_splitform(material) = ideal_lv_3d0d_splitform(
    RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false),
    LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)], :d);
    material,
)

function solve_coupled(material)
    splitform = coupled_splitform(material)
    f = splitform.functions[1]

    # The circuit states come with their defaults.
    u₀ = create_initial_condition(splitform)
    # Start the chamber a little below the mesh's own volume.
    setvariable!(u₀, splitform, :Vₗᵥ, 0.995 * only(prescribed_volumes(f)))

    timestepper = LieTrotterGodunov((
        HomotopyPathSolver(
            NewtonRaphsonSolver(;
                max_iter = 15,
                tol = 1e-9,
                inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
            ),
        ),
        Tsit5(),
    ))
    integrator = init(
        OperatorSplittingProblem(splitform, u₀, (0.0, 2.0)),
        timestepper;
        dt = 1.0,
        verbose = false,
        dtmax = 10.0,
    )
    solve!(integrator)
    return (; splitform, f, u = copy(integrator.u), retcode = integrator.sol.retcode)
end

@testset "3D0D coupling of a material with internal variables" begin
    m = CondensedEnergy()
    condensed = solve_coupled(PK1Model(m, NoMicrostructureModel()))
    reduced = solve_coupled(PK1Model(ReducedEnergy(m), NoMicrostructureModel()))
    @test condensed.retcode == ReturnCode.Success
    @test reduced.retcode == ReturnCode.Success

    # The condensed state follows the displacement block, the circuit follows it.
    f = condensed.f
    nu = Thunderbolt.ndofs(f.dh)
    nq = length(Thunderbolt.internal_variable_range(f))
    @test nq > 0
    @test solution_size(f) == nu + nq
    @test only(Thunderbolt.solution_indices(condensed.splitform, :Vₗᵥ)) > nu + nq

    # What the coupling sees is the material the condensation reduces to.
    pressure(solve) = only(getvariable(solve.u, solve.splitform, :pₗᵥ))
    @test condensed.u[1:nu] ≈ reduced.u[1:nu] rtol = 1e-6
    @test pressure(condensed) ≈ pressure(reduced) rtol = 1e-6
    @test condensed.u[(nu+nq+1):end] ≈ reduced.u[(nu+1):end] rtol = 1e-6

    # And the local problem was solved at the last state, not left at the initial one.
    @test any(!iszero, condensed.u[(nu+1):(nu+nq)])
end

@testset "3D0D default initial condition" begin
    # A one point facet rule, so that the operator's rule is not the one a volume integral would
    # pick on its own.
    splitform = ideal_lv_3d0d_splitform(
        RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false),
        LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)], :d);
        fqrcs = Dict{Symbol, Any}(:d => Thunderbolt.FacetQuadratureRuleCollection(1)),
    )
    f = splitform.functions[1]
    solver = HomotopyPathSolver(NewtonRaphsonSolver())
    op = Thunderbolt.setup_stage_operator(
        f,
        solver,
        Thunderbolt.setup_local_solver_cache(f, solver),
        0.0,
    )

    # The circuit starts from the volume the chamber row of the 3D problem measures.
    u₀ = create_initial_condition(splitform)
    V³ᴰ = Thunderbolt.chamber_volume(op, :pₗᵥ, u₀[OS.get_solution_indices(splitform, 1)])
    @test only(getvariable(u₀, splitform, :Vₗᵥ)) ≈ V³ᴰ rtol = 1e-12
    @test only(prescribed_volumes(f)) ≈ V³ᴰ rtol = 1e-12

    # Every other circuit state keeps the default of the circuit.
    circuit = zeros(12)
    Thunderbolt.default_initial_state!(circuit, RSAFDQ2022LumpedCicuitModel())
    others = [i for i = 1:12 if i != 2]
    @test u₀[OS.get_solution_indices(splitform, 2)][others] == circuit[others]

    # The setup-time volume uses the facet rule of the operator, also away from the reference state.
    u = 0.05 .* (_pinned_uniform(Thunderbolt.solution_size(f), 11) .- 0.5)
    @test Thunderbolt.compute_chamber_volume(f, u, "LVChamberSurface", :d) ≈
          Thunderbolt.chamber_volume(op, :pₗᵥ, u) rtol = 1e-12
end

@testset "3D0D coupling refuses a material with an evolving internal variable" begin
    microstructure = ConstantCoefficient(
        OrthotropicMicrostructure(Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))),
    )
    material = ActiveStressModel(
        Guccione1991PassiveModel(),
        SimpleActiveStress(),
        Thunderbolt.CaDrivenInternalSarcomereModel(
            Thunderbolt.RDQ20MFModel(),
            ConstantCoefficient(1.0),
        ),
        microstructure,
    )
    @test_throws "RateCoupledEvolution" coupled_splitform(material)
end

# Pinned chamber volume for the operator testsets below. Within one 3D solve `V⁰ᴰ` is a constant, not
# an unknown; pinning it here rather than taking it from a transfer keeps the operator testsets
# independent of the 0D solve.
const PINNED_V⁰ᴰ = 120.0
# The pseudo-time the calcium transient is sampled at, and the pinned chamber pressure.
const PINNED_T = 100.0
const PINNED_PRESSURE = 1.3

"""
    assemble_pair(op, u, p, ctx) -> (Matrix(J), r)

One fused linearization sweep at `u`, as dense matrix and residual.
"""
function assemble_pair(op, u, p, ctx)
    J = Thunderbolt.getJ(op)
    r = zeros(size(J, 1))
    Thunderbolt.update_linearization!(op, r, (u = u,), p, ctx)
    return (Matrix(J), r)
end

# Entry for entry, because the global dof numbering is the same by construction. `≈` rather than
# `==`: the summation order into a dof shared by several facets is not pinned.
function approx_entrywise(A, B; rtol = 1.0e-10)
    scale = maximum(abs, B)
    return all(isapprox.(A, B; rtol, atol = rtol * (scale > 0 ? scale : one(scale))))
end

"""
    single_chamber_state(; seed = 42)

The single-chamber ideal-LV model solved above, its stage operator, and a fixed pseudo-random state
to assemble at.

The state is deliberately *not* a solution: at equilibrium the residual is zero, which makes the
residual assertions vacuous, and the chamber row is only nonzero away from equilibrium.

Returns `(; f, op, u, p, ctx, pressure_symbol, n_chambers)`.
"""
function single_chamber_state(; seed = 42)
    splitform = ideal_lv_3d0d_splitform(
        RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false),
        LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)], :d),
    )
    f = splitform.functions[1]

    solver = HomotopyPathSolver(
        NewtonRaphsonSolver(;
            max_iter = 10,
            tol = 1e-2,
            inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
        ),
    )
    op = Thunderbolt.setup_stage_operator(
        f,
        solver,
        Thunderbolt.setup_local_solver_cache(f, solver),
        PINNED_T,
    )

    n = Thunderbolt.solution_size(f)
    n_chambers = length(f.dh.algebraic_names)
    u = 0.05 .* (_pinned_uniform(n, seed) .- 0.5)
    u[(n-n_chambers+1):n] .= PINNED_PRESSURE
    prescribed_volumes(f) .= PINNED_V⁰ᴰ

    evaluation = Thunderbolt._homotopy_stage_evaluation(f, PINNED_T)
    return (; f, op, u, p = evaluation.p, ctx = evaluation.ctx, pressure_symbol = :pₗᵥ, n_chambers)
end

@testset "RSAFDQ2022 3D-0D operator" begin
    state = single_chamber_state()
    dh = state.f.dh
    J, r = assemble_pair(state.op, state.u, state.p, state.ctx)

    pressure_dofs = algebraic_dofs(dh, state.pressure_symbol)
    n_field_dofs = ndofs(dh) - state.n_chambers

    @testset "dof numbering" begin
        # The chamber pressures are the trailing block and the field dofs keep the leading one, which
        # is what the block split below rests on. The function publishes them under their name.
        @test pressure_dofs == Thunderbolt.solution_indices(state.f, state.pressure_symbol)
        @test pressure_dofs == n_field_dofs .+ (1:state.n_chambers)
    end

    @testset "block layout" begin
        # `SchurComplementLinearSolver` factors the (1,1) block directly, which needs `op.J` to be a
        # `BlockMatrix` split as [field dofs | chamber pressures].
        @test state.op.J isa BlockMatrix{Float64, Matrix{SparseMatrixCSC{Float64, Int}}}
        @test blocklengths(axes(state.op.J, 1)) == [n_field_dofs, state.n_chambers]
    end

    @testset "facet coverage" begin
        # Every declared tying facet must be assembled by exactly one subdomain. A boundary set
        # spanning several subdomains (apex wedges beside the hexahedra) once lost the facets
        # outside the first facet's subdomain. The declared set *is* the traversal, and a facet
        # whose cell a subdomain does not own is a setup error, so what is left to check here is
        # that the per-subdomain declarations cover the chamber surfaces without duplication.
        #
        # The declaration is the union over every facet term, so it also carries the two springs the
        # myocardium wears; what may not happen is a facet appearing twice, which would assemble it
        # twice.
        integrator = state.f.integrator
        declared = [
            facet for sdh in dh.subdofhandlers for
            facet in Thunderbolt.FerriteOperators.facet_items(integrator, sdh)
        ]
        chamber_facets = Set(getfacetset(dh.grid, "LVChamberSurface"))
        @test length(declared) == length(unique(declared))
        @test chamber_facets ⊆ Set(declared)
        @test setdiff(Set(declared), chamber_facets) ⊆
              union(Set(getfacetset(dh.grid, "Epicardium")), Set(getfacetset(dh.grid, "Base")))
    end

    pdof = only(pressure_dofs)
    @testset "coupling is exercised" begin
        @test maximum(abs, J[pdof, :]) > 0
        @test maximum(abs, J[:, pdof]) > 0
        @test abs(r[pdof]) > 0
    end

    @testset "coupling sparsity is the tying surface" begin
        # The pressure is the facet items' tail alone, so the cell sweep never addresses a pressure
        # entry and the allocated coupling is `FacetCoupling` over the chamber surface: the
        # displacement dofs of the cells carrying a tying facet, and no other. This mesh is one
        # element thick, so every cell carries one and the count coincides with the whole-handler
        # `CellCoupling`'s -- the two-chamber operator below is where the sets differ.
        facets = getfacetset(dh.grid, "LVChamberSurface")
        adjacent = unique!(reduce(vcat, [celldofs(dh, facet[1]) for facet in facets]))
        @test nnz(blocks(state.op.J)[1, 2]) == length(adjacent)
        @test nnz(blocks(state.op.J)[2, 1]) == length(adjacent)
    end

    @testset "chamber volume as a facet functional" begin
        # `r[p] = ∫_Γ V³ᴰ(u) dΓ - V⁰ᴰ`, so the reduction has to reproduce the row's integral half
        # exactly -- same integrand, same facets, only the destination differs.
        V = Thunderbolt.chamber_volume(state.op, state.pressure_symbol, state.u)
        @test V ≈ r[pdof] + PINNED_V⁰ᴰ rtol = 1.0e-12
        @test abs(V) > 0

        # ... and the direct, operator-free evaluation the lowering uses for the reference volume:
        # one integrand, two routes, `≈` because the traversals differ in order.
        @test V ≈ Thunderbolt.compute_chamber_volume(state.f, state.u, "LVChamberSurface", :d) rtol =
            1.0e-12

        # Nothing was written into the operator by evaluating it.
        J₂, r₂ = assemble_pair(state.op, state.u, state.p, state.ctx)
        @test approx_entrywise(r₂, r)
        @test approx_entrywise(J₂, J)
    end

    @testset "derivatives" begin
        # The independent referee for the analytic tying tangent: central finite differences against
        # the operator's own residual, chamber rows included. The `-V⁰ᴰ` row is constant in `u`, so
        # its block should come out zero on both sides of the comparison.
        result = Thunderbolt.FerriteOperators.check_derivatives(
            state.op,
            (u = state.u,),
            state.p,
            state.ctx,
        )
        @test result.passed
        for (name, check) in pairs(result.checks)
            check.passed || @info "check_derivatives($name)" check
        end

        # A time integrator assembles the fused `Σₛ wₛ ∂F/∂s`, which the tying term has to serve
        # analytically: facet items have no AD fallback.
        weighted = Thunderbolt.FerriteOperators.check_derivatives(
            state.op,
            (u = state.u, v = zero(state.u)),
            state.p,
            state.ctx;
            weights = (u = 1.0, v = 0.37),
        )
        @test weighted.checks.weighted_jacobian.skipped === nothing
        @test weighted.checks.weighted_jacobian.passed

        # Backward Euler and Newmark reconstruct the rate slot at gather time, which an operator
        # admits only if every one of its caches serves the weighted sweep analytically. Nothing in
        # this operator reads the rate, so the result is the plain tangent.
        W = Thunderbolt.getJ(state.op)
        Thunderbolt.FerriteOperators.assemble_weighted_jacobian!(
            W,
            state.op,
            (u = 1.0, v = 0.37),
            (u = state.u, v = Thunderbolt.FerriteOperators.AffineRate(0.37, zero(state.u))),
            state.p,
            state.ctx,
        )
        @test approx_entrywise(Matrix(W), J)
    end
end

@testset "Monolithic 3D-0D operator" begin
    circuit = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false)
    coupler =
        LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)], :d)
    f = ideal_lv_3d0d_form(circuit, coupler; split = false)
    @test f isa QuasiStaticFunction
    dh = f.dh
    symbols = collect(Thunderbolt.state_symbols(circuit))
    nc = length(symbols)

    @testset "layout" begin
        # [displacement | chamber pressure | circuit states], all published by name.
        n_d = ndofs(dh) - 1 - nc
        @test algebraic_dofs(dh, :pₗᵥ) == [n_d + 1]
        @test [only(algebraic_dofs(dh, symbol)) for symbol in symbols] == n_d + 1 .+ (1:nc)
        @test Thunderbolt.solution_indices(f, :Vₗᵥ) == algebraic_dofs(dh, :Vₗᵥ)
        # One algebraic item owns every row outside the mesh.
        @test Thunderbolt.FerriteOperators.algebraic_items(
            Thunderbolt._algebraic_term(f.integrator, dh),
            dh,
        ) == [collect((n_d+1):ndofs(dh))]
    end

    pdof = only(algebraic_dofs(dh, :pₗᵥ))
    cdofs = [only(algebraic_dofs(dh, symbol)) for symbol in symbols]

    @testset "default initial condition" begin
        # The circuit starts from the volume of the mesh, and from its own defaults otherwise.
        u₀ = create_initial_condition(f)
        V_mesh = Thunderbolt.compute_chamber_volume(f, zeros(ndofs(dh)), "LVChamberSurface", :d)
        expected = zeros(nc)
        Thunderbolt.default_initial_state!(expected, circuit)
        expected[2] = V_mesh
        @test u₀[cdofs] == expected
    end

    solver = BackwardEulerSolver(;
        inner_solver = NewtonRaphsonSolver(;
            inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
        ),
    )
    op = Thunderbolt.setup_stage_operator(
        f,
        solver,
        Thunderbolt.setup_local_solver_cache(f, solver.inner_solver),
        PINNED_T,
    )

    @testset "block layout" begin
        @test blocklengths(axes(Thunderbolt.getJ(op), 1)) == [ndofs(dh) - 1 - nc, 1 + nc]
    end

    # A state which is not a solution, with a rate.
    Δt = 0.5
    u = 0.05 .* (_pinned_uniform(Thunderbolt.solution_size(f), 3) .- 0.5)
    # Below the atrial pressure: the mitral valve is open and the circuit reads the chamber pressure.
    u[pdof] = 0.5
    Thunderbolt.default_initial_state!(view(u, cdofs), circuit)
    uprev = copy(u)
    uprev[cdofs] .*= 0.98
    v = (u .- uprev) ./ Δt
    states = (u = u, uprev = uprev, v = v)
    ctx = Thunderbolt.TimeIntegrationContext(PINNED_T, Δt, Δt)
    r = zeros(ndofs(dh))
    Thunderbolt.FerriteOperators.evaluate!(op, r, states, nothing, ctx)

    @testset "rows" begin
        # The chamber row balances the volume of the mesh against the circuit's own unknown ...
        @test r[pdof] ≈ Thunderbolt.chamber_volume(op, :pₗᵥ, u) - u[cdofs[2]] rtol = 1e-12
        # ... and the circuit rows are its rate equation with the pressure unknown as input.
        rate = zeros(nc)
        Thunderbolt.lumped_driver!(rate, u[cdofs], PINNED_T, [u[pdof]], circuit)
        @test r[cdofs] ≈ v[cdofs] - rate rtol = 1e-12
    end

    @testset "derivatives" begin
        result = Thunderbolt.FerriteOperators.check_derivatives(
            op,
            states,
            nothing,
            ctx;
            weights = (u = 1.0, v = inv(Δt)),
        )
        @test result.passed
        @test result.checks.jacobian.skipped === nothing
        @test result.checks.weighted_jacobian.skipped === nothing
        for (name, check) in pairs(result.checks)
            check.passed || @info "check_derivatives($name)" check
        end

        # The scheme's own sweep, with the rate reconstructed at gather time.
        Thunderbolt.FerriteOperators.assemble_weighted_jacobian!(
            Thunderbolt.getJ(op),
            op,
            (u = 1.0, v = inv(Δt)),
            (u = u, uprev = uprev, v = Thunderbolt.FerriteOperators.AffineRate(inv(Δt), uprev)),
            nothing,
            ctx,
        )
        J = Matrix(Thunderbolt.getJ(op))
        @test all(isfinite, J)
        @test maximum(abs, J[cdofs, pdof]) > 0.1
    end
end

@testset "Monolithic 3D-0D solve" begin
    coupler = LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :V, :p, :pₗᵥ)], :d)
    probe =
        ideal_lv_3d0d_form(Thunderbolt.DummyLumpedCircuitModel(t -> 0.0), coupler; split = false)
    V₀ = Thunderbolt.compute_chamber_volume(probe, zeros(ndofs(probe.dh)), "LVChamberSurface", :d)
    # A linear volume, which backward Euler integrates exactly.
    V(t) = V₀ * (1 - 0.002t)
    f = ideal_lv_3d0d_form(Thunderbolt.DummyLumpedCircuitModel(V), coupler; split = false)
    newton = NewtonRaphsonSolver(;
        max_iter = 20,
        tol = 1e-8,
        inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
    )

    @testset "continuation refuses the circuit" begin
        # The circuit rows read a rate, which load stepping cannot form.
        @test_throws "LumpedCirculationTerm" init(
            QuasiStaticProblem(f, (0.0, 1.0)),
            HomotopyPathSolver(newton);
            dt = 1.0,
        )
    end

    @testset "an inconsistent chamber volume is refused" begin
        u₀ = create_initial_condition(f)
        setvariable!(u₀, f, :V, 0.9V₀)
        @test_throws "pₗᵥ" init(
            QuasiStaticProblem(f, u₀, (0.0, 1.0)),
            BackwardEulerSolver(; inner_solver = newton);
            dt = 1.0,
        )
    end

    @testset "the chamber follows the circuit" begin
        integrator = init(
            QuasiStaticProblem(f, create_initial_condition(f), (0.0, 4.0)),
            BackwardEulerSolver(; inner_solver = newton);
            dt = 1.0,
            verbose = false,
        )
        for (u, t) in TimeChoiceIterator(integrator, 1.0:1.0:4.0)
            @test getvariable(u, f, :V) ≈ V(t) rtol = 1e-12
            @test Thunderbolt.compute_chamber_volume(f, u, "LVChamberSurface", :d) ≈ V(t) rtol =
                1e-8
        end
        @test getvariable(integrator.u, f, :pₗᵥ) != 0.0
    end
end

@testset "Split versus monolithic 3D-0D" begin
    # A passive material, so that the circuit is the only thing which depends on time.
    material = PK1Model(ReducedEnergy(CondensedEnergy()), NoMicrostructureModel())
    newton = NewtonRaphsonSolver(;
        max_iter = 20,
        tol = 1e-9,
        inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
    )
    function solve_split(circuit, coupler, T, Δt)
        f = ideal_lv_3d0d_form(circuit, coupler; material)
        integrator = init(
            OperatorSplittingProblem(f, create_initial_condition(f), (0.0, T)),
            LieTrotterGodunov((HomotopyPathSolver(newton), Tsit5()));
            dt = Δt,
            verbose = false,
        )
        solve!(integrator)
        @test integrator.sol.retcode == ReturnCode.Success
        return f, copy(integrator.u)
    end
    function solve_monolithic(circuit, coupler, T, Δt)
        f = ideal_lv_3d0d_form(circuit, coupler; material, split = false)
        integrator = init(
            QuasiStaticProblem(f, create_initial_condition(f), (0.0, T)),
            BackwardEulerSolver(; inner_solver = newton);
            dt = Δt,
            verbose = false,
        )
        solve!(integrator)
        @test integrator.sol.retcode == ReturnCode.Success
        return f, copy(integrator.u)
    end

    @testset "the split lags the 3D problem by one step" begin
        # With a prescribed linear volume both circuit solves are exact. The 3D solve of the split
        # sees the volume of the previous step, so it is the monolithic solution one step earlier.
        coupler =
            LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :V, :p, :pₗᵥ)], :d)
        probe = ideal_lv_3d0d_form(Thunderbolt.DummyLumpedCircuitModel(t -> 0.0), coupler; material)
        V₀ = only(prescribed_volumes(probe.functions[1]))
        circuit = Thunderbolt.DummyLumpedCircuitModel(t -> V₀ * (1 - 0.002t))

        split, u_split = solve_split(circuit, coupler, 3.0, 1.0)
        mono, u_mono = solve_monolithic(circuit, coupler, 2.0, 1.0)
        @test getvariable(u_split, split, :d) ≈ getvariable(u_mono, mono, :d) rtol = 1e-6
        @test getvariable(u_split, split, :pₗᵥ) ≈ getvariable(u_mono, mono, :pₗᵥ) rtol = 1e-6
        @test getvariable(u_split, split, :pₗᵥ) != 0.0
    end

    @testset "the two forms converge to each other" begin
        # Passive filling: the mitral valve stays open and the aortic valve closed, so no valve
        # switches within the window. Both forms are first order in time.
        circuit = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false)
        coupler = LumpedFluidSolidCoupler(
            [ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)],
            :d,
        )
        function difference(Δt)
            split, u_split = solve_split(circuit, coupler, 4.0, Δt)
            mono, u_mono = solve_monolithic(circuit, coupler, 4.0, Δt)
            return (
                p = abs(getvariable(u_split, split, :pₗᵥ) - getvariable(u_mono, mono, :pₗᵥ)),
                V = abs(getvariable(u_split, split, :Vₗᵥ) - getvariable(u_mono, mono, :Vₗᵥ)),
            )
        end
        coarse = difference(2.0)
        fine = difference(1.0)
        @test 0 < fine.p < 0.65 * coarse.p
        @test 0 < fine.V < 0.65 * coarse.V
    end
end

"""
    ideal_lv_models(ρ = nothing)

The models of the passive ideal LV with its valvular plane, by subdomain: quasi-static without a
density `ρ`, elastodynamic with one.
"""
function ideal_lv_models(ρ = nothing)
    facet_models = (RobinBC(0.1, "Epicardium"), NormalSpringBC(0.1, "Base"))
    materials = Dict(
        "myocardium" => PK1Model(ReducedEnergy(CondensedEnergy()), NoMicrostructureModel()),
        "valvular-plane" => PK1Model(
            BioNeoHookean(; α = 16000.0, mpU = SimpleCompressionPenalty(16000.0)),
            NoMicrostructureModel(),
        ),
    )
    facets = Dict("myocardium" => facet_models, "valvular-plane" => ())
    ρ === nothing && return Dict(
        name => QuasiStaticModel(:d, material, facets[name]) for (name, material) in materials
    )
    return Dict(
        name => ElastodynamicsModel(:d, :v, material, facets[name], ConstantCoefficient(ρ)) for
        (name, material) in materials
    )
end

@testset "A chamber row needs its tying facet term and its closing term" begin
    coupler = LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :V, :p, :pₗᵥ)], :d)
    discretization = FiniteElementDiscretization(Dict(:d => LagrangeCollection{1}()^3))
    volumes = Thunderbolt.PrescribedChamberVolumes([:pₗᵥ], [0.0])
    for models in (ideal_lv_models(), ideal_lv_models(1.0))
        # The tying facet term alone would enforce a vanishing chamber volume.
        tied = Thunderbolt._with_chamber_couplers(models, coupler)
        @test_throws "no algebraic term closes" semidiscretize(tied, discretization, ideal_lv_mesh)
        @test_throws "no tying facet term" Thunderbolt._semidiscretize(
            models,
            discretization,
            ideal_lv_mesh,
            volumes,
        )
    end
end

@testset "3D-0D with inertia" begin
    coupler = LumpedFluidSolidCoupler([ChamberVolumeCoupling("LVChamberSurface", :V, :p, :pₗᵥ)], :d)
    discretization = FiniteElementDiscretization(Dict(:d => LagrangeCollection{1}()^3))
    newton = NewtonRaphsonSolver(;
        max_iter = 20,
        tol = 1e-9,
        inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
    )
    dynamic = GeneralizedAlphaSolver(; ρ∞ = 0.8, inner_solver = newton)
    # The volume of the undeformed chamber, and a slow linear contraction.
    reference = semidiscretize(
        RSAFDQ2022Split(
            RSAFDQ2022Model(
                ideal_lv_models(),
                Thunderbolt.DummyLumpedCircuitModel(t -> 0.0),
                coupler,
            ),
        ),
        discretization,
        ideal_lv_mesh,
    )
    V₀ = only(prescribed_volumes(reference.functions[1]))
    V(t) = V₀ * (1 - 0.002t)
    circuit = Thunderbolt.DummyLumpedCircuitModel(V)

    # The structural unknowns of a state, in the numbering of the structural problem.
    function structural_state(f, u)
        z = zeros(solution_size(f.structural))
        Thunderbolt.gather!(z, u, f.state_mapping)
        return z
    end

    @testset "the pressure has no velocity" begin
        f = semidiscretize(
            RSAFDQ2022Split(RSAFDQ2022Model(ideal_lv_models(1e-3), circuit, coupler)),
            discretization,
            ideal_lv_mesh,
        ).functions[1]
        @test f isa ElastodynamicsFunction
        n_d = ndofs(f.structural.dh) - 1
        @test length(f.velocity_dofs) == n_d
        @test solution_size(f) == 2n_d + 1
        pdof = only(Thunderbolt.solution_indices(f, :pₗᵥ))
        @test pdof ∉ f.velocity_dofs
        @test pdof ∉ Thunderbolt.solution_indices(f, :d)
        @test pdof ∉ Thunderbolt.solution_indices(f, :v)
    end

    # At a fixed step: the split hands the 3D problem a volume which jumps from step to step, and
    # the error estimate across such a jump does not shrink with the step.
    function solve_split(models, solver, T, Δt)
        f = semidiscretize(
            RSAFDQ2022Split(RSAFDQ2022Model(models, circuit, coupler)),
            discretization,
            ideal_lv_mesh,
        )
        integrator = init(
            OperatorSplittingProblem(f, create_initial_condition(f), (0.0, T)),
            LieTrotterGodunov((solver, Tsit5()));
            dt = Δt,
            adaptive = false,
            verbose = false,
        )
        solve!(integrator)
        @test integrator.sol.retcode == ReturnCode.Success
        return f, copy(integrator.u)
    end

    @testset "mass and tangent share one sparsity pattern" begin
        f = semidiscretize(
            RSAFDQ2022Split(RSAFDQ2022Model(ideal_lv_models(1e-3), circuit, coupler)),
            discretization,
            ideal_lv_mesh,
        ).functions[1]
        # Without a block layout the entries of the pressure sit among those of the displacement.
        plain = GeneralizedAlphaSolver(;
            ρ∞ = 0.8,
            inner_solver = NewtonRaphsonSolver(; inner_solver = LinearSolve.UMFPACKFactorization()),
        )
        stage = Thunderbolt.setup_stage_operator(
            f,
            plain,
            Thunderbolt.setup_local_solver_cache(f, plain.inner_solver),
            0.0,
        )
        J = Thunderbolt.getJ(stage)
        M = Thunderbolt.FerriteOperators.operator_payload(stage.M)
        @test J isa SparseMatrixCSC
        @test rowvals(M) == rowvals(J)
        @test [first(nzrange(M, col)) for col in axes(M, 2)] == [first(nzrange(J, col)) for col in axes(J, 2)]
        pdof = only(algebraic_dofs(f.structural.dh, :pₗᵥ))
        @test length(nzrange(J, pdof)) > 1
        @test all(iszero, M[:, pdof])
    end

    @testset "the split runs with a dynamic child" begin
        f, u = solve_split(ideal_lv_models(1e-3), dynamic, 3.0, 1.0)
        f3D = f.functions[1]
        z = structural_state(f3D, u[OS.get_solution_indices(f, 1)])
        # The 3D solve of the last step saw the volume of the step before.
        @test Thunderbolt.compute_chamber_volume(f3D.structural, z, "LVChamberSurface", :d) ≈ V(2.0) rtol =
            1e-8
        @test getvariable(u, f, :V) ≈ V(3.0) rtol = 1e-12
        @test getvariable(u, f, :pₗᵥ) != 0.0
    end

    @testset "a vanishing density recovers the quasi-static problem" begin
        f_dyn, u_dyn = solve_split(ideal_lv_models(1e-12), dynamic, 3.0, 1.0)
        f_qs, u_qs = solve_split(ideal_lv_models(), HomotopyPathSolver(newton), 3.0, 1.0)
        @test getvariable(u_dyn, f_dyn, :d) ≈ getvariable(u_qs, f_qs, :d) rtol = 1e-6
        @test getvariable(u_dyn, f_dyn, :pₗᵥ) ≈ getvariable(u_qs, f_qs, :pₗᵥ) rtol = 1e-6
    end

    function init_monolithic(
        models,
        circuit,
        solver,
        T,
        Δt;
        coupler = coupler,
        annotation = identity,
    )
        f = semidiscretize(
            annotation(RSAFDQ2022Model(models, circuit, coupler)),
            discretization,
            ideal_lv_mesh,
        )
        problem =
            f isa ElastodynamicsFunction ?
            ElastodynamicsProblem(f, create_initial_condition(f), (0.0, T)) :
            QuasiStaticProblem(f, create_initial_condition(f), (0.0, T))
        return f, init(problem, solver; dt = Δt, adaptive = false, verbose = false)
    end
    function solve_monolithic(models, circuit, solver, T, Δt; kwargs...)
        f, integrator = init_monolithic(models, circuit, solver, T, Δt; kwargs...)
        solve!(integrator)
        @test integrator.sol.retcode == ReturnCode.Success
        return f, copy(integrator.u)
    end
    # The chamber pressure after every step.
    function pressure_series(models, circuit, solver, T, Δt; kwargs...)
        f, integrator = init_monolithic(models, circuit, solver, T, Δt; kwargs...)
        p = [getvariable(u, f, :pₗᵥ) for (u, t) in TimeChoiceIterator(integrator, Δt:Δt:T)]
        @test integrator.sol.retcode == ReturnCode.Success
        return p
    end
    # How far a value lies off the mean of its neighbours, over the second half of a series.
    sawtooth(p) = maximum(abs(p[i] - (p[i-1] + p[i+1]) / 2) for i = (length(p)÷2):(length(p)-1))

    @testset "a volume constraint needs a scheme which damps" begin
        @test_throws "damp" init_monolithic(
            ideal_lv_models(1.0),
            circuit,
            NewmarkSolver(; inner_solver = newton),
            1.0,
            0.5,
        )
        @test_throws "damp" init_monolithic(
            ideal_lv_models(1.0),
            circuit,
            GeneralizedAlphaSolver(; ρ∞ = 1.0, inner_solver = newton),
            1.0,
            0.5,
        )
    end

    # The rate at which the velocity of a state changes the chamber volume, ∂V/∂d ⋅ v.
    function chamber_flow(f, u)
        z = structural_state(f, u)
        v = zero(z)
        v[eachindex(f.velocity_dofs)] .= u[f.velocity_dofs]
        volume(ε) =
            Thunderbolt.compute_chamber_volume(f.structural, z .+ ε .* v, "LVChamberSurface", :d)
        return (volume(1e-4) - volume(-1e-4)) / 2e-4
    end

    @testset "the initial velocity follows the flow of the circuit" begin
        f, integrator = init_monolithic(ideal_lv_models(1.0), circuit, dynamic, 1.0, 0.5)
        @test chamber_flow(f, integrator.u) ≈ -0.002V₀ rtol = 1e-6
        @test integrator.uprev[f.velocity_dofs] == integrator.u[f.velocity_dofs]
    end

    @testset "the split keeps the projected initial velocity" begin
        f = semidiscretize(
            RSAFDQ2022Split(RSAFDQ2022Model(ideal_lv_models(1.0), circuit, coupler)),
            discretization,
            ideal_lv_mesh,
        )
        f3D = f.functions[1]
        u₀ = create_initial_condition(f)
        setvariable!(u₀, f, :v, x -> 1e-3x)
        unprojected = chamber_flow(f3D, u₀[OS.get_solution_indices(f, 1)])
        integrator = init(
            OperatorSplittingProblem(f, copy(u₀), (0.0, 1.0)),
            LieTrotterGodunov((dynamic, Tsit5()));
            dt = 0.25,
            adaptive = false,
            verbose = false,
        )
        # The 3D problem of the split sees a volume which is constant over its step.
        projected = chamber_flow(f3D, integrator.u[OS.get_solution_indices(f, 1)])
        @test abs(projected) < 1e-6 * abs(unprojected)
    end

    @testset "a light wall carries the quasi-static pressure" begin
        # The wall then rings faster than the step resolves. A scheme without damping keeps what the
        # start excites, as a pressure which alternates from step to step.
        p = pressure_series(ideal_lv_models(1e-3), circuit, dynamic, 4.0, 1 / 64)
        f_qs, u_qs = solve_monolithic(
            ideal_lv_models(),
            circuit,
            BackwardEulerSolver(; inner_solver = newton),
            4.0,
            1.0,
        )
        @test p[end] ≈ getvariable(u_qs, f_qs, :pₗᵥ) rtol = 1e-2
        @test sawtooth(p) < 1e-2 * abs(p[end])
    end

    @testset "the chamber pressure converges" begin
        # At a density where the inertia of the wall carries a visible part of the pressure, for a
        # volume which starts at rest.
        smooth = Thunderbolt.DummyLumpedCircuitModel(t -> V₀ * (1 - 0.004 * sin(0.3t)^4))
        p = [
            last(pressure_series(ideal_lv_models(1.0), smooth, dynamic, 4.0, Δt)) for
            Δt in (1 / 2, 1 / 4, 1 / 8)
        ]
        @test 0 < abs(p[3] - p[2]) < 0.6 * abs(p[2] - p[1])
    end

    @testset "the real circuit" begin
        # The filling of the passive chamber by a circuit whose rates read its states and the chamber
        # pressure.
        real_circuit = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false)
        real_coupler = LumpedFluidSolidCoupler(
            [ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)],
            :d,
        )
        real = (; coupler = real_coupler)
        # Without inertia the circuit fills as in the quasi-static problem, whose scheme reads no
        # rate of the previous step.
        f_qs, u_qs = solve_monolithic(
            ideal_lv_models(),
            real_circuit,
            BackwardEulerSolver(; inner_solver = newton),
            2.0,
            1 / 64;
            real...,
        )
        f_dyn, u_dyn =
            solve_monolithic(ideal_lv_models(1e-9), real_circuit, dynamic, 2.0, 1 / 8; real...)
        filled(f, u) = getvariable(u, f, :Vₗᵥ) - V₀
        @test filled(f_dyn, u_dyn) ≈ filled(f_qs, u_qs) rtol = 1e-2
    end

    @testset "the monolithic form with inertia" begin
        # The circuit states are first order unknowns of the stage, advanced by the θ-method with
        # θ = β/γ, which integrates a linear volume exactly, and the chamber follows it without a lag.
        f, u = solve_monolithic(ideal_lv_models(1e-3), circuit, dynamic, 3.0, 1.0)
        @test f isa ElastodynamicsFunction
        @test getvariable(u, f, :V) ≈ V(3.0) rtol = 1e-12
        z = structural_state(f, u)
        @test Thunderbolt.compute_chamber_volume(f.structural, z, "LVChamberSurface", :d) ≈ V(3.0) rtol =
            1e-8
        # The circuit states have no rate entry in the state.
        n_d = length(f.velocity_dofs)
        @test solution_size(f) == 2n_d + 2

        # A vanishing density recovers the quasi-static monolithic problem.
        f_qs, u_qs = solve_monolithic(
            ideal_lv_models(),
            circuit,
            BackwardEulerSolver(; inner_solver = newton),
            3.0,
            1.0,
        )
        f_dyn, u_dyn = solve_monolithic(ideal_lv_models(1e-12), circuit, dynamic, 3.0, 1.0)
        @test getvariable(u_dyn, f_dyn, :d) ≈ getvariable(u_qs, f_qs, :d) rtol = 1e-6
        @test getvariable(u_dyn, f_dyn, :pₗᵥ) ≈ getvariable(u_qs, f_qs, :pₗᵥ) rtol = 1e-6
    end

    @testset "a second multiplier per chamber holds the flow" begin
        # A volume whose rate changes in time, so that a scheme which only holds the volume is off
        # in the flow.
        W(t) = V₀ * (1 - 0.004 * sin(0.3t)^4)
        Ẇ(t) = -V₀ * 0.004 * 4 * 0.3 * sin(0.3t)^3 * cos(0.3t)
        smooth = Thunderbolt.DummyLumpedCircuitModel(W)
        models = ideal_lv_models(1.0)
        flow = (; annotation = RSAFDQ2022FlowConstrained)

        @testset "the multiplier is an unknown outside the mesh" begin
            f, _ = init_monolithic(models, smooth, dynamic, 1.0, 0.5; flow...)
            n_d = length(f.velocity_dofs)
            @test solution_size(f) == 2n_d + 3
            @test only(Thunderbolt.solution_indices(f, :μ_pₗᵥ)) ∉ f.velocity_dofs
        end

        @testset "there is no velocity to correct without inertia" begin
            @test_throws "inertia" init_monolithic(
                ideal_lv_models(),
                smooth,
                BackwardEulerSolver(; inner_solver = newton),
                1.0,
                0.5;
                flow...,
            )
        end

        @testset "volume and flow hold after a step" begin
            f, u = solve_monolithic(models, smooth, dynamic, 4.0, 0.5; flow...)
            z = structural_state(f, u)
            @test Thunderbolt.compute_chamber_volume(f.structural, z, "LVChamberSurface", :d) ≈
                  getvariable(u, f, :V) rtol = 1e-8
            @test chamber_flow(f, u) ≈ Ẇ(4.0) rtol = 1e-5

            f, u = solve_monolithic(models, smooth, dynamic, 4.0, 0.5)
            @test !isapprox(chamber_flow(f, u), Ẇ(4.0); rtol = 1e-5)
        end

        @testset "the multiplier vanishes with the step" begin
            μ = map((1 / 2, 1 / 4)) do Δt
                f, u = solve_monolithic(models, smooth, dynamic, 2.5, Δt; flow...)
                abs(getvariable(u, f, :μ_pₗᵥ))
            end
            @test 0 < μ[2] < 0.6 * μ[1]
        end

        @testset "the pressure converges to the one of the volume constraint alone" begin
            p = [
                last(pressure_series(models, smooth, dynamic, 4.0, Δt; flow...)) for
                Δt in (1 / 2, 1 / 4, 1 / 8)
            ]
            @test 0 < abs(p[3] - p[2]) < 0.6 * abs(p[2] - p[1])
            @test p[3] ≈ last(pressure_series(models, smooth, dynamic, 4.0, 1 / 8)) rtol = 1e-3
        end

        @testset "a varying step size disturbs the pressure less" begin
            # The step alternates between 1/8 and 1/16.
            function alternating(; kwargs...)
                f, integrator = init_monolithic(models, smooth, dynamic, 3.75, 1 / 8; kwargs...)
                p = Pair{Float64, Float64}[]
                for Δt in repeat([1 / 8, 1 / 16], 20)
                    Thunderbolt.SciMLBase.set_proposed_dt!(integrator, Δt)
                    step!(integrator)
                    push!(p, integrator.t => getvariable(integrator.u, f, :pₗᵥ))
                end
                return p
            end
            fine = pressure_series(models, smooth, dynamic, 3.75, 1 / 64)
            defect(p) = maximum(abs(pₜ - fine[round(Int, 64t)]) for (t, pₜ) in p[(end-7):end])
            @test defect(alternating(; flow...)) < 0.5 * defect(alternating())
        end

        @testset "the real circuit" begin
            real_circuit = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false)
            real_coupler = LumpedFluidSolidCoupler(
                [ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ)],
                :d,
            )
            f, u = solve_monolithic(
                models,
                real_circuit,
                dynamic,
                2.0,
                1 / 8;
                coupler = real_coupler,
                flow...,
            )
            (; dh, integrator) = f.structural
            z = structural_state(f, u)
            @test Thunderbolt.compute_chamber_volume(f.structural, z, "LVChamberSurface", :d) ≈
                  getvariable(u, f, :Vₗᵥ) rtol = 1e-8
            rate = zero(z)
            Thunderbolt.algebraic_rate!(
                rate,
                Thunderbolt._algebraic_term(integrator, dh),
                dh,
                z,
                2.0,
            )
            @test chamber_flow(f, u) ≈ rate[only(algebraic_dofs(dh, :Vₗᵥ))] rtol = 1e-5
        end

        @testset "the tangent of the stage" begin
            f, integrator = init_monolithic(models, smooth, dynamic, 1.0, 0.5; flow...)
            step!(integrator)
            stage = integrator.cache.stage.stage_function
            z =
                integrator.cache.stage.z .+
                1e-3 .* _pinned_uniform(length(integrator.cache.stage.z), 5)
            δ = _pinned_uniform(length(z), 6) .- 0.5
            r = zero(z)
            @test Thunderbolt.update_stage_linearization!(stage, r, z)
            Jδ = Thunderbolt.getJ(Thunderbolt.getoperator(stage)) * δ
            r₊, r₋ = zero(z), zero(z)
            Thunderbolt.evaluate_stage_residual!(stage, r₊, z .+ 1e-6 .* δ)
            Thunderbolt.evaluate_stage_residual!(stage, r₋, z .- 1e-6 .* δ)
            @test Jδ ≈ (r₊ .- r₋) ./ 2e-6 rtol = 1e-6
        end
    end

    @testset "the circuit states converge" begin
        # A smooth volume which is not linear in time, so the θ-method has an error to reduce.
        W(t) = V₀ * (1 - 0.004 * sin(0.3t)^2)
        smooth = Thunderbolt.DummyLumpedCircuitModel(W)
        error_at(Δt) = begin
            f, u = solve_monolithic(ideal_lv_models(1e-3), smooth, dynamic, 4.0, Δt)
            abs(getvariable(u, f, :V) - W(4.0))
        end
        coarse, fine = error_at(1.0), error_at(0.5)
        # Second order, which a rate of the previous step taken at the wrong time loses.
        @test 0 < fine < 0.35 * coarse
    end
end

"""
    two_chamber_state(; seed = 7, device = SequentialCPUDevice())

A passive left heart with one [`Thunderbolt.Pressure3D0DVolumeCoupler`](@ref) per chamber, its
operator, and a fixed pseudo-random state to assemble at.

The couplers tie over the *closed* chamber surfaces, endocardium plus the matching face of the
valvular plate, which is what makes their volume integral the enclosed volume. The two chamber
pressures are the only unknowns outside the mesh, and they exist because the two facet terms say
so -- nothing here declares them a second time. The state is deliberately not a solution, for the
reason given at [`single_chamber_state`](@ref).

`inner_solver` is the linear solver of the stage, which decides the layout of the system matrix.
`device` is the operator's assembly device, sequential by default; the threaded-vs-sequential
equivalence testset builds the fixture a second time with `PolyesterDevice()`. Everything upstream of
the operator -- the coordinate system included -- is assembled sequentially either way, so that the
two arms of that comparison differ in the operator's device and in nothing else.

Returns `(; f, op, u, volumes, pressure_symbols, chamber_surface_names, pressure_dofs, n_u, models,
mesh, dbcs)`.
"""
function two_chamber_state(;
    seed = 7,
    device = Thunderbolt.SequentialCPUDevice(),
    inner_solver = LinearSolve.KrylovJL_GMRES(),
)
    scaling_factor = 3.9
    mesh = generate_ideal_lh_mesh(
        6,
        1,
        2,
        2;
        inner_radius       = scaling_factor * 0.7,
        outer_radius       = scaling_factor * 1.0,
        longitudinal_upper = 0.4,
        apex_inner         = scaling_factor * 1.3,
        apex_outer         = scaling_factor * 1.5,
    )

    # The coordinate system is ventricular -- the atrium has no long axis of its own -- so it is
    # built on that subdomain alone, off the ventricular surfaces, with the interior annulus sheet
    # standing in for the basal one. The atrium carries a constant frame instead.
    cs = compute_lv_coordinate_system(
        mesh;
        subdomains       = ["ventricle"],
        axes             = compute_lv_axes(mesh; base = "MitralAnnulus", apex = "Apex"),
        base_name        = "MitralAnnulus",
        endocardium_name = "LVEndocardium",
        epicardium_name  = "LVEpicardium",
        strategy         = Thunderbolt.AssemblyStrategy(Thunderbolt.SequentialCPUDevice()),
    )
    ventricle_microstructure = create_microstructure_model(
        cs,
        LagrangeCollection{1}()^3,
        ODB25LTMicrostructureParameters(αendo = deg2rad(80.0), αepi = deg2rad(-65.0));
        subdomains = ["ventricle"],
    )
    atrium_microstructure = ConstantCoefficient(
        OrthotropicMicrostructure(Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))),
    )

    pressure_symbols = (:pₗᵥ, :pₗₐ)
    # The closed chamber surfaces: endocardium plus the plate face that caps it.
    chamber_surface_names = ("LVChamberSurface", "LAChamberSurface")
    couplers = ntuple(2) do i
        Pressure3D0DVolumeCoupler(chamber_surface_names[i], :d, pressure_symbols[i])
    end
    # The plate is a stiff closure, not tissue: both chamber pressures act on it, and it carries
    # them without bulging. Same parameters as the `cm03_3d0d-coupling` tutorial.
    plate_material = PK1Model(
        BioNeoHookean(; α = 16000.0, mpU = SimpleCompressionPenalty(16000.0)),
        NoMicrostructureModel(),
    )
    # All three subdomains carry both couplers: the declarations have to agree across a domain
    # split, and each coupler only ever traverses the facets of its own chamber. The plate is not
    # along for the ride here -- both of its faces are tying facets, so its own model is what
    # declares them, and the pressure of a closed cavity does act on it.
    models = Dict(
        "ventricle" => QuasiStaticModel(
            :d,
            PK1Model(Guccione1991PassiveModel(), ventricle_microstructure),
            couplers,
        ),
        "atrium" => QuasiStaticModel(
            :d,
            PK1Model(Guccione1991PassiveModel(), atrium_microstructure),
            couplers,
        ),
        "valvular-plane" => QuasiStaticModel(:d, plate_material, couplers),
    )

    dbcs = [
        Dirichlet(:d, getnodeset(mesh, "MyocardialAnchor1"), (x, t) -> (0.0, 0.0, 0.0), [1, 2, 3]),
        Dirichlet(:d, getnodeset(mesh, "MyocardialAnchor2"), (x, t) -> (0.0, 0.0), [2, 3]),
        Dirichlet(:d, getnodeset(mesh, "MyocardialAnchor3"), (x, t) -> (0.0,), [3]),
        Dirichlet(:d, getnodeset(mesh, "MyocardialAnchor4"), (x, t) -> (0.0,), [3]),
    ]
    # The default facet rule is exact for this bilinear-geometry volume functional, and the chamber
    # volume is the enclosed volume only where the surface is closed *and* the rule is exact.
    # The couplers contribute the volume integral of each chamber row; this term closes the rows
    # with the volumes held in its buffer.
    volumes = zeros(length(pressure_symbols))
    f = Thunderbolt._semidiscretize(
        models,
        FiniteElementDiscretization(
            Dict(:d => LagrangeCollection{1}()^3);
            dbcs,
            assembly_strategy = Thunderbolt.AssemblyStrategy(device),
        ),
        mesh,
        Thunderbolt.PrescribedChamberVolumes(collect(pressure_symbols), volumes),
    )

    dh = f.dh
    pressure_dofs = [only(algebraic_dofs(dh, sym)) for sym in pressure_symbols]
    n_u = ndofs(dh) - length(pressure_symbols)

    # The couplers declare the pressures as the tail of their tying facets, so the stage operator
    # needs no hand-built strategy.
    solver = HomotopyPathSolver(NewtonRaphsonSolver(; max_iter = 10, tol = 1e-2, inner_solver))
    op = Thunderbolt.setup_stage_operator(
        f,
        solver,
        Thunderbolt.setup_local_solver_cache(f, solver),
        PINNED_T,
    )

    u = 0.05 .* (_pinned_uniform(Thunderbolt.solution_size(f), seed) .- 0.5)
    u[pressure_dofs] .= PINNED_PRESSURE

    return (;
        f,
        op,
        u,
        volumes,
        pressure_symbols,
        chamber_surface_names,
        pressure_dofs,
        n_u,
        models,
        mesh,
        dbcs,
    )
end

"""
    deformed_coordinates(dh, u)

The grid's nodes moved by the displacement field in `u`.

With a linear geometry and a linear displacement interpolation the deformed mesh is exactly the mesh
with moved nodes, so the deformed chamber volume follows from node positions alone -- independently
of how the operator computes it.
"""
function deformed_coordinates(dh, u)
    grid = dh.grid
    displacements = zeros(Vec{3, Float64}, getnnodes(grid))
    for sdh in dh.subdofhandlers
        displacement_range = dof_range(sdh, :d)
        for cellid in sdh.cellset
            dofs = celldofs(dh, cellid)[displacement_range]
            for (i, nodeid) in enumerate(getcells(grid, cellid).nodes)
                displacements[nodeid] = Vec(ntuple(c -> u[dofs[3*(i-1)+c]], 3))
            end
        end
    end
    return [
        Ferrite.get_node_coordinate(node) + displacements[i] for
        (i, node) in enumerate(getnodes(grid))
    ]
end

@testset "Two-chamber 3D-0D operator" begin
    state = two_chamber_state()
    dh = state.f.dh
    integrator = state.f.integrator
    n_chambers = length(state.pressure_symbols)

    @testset "declared unknowns" begin
        # The couplers own the pressures, so the model derives them rather than being told.
        for model in values(state.models)
            @test collect(Thunderbolt.algebraic_variables(model)) == collect(state.pressure_symbols)
        end
        @test dh.algebraic_names == collect(state.pressure_symbols)
        @test state.pressure_dofs == state.n_u .+ (1:n_chambers)
        # A subdomain's facet items see the pressures of the chambers it touches -- and the cell sweep
        # of the same subdomain sees none of them.
        for sdh in dh.subdofhandlers
            touched = [
                any(facet -> facet[1] ∈ sdh.cellset, getfacetset(dh.grid, name)) for
                name in state.chamber_surface_names
            ]
            @test Thunderbolt.FerriteOperators.facet_item_global_dofs(integrator, sdh) ==
                  state.pressure_dofs[touched]
            @test isempty(Thunderbolt.FerriteOperators.global_dofs(integrator, sdh))
        end
        @test Thunderbolt.FerriteOperators.algebraic_items(
            Thunderbolt._algebraic_term(integrator, dh),
            dh,
        ) == [[dof] for dof in state.pressure_dofs]
        # ... and the function publishes them by name.
        for (symbol, dof) in zip(state.pressure_symbols, state.pressure_dofs)
            @test Thunderbolt.solution_indices(state.f, symbol) == dof:dof
        end
    end

    @testset "facet coverage" begin
        declared = [
            facet for sdh in dh.subdofhandlers for
            facet in Thunderbolt.FerriteOperators.facet_items(integrator, sdh)
        ]
        surfaces = union(
            getfacetset(dh.grid, "LVChamberSurface"),
            getfacetset(dh.grid, "LAChamberSurface"),
        )
        @test length(declared) == length(surfaces)
        @test Set(declared) == Set(surfaces)
        for name in ("LVEndocardium", "LAEndocardium", "LVValvularPlane", "LAValvularPlane")
            @test Set(getfacetset(dh.grid, name)) ⊆ Set(declared)
        end

        # `facet_items` filters per subdomain, so the plate's faces reach the operator only because
        # the plate's own model declares them. Its wedges and its hexahedra are handled apart, so
        # the subdomain is several subhandlers.
        plate_cells = getcellset(dh.grid, "valvular-plane")
        plate_sdhs = [sdh for sdh in dh.subdofhandlers if all(∈(plate_cells), sdh.cellset)]
        @test !isempty(plate_sdhs)
        plate_declared = [
            facet for sdh in plate_sdhs for
            facet in Thunderbolt.FerriteOperators.facet_items(integrator, sdh)
        ]
        @test !isempty(plate_declared)
        @test Set(plate_declared) == union(
            getfacetset(dh.grid, "LVValvularPlane"),
            getfacetset(dh.grid, "LAValvularPlane"),
        )
    end

    V⁰ᴰ = [120.0, 60.0]
    state.volumes .= V⁰ᴰ
    ctx = Thunderbolt.TimeIntegrationContext(PINNED_T, 0.0, 0.0)
    J, r = assemble_pair(state.op, state.u, nothing, ctx)

    @testset "both chambers are exercised" begin
        @test size(J) == (state.n_u + n_chambers, state.n_u + n_chambers)
        for dof in state.pressure_dofs
            @test maximum(abs, J[dof, :]) > 0
            @test maximum(abs, J[:, dof]) > 0
            @test abs(r[dof]) > 0
        end
    end

    @testset "coupling sparsity is each tying surface" begin
        # The pressure column carries the displacement dofs of the cells owning one of ITS tying
        # facets and nothing of the rest of the mesh. Known limitation of the inferred pattern: the
        # facet items of a subdomain share one tail, so where a subdomain touches several chambers
        # every pressure is coupled to the tying cells of all of them. Here that is the plate, whose
        # cells all touch both chambers, so only the two rows of the pressures themselves are added.
        for (i, name) in enumerate(state.chamber_surface_names)
            adjacent = unique!(
                reduce(vcat, [celldofs(dh, facet[1]) for facet in getfacetset(dh.grid, name)]),
            )
            rows = rowvals(state.op.J)[nzrange(state.op.J, state.pressure_dofs[i])]
            @test filter(≤(state.n_u), rows) == sort(adjacent)
            @test filter(>(state.n_u), rows) == state.pressure_dofs
            @test length(adjacent) < state.n_u
        end
    end

    @testset "each chamber row is its closed volume" begin
        # The chamber row measures `-∮ (x + d) ⋅ n̂ dΓ / 3`, which is the enclosed volume only on a
        # closed surface -- and then it agrees with the single-axis form `-∮ xᵢ n̂ᵢ dΓ` for every
        # axis. The plate is meshed, so the closure moves with the wall and the deformed surface is
        # still closed.
        deformed = deformed_coordinates(dh, state.u)
        for (i, name) in enumerate(("LVChamberSurface", "LAChamberSurface"))
            volumes = surface_volumes(dh.grid, getfacetset(dh.grid, name), deformed)
            @test volumes[1] ≈ volumes[2] rtol = 1.0e-10
            @test volumes[1] ≈ volumes[3] rtol = 1.0e-10
            @test r[state.pressure_dofs[i]] ≈ -volumes[1] - V⁰ᴰ[i] rtol = 1.0e-10
        end
    end

    @testset "each chamber volume is its own surface" begin
        # One sweep per chamber over an operator whose facet items carry both: a facet of the other
        # chamber contributes nothing, which is what makes the two values differ and what makes each
        # of them the row's own integral half.
        volumes =
            [Thunderbolt.chamber_volume(state.op, sym, state.u) for sym in state.pressure_symbols]
        for (i, V) in pairs(volumes)
            @test V ≈ r[state.pressure_dofs[i]] + V⁰ᴰ[i] rtol = 1.0e-12
        end
        @test !isapprox(volumes[1], volumes[2]; rtol = 1.0e-3)

        # A name no coupler declared would have every facet decline, which the engine reads as a
        # legitimate empty sum -- so the entry point rejects it rather than reporting a zero volume.
        err =
            @test_throws ArgumentError Thunderbolt.chamber_volume(state.op, :not_a_chamber, state.u)
        @test occursin("no tying facets for a chamber named", err.value.msg)
    end

    @testset "the linear solver decides the block layout" begin
        # A block solver asks for [field dofs | algebraic dofs]; the entries are the same.
        blocked = two_chamber_state(;
            inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
        )
        blocked.volumes .= V⁰ᴰ
        @test blocked.op.J isa BlockMatrix{Float64, Matrix{SparseMatrixCSC{Float64, Int}}}
        @test blocklengths(axes(blocked.op.J, 1)) == [state.n_u, n_chambers]
        J_blocked, r_blocked = assemble_pair(blocked.op, blocked.u, nothing, ctx)
        @test approx_entrywise(J_blocked, J)
        @test approx_entrywise(r_blocked, r)
    end

    @testset "the stage operator has room for the constraints of every model" begin
        plain = semidiscretize(
            QuasiStaticModel(:d, state.models["valvular-plane"].material_model, ()),
            FiniteElementDiscretization(Dict(:d => LagrangeCollection{1}()^3)),
            generate_mesh(Hexahedron, (1, 1, 1)),
        )
        solver = HomotopyPathSolver(NewtonRaphsonSolver())
        strategy = Thunderbolt._stage_strategy(
            Thunderbolt.get_strategy(plain),
            plain.integrator,
            plain.dh,
            plain.ch,
            solver,
        )
        spec = Thunderbolt.FerriteOperators.operator_specification(strategy.form)
        @test spec.pattern.constraint_handler === plain.ch
    end

    @testset "V⁰ᴰ enters each chamber row alone" begin
        # `r[p] -= V⁰ᴰ` is the whole dependence, so swapping the two reference volumes has to move
        # the two chamber entries by the difference and nothing else at all.
        swapped = reverse(V⁰ᴰ)
        state.volumes .= swapped
        J′, r′ = assemble_pair(state.op, state.u, nothing, ctx)
        state.volumes .= V⁰ᴰ
        Δ = r′ - r
        @test Δ[state.pressure_dofs] ≈ V⁰ᴰ - swapped rtol = 1.0e-12
        others = setdiff(1:length(r), state.pressure_dofs)
        @test maximum(abs, Δ[others]) ≈ 0 atol = 1.0e-12 * maximum(abs, r)
        @test approx_entrywise(J′, J)
    end
end

@testset "Two-chamber monolithic 3D-0D operator" begin
    # The couplings are listed against the order of the pressure inputs of the circuit.
    state = two_chamber_state()
    circuit = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false, la_pressure_given = false)
    coupler = LumpedFluidSolidCoupler(
        [
            ChamberVolumeCoupling("LAChamberSurface", :Vₗₐ, :pₗₐ, :pₗₐ),
            ChamberVolumeCoupling("LVChamberSurface", :Vₗᵥ, :pₗᵥ, :pₗᵥ),
        ],
        :d,
    )
    models =
        Dict(name => QuasiStaticModel(:d, model.material_model) for (name, model) in state.models)
    f = semidiscretize(
        RSAFDQ2022Model(models, circuit, coupler),
        FiniteElementDiscretization(Dict(:d => LagrangeCollection{1}()^3); state.dbcs),
        state.mesh,
    )
    dh = f.dh
    solver = BackwardEulerSolver(;
        inner_solver = NewtonRaphsonSolver(;
            inner_solver = SchurComplementLinearSolver(LinearSolve.UMFPACKFactorization()),
        ),
    )
    op = Thunderbolt.setup_stage_operator(
        f,
        solver,
        Thunderbolt.setup_local_solver_cache(f, solver.inner_solver),
        PINNED_T,
    )

    dof(symbol) = only(algebraic_dofs(dh, symbol))
    cdofs = [dof(symbol) for symbol in Thunderbolt.state_symbols(circuit)]
    Δt = 0.5
    u = 0.05 .* (_pinned_uniform(Thunderbolt.solution_size(f), 3) .- 0.5)
    Thunderbolt.default_initial_state!(view(u, cdofs), circuit)
    u[dof(:pₗᵥ)], u[dof(:pₗₐ)] = 0.5, 0.9
    uprev = copy(u)
    uprev[cdofs] .*= 0.98
    v = (u .- uprev) ./ Δt
    r = zeros(ndofs(dh))
    ctx = Thunderbolt.TimeIntegrationContext(PINNED_T, Δt, Δt)
    Thunderbolt.FerriteOperators.evaluate!(op, r, (u = u, uprev = uprev, v = v), nothing, ctx)

    @testset "each chamber row balances its own volume" for (p, V) in ((:pₗᵥ, :Vₗᵥ), (:pₗₐ, :Vₗₐ))
        @test r[dof(p)] ≈ Thunderbolt.chamber_volume(op, p, u) - u[dof(V)] rtol = 1e-12
    end

    @testset "the circuit reads each pressure in its own input" begin
        input = zeros(2)
        for p in (:pₗᵥ, :pₗₐ)
            input[Thunderbolt.get_parameter_symbol_index(circuit, p)] = u[dof(p)]
        end
        function rate(input)
            du = zeros(length(cdofs))
            Thunderbolt.lumped_driver!(du, u[cdofs], PINNED_T, input, circuit)
            return du
        end
        @test r[cdofs] ≈ v[cdofs] - rate(input) rtol = 1e-12
        @test !(rate(input) ≈ rate(reverse(input)))
    end
end

@testset "Threaded vs sequential two-chamber equivalence" begin
    # The only genuine multi-worker exercise of the full coupled operator (cells + facet items +
    # algebraic items + global dofs): the atomic scatter under `PolyesterDevice` has to reproduce
    # the sequential assembly, entry for entry up to summation order (never `==`, see
    # `approx_entrywise`). Needs a worker with more than one thread -- `runtests.jl` gives every
    # worker `INTEGRATION_THREADS` of them.
    seq = two_chamber_state()
    par = two_chamber_state(device = Thunderbolt.PolyesterDevice())

    seq.volumes .= par.volumes .= [120.0, 60.0]
    ctx = Thunderbolt.TimeIntegrationContext(PINNED_T, 0.0, 0.0)
    J_seq, r_seq = assemble_pair(seq.op, seq.u, nothing, ctx)
    J_par, r_par = assemble_pair(par.op, par.u, nothing, ctx)

    @test approx_entrywise(J_par, J_seq)
    @test approx_entrywise(r_par, r_seq)

    # The chamber-volume reduction takes the same threaded route: per-worker partials folded in
    # worker order, so the value is the sequential one up to summation order.
    for sym in seq.pressure_symbols
        @test Thunderbolt.chamber_volume(par.op, sym, par.u) ≈
              Thunderbolt.chamber_volume(seq.op, sym, seq.u) rtol = 1.0e-12
    end
end
