# # [Electromechanics Tutorial 1: A Contracting Bar](@id em-tutorial_simple-electromechanics)
#
# This tutorial shows how to couple an electrophysiology model with a mechanical model, where the
# two live on different meshes.
#
# ## Introduction
#
# Cardiac electromechanics is coupled in two directions.
# The electrical activation releases calcium, which makes the tissue contract
# (excitation-contraction coupling).
# The deformation in turn opens stretch activated ion channels, which changes the electrical
# activity (mechano-electric feedback).
#
# We use the smallest model with both directions.
# The electrophysiology is a monodomain model with the cell model by [AliPan:1996:stm](@citet),
# extended by a stretch activated current and a calcium transient in the spirit of
# [NasPan:2004:eme](@citet) and [PanKelNas:2005:sop](@citet):
#
# ```math
# \begin{aligned}
#   \partial_t \varphi &= \nabla \cdot \boldsymbol{\kappa} \nabla \varphi + c_t \left( k \varphi (\varphi - a)(1 - \varphi) - \varphi s - G_{\mathrm{s}} \max(\lambda - 1, 0) (\varphi - E_{\mathrm{s}}) \right) + I_{\mathrm{stim}} \, , \\
#   \partial_t s &= c_t \, \epsilon(\varphi, s) \left( -s - k \varphi (\varphi - a - 1) \right) \, , \\
#   \partial_t \mathrm{Ca} &= c_t \, \epsilon_{\mathrm{Ca}} (\varphi - \mathrm{Ca}) \, .
# \end{aligned}
# ```
#
# Here $\lambda = ||\bm{F} \cdot \bm{f}_0||$ is the fiber stretch, which comes from the mechanics.
# The mechanics is quasi-static with an active stress proportional to the calcium concentration,
# which comes from the electrophysiology:
#
# ```math
# \bm{P} = \partial_{\bm{F}} \psi(\bm{F}) + T_{\mathrm{max}} \, \mathrm{Ca} \, \frac{(\bm{F} \cdot \bm{f}_0) \otimes \bm{f}_0}{||\bm{F} \cdot \bm{f}_0||} \, .
# ```
#
# The coupled problem is solved with operator splitting on two levels.
# The outer split separates electrophysiology and mechanics.
# The electrophysiology is split again into reaction and diffusion, as in the
# [spiral wave tutorial](@ref ep-tutorial_spiral-wave), while the mechanics is solved monolithically:
#
# ```
# coupled problem ─┬─ electrophysiology ─┬─ diffusion  (backward Euler)
#                  │                     └─ reaction   (forward Euler)
#                  └─ mechanics             (Newton)
# ```
#
# !!! note
#     This is a demonstrator for the coupling infrastructure and not a physiological model.
#     The electrophysiology is solved on the reference configuration, i.e. the deformation does not
#     change the conductivity, and the coupling is a first order staggered scheme in which the
#     stretch seen by the cells lags one mechanical step behind.
#
# ## Commented Program
using Thunderbolt, LinearSolve, StaticArrays, OrdinaryDiffEqOperatorSplitting

# ### Two meshes
# Our domain is a bar.
# The action potential has a steep front, while the displacement field is smooth, so we resolve the
# electrophysiology with a finer mesh than the mechanics.
# The two meshes do not have to match in any way.
# To make this point they do not even share the element type here.
corners = (Vec((0.0, 0.0, 0.0)), Vec((10.0, 1.0, 1.0)))
ep_mesh = generate_mesh(Tetrahedron, (40, 4, 4), corners...)
mech_mesh = generate_mesh(Hexahedron, (10, 2, 2), corners...);

# The fibers run along the bar.
microstructure = ConstantCoefficient(
    OrthotropicMicrostructure(Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))),
);

# ### Electrophysiology
# The cell model wraps the Aliev-Panfilov model and adds the stretch activated current and the
# calcium transient.
cell_model = Thunderbolt.StretchActivatedAlievPanfilovModel(;
    ap = Thunderbolt.AlievPanfilovModel(a = 0.15),
    Gₛ = 1.0,
);
# We start the wave by stimulating the left end of the bar for 2 ms.
stimulation_protocol = Thunderbolt.AnalyticalTransmembraneStimulationProtocol(
    AnalyticalCoefficient(
        (x, t) -> x[1] < 0.5 && t < 2.0 ? 0.5 : 0.0,
        CartesianCoordinateSystem(ep_mesh),
    ),
    [SVector((0.0, 2.1))],
);
# The sixth argument of the monodomain model is what the cell model is handed as its `x`.
# In the other tutorials this is a coordinate.
# In general it is a named tuple of coefficients, and the cell model used here reads the fiber
# stretch from it as `x.λ`.
# The stretch will change during the simulation.
# We therefore use a coefficient which interpolates a nodal field and whose values can be
# overwritten.
# As long as nothing is deformed the stretch is 1.
stretch = DofFieldCoefficient(ep_mesh, :λ => LagrangeCollection{1}())
fill!(stretch.values, 1.0);
ep_model = ReactionDiffusionSplit(
    MonodomainModel(
        ConstantCoefficient(1.0),
        ConstantCoefficient(1.0),
        ConstantCoefficient(SymmetricTensor{2, 3}((0.1, 0.0, 0.0, 0.02, 0.0, 0.02))),
        stimulation_protocol,
        cell_model,
        (; λ = stretch),
        :φₘ,
        :s,
    ),
);
ep_discretization = FiniteElementDiscretization(Dict(:φₘ => LagrangeCollection{1}()));

# ### Mechanics
# The active stress needs the calcium concentration on the mechanical mesh, for which we use the
# same kind of coefficient.
calcium = DofFieldCoefficient(mech_mesh, :Ca => LagrangeCollection{1}());

# The remaining setup follows the [first mechanics tutorial](@ref mechanics-tutorial_simple-active-stress).
# The sarcomere model has no dynamics, so that the active tension is the maximal tension scaled by
# the calcium concentration.
mech_model = QuasiStaticModel(
    :d,
    ActiveStressModel(
        Guccione1991PassiveModel(),
        SimpleActiveStress(; Tmax = 10.0),
        CaDrivenInternalSarcomereModel(ConstantStretchModel(), calcium),
        microstructure,
    ),
);
# We clamp both ends of the bar.
# When the wave enters from the left, the active part of the bar shortens and stretches the part
# which is still at rest, which is the situation where the stretch activated current matters.
clamp(facetset) = Dirichlet(:d, getfacetset(mech_mesh, facetset), (x, t) -> zero(x), [1, 2, 3])
mech_discretization = FiniteElementDiscretization(
    Dict(:d => LagrangeCollection{1}()^3);
    dbcs = [clamp("left"), clamp("right")],
);

# ### Coupling
# We now have two models which do not know of each other.
# What is missing is the exchange of data between them.
# Each exchange names the coefficient to fill and where its values come from.
# For the mechano-electric feedback the stretch is filled with the fiber stretch of the displacement
# field.
# For the excitation-contraction coupling the calcium coefficient is filled with the state `:Ca` of
# the cell models.
model = ElectromechanicsModel(
    ep_model,
    mech_model,
    (stretch => FiberStretch(:d, microstructure), calcium => (:s, :Ca)),
);
# The coupled model is discretized with one discretization and one mesh per subproblem.
# The result is a split function with the electrophysiology as first and the mechanics as second
# subproblem.
# The electrophysiology is itself a split function with a diffusion part and a pointwise reaction
# part.
# In an operator splitting scheme the exchange happens right before a subproblem is advanced in
# time, including the interpolation between the two meshes.
coupledfun =
    semidiscretize(model, (ep_discretization, mech_discretization), (ep_mesh, mech_mesh));

# ### Time integration
# The solver mirrors the structure of the split function.
# The electrophysiology is solved as in the [spiral wave tutorial](@ref ep-tutorial_spiral-wave).
ep_timestepper = LieTrotterGodunov((
    BackwardEulerSolver(inner_solver = KrylovJL_CG(atol = 1e-8, rtol = 1e-7)),
    ForwardEulerCellSolver(),
));
# The mechanical model has no time derivative, so that each time step is a nonlinear solve.
mech_timestepper = HomotopyPathSolver(
    NewtonRaphsonSolver(max_iter = 10, inner_solver = LinearSolve.UMFPACKFactorization()),
);
timestepper = LieTrotterGodunov((ep_timestepper, mech_timestepper));

# The electrophysiology needs a smaller time step than the mechanics.
# We therefore solve the mechanics once per millisecond and let the electrophysiology take four
# steps in between.
dt = TreeOption(coupledfun, 1.0)
dt[1] .= 0.25
dtvis = 10.0
tspan = (0.0, 500.0);
tspan = (0.0, dtvis); #hide

# The default initial condition is the resting state of the cell model and an undeformed bar.
u₀ = create_initial_condition(coupledfun)
problem = OperatorSplittingProblem(coupledfun, u₀, tspan)
integrator = init(problem, timestepper; dt, verbose = false);

# ### Solve
# We write one output per mesh.
# The solution variables of both subproblems can be addressed by name through the coupled function.
io_ep = ParaViewWriter("EM01_electrophysiology")
io_mech = ParaViewWriter("EM01_mechanics")
φₘ = solution_variable(coupledfun, :φₘ)
d = solution_variable(coupledfun, :d)
for (u, t) in TimeChoiceIterator(integrator, tspan[1]:dtvis:tspan[2])
    store_timestep!(io_ep, t, ep_mesh) do file
        Thunderbolt.store_timestep_field!(file, t, u, φₘ)
        Thunderbolt.store_timestep_field!(file, t, stretch.dh, stretch.values, :λ)
    end
    store_timestep!(io_mech, t, mech_mesh) do file
        Thunderbolt.store_timestep_field!(file, t, u, d)
        Thunderbolt.store_timestep_field!(file, t, calcium.dh, calcium.values, :Ca)
    end
end;

# !!! tip
#     Setting `Gₛ = 0.0` in the cell model switches the mechano-electric feedback off.
#     Comparing the two simulations shows that the stretch activated current depolarizes the tissue
#     ahead of the wave, so that the bar is activated earlier.

#md # ## References
#md # ```@bibliography
#md # Pages = ["em01_simple-electromechanics.md"]
#md # Canonical = false
#md # ```

#md # ## [Plain program](@id em-tutorial_simple-electromechanics-plain-program)
#md #
#md # Here follows a version of the program without any comments.
#md # The file is also available here: [`em01_simple-electromechanics.jl`](em01_simple-electromechanics.jl).
#md #
#md # ```julia
#md # @__CODE__
#md # ```
