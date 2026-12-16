using Thunderbolt, LinearSolve, StaticArrays, OrdinaryDiffEqOperatorSplitting

corners = (Vec((0.0, 0.0, 0.0)), Vec((10.0, 1.0, 1.0)))
ep_mesh = generate_mesh(Tetrahedron, (40, 4, 4), corners...)
mech_mesh = generate_mesh(Hexahedron, (10, 2, 2), corners...);

microstructure = ConstantCoefficient(
    OrthotropicMicrostructure(Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))),
);

cell_model = Thunderbolt.StretchActivatedAlievPanfilovModel(;
    ap = Thunderbolt.AlievPanfilovModel(a = 0.15),
    Gₛ = 1.0,
);

stimulation_protocol = Thunderbolt.AnalyticalTransmembraneStimulationProtocol(
    AnalyticalCoefficient(
        (x, t) -> x[1] < 0.5 && t < 2.0 ? 0.5 : 0.0,
        CartesianCoordinateSystem(ep_mesh),
    ),
    [SVector((0.0, 2.1))],
);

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

calcium = DofFieldCoefficient(mech_mesh, :Ca => LagrangeCollection{1}());

mech_model = QuasiStaticModel(
    :d,
    ActiveStressModel(
        Guccione1991PassiveModel(),
        SimpleActiveStress(; Tmax = 10.0),
        CaDrivenInternalSarcomereModel(ConstantStretchModel(), calcium),
        microstructure,
    ),
);

clamp(facetset) = Dirichlet(:d, getfacetset(mech_mesh, facetset), (x, t) -> zero(x), [1, 2, 3])
mech_discretization = FiniteElementDiscretization(
    Dict(:d => LagrangeCollection{1}()^3);
    dbcs = [clamp("left"), clamp("right")],
);

model = ElectromechanicsModel(
    ep_model,
    mech_model,
    (stretch => FiberStretch(:d, microstructure), calcium => (:s, :Ca)),
);

coupledfun =
    semidiscretize(model, (ep_discretization, mech_discretization), (ep_mesh, mech_mesh));

ep_timestepper = LieTrotterGodunov((
    BackwardEulerSolver(inner_solver = KrylovJL_CG(atol = 1e-8, rtol = 1e-7)),
    ForwardEulerCellSolver(),
));

mech_timestepper = HomotopyPathSolver(
    NewtonRaphsonSolver(max_iter = 10, inner_solver = LinearSolve.UMFPACKFactorization()),
);
timestepper = LieTrotterGodunov((ep_timestepper, mech_timestepper));

dt = TreeOption(coupledfun, 1.0)
dt[1] .= 0.25
dtvis = 10.0
tspan = (0.0, 500.0);
tspan = (0.0, dtvis); #hide

u₀ = create_initial_condition(coupledfun)
problem = OperatorSplittingProblem(coupledfun, u₀, tspan)
integrator = init(problem, timestepper; dt, verbose = false);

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

# This file was generated using Literate.jl, https://github.com/fredrikekre/Literate.jl
