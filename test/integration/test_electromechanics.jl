using Test
using Thunderbolt
using LinearSolve
using StaticArrays
using OrdinaryDiffEqOperatorSplitting

# A bar clamped at both ends and stimulated at the left one. Electrophysiology lives on a
# tetrahedral mesh, mechanics on a coarser hexahedral one.
function electromechanical_bar(; Gₛ)
    corners = (Vec((0.0, 0.0, 0.0)), Vec((10.0, 1.0, 1.0)))
    ep_mesh = generate_mesh(Tetrahedron, (40, 4, 4), corners...)
    mech_mesh = generate_mesh(Hexahedron, (10, 2, 2), corners...)

    cell_model = Thunderbolt.StretchActivatedAlievPanfilovModel(;
        Gₛ,
        ap = Thunderbolt.AlievPanfilovModel(a = 0.15),
    )
    stimulus = Thunderbolt.AnalyticalTransmembraneStimulationProtocol(
        AnalyticalCoefficient(
            (x, t) -> x[1] < 0.5 && t < 2.0 ? 0.5 : 0.0,
            CartesianCoordinateSystem(ep_mesh),
        ),
        [SVector((0.0, 2.1))],
    )
    ep_model = MonodomainModel(
        ConstantCoefficient(1.0),
        ConstantCoefficient(1.0),
        ConstantCoefficient(SymmetricTensor{2, 3}((0.1, 0.0, 0.0, 0.02, 0.0, 0.02))),
        stimulus,
        cell_model,
        ConstantCoefficient(1.0),
        :φₘ,
        :s,
    )
    epfun = semidiscretize(
        ReactionDiffusionSplit(ep_model),
        FiniteElementDiscretization(Dict(:φₘ => LagrangeCollection{1}())),
        ep_mesh,
    )

    calcium = DofFieldCoefficient(mech_mesh, :Ca => LagrangeCollection{1}())
    microstructure = ConstantCoefficient(
        OrthotropicMicrostructure(Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))),
    )
    mech_model = QuasiStaticModel(
        :d,
        ActiveStressModel(
            Guccione1991PassiveModel(),
            SimpleActiveStress(; Tmax = 10.0),
            CaDrivenInternalSarcomereModel(ConstantStretchModel(), calcium),
            microstructure,
        ),
    )
    clamp(set) = Dirichlet(:d, getfacetset(mech_mesh, set), (x, t) -> zero(x), [1, 2, 3])
    mechfun = semidiscretize(
        mech_model,
        FiniteElementDiscretization(
            Dict(:d => LagrangeCollection{1}()^3);
            dbcs = [clamp("left"), clamp("right")],
        ),
        mech_mesh,
    )

    heatfun, cellfun = epfun.functions
    stretch = cellfun.x
    ep_block = 1:solution_size(epfun)
    mech_block = last(ep_block) .+ (1:solution_size(mechfun))
    stretch_synchronizer = ParameterSynchronizer(
        stretch,
        mech_block[solution_variable(mechfun, :d).dofs],
        FiberStretchTransfer(mechfun.dh, :d, microstructure, heatfun.dh, :φₘ),
    )
    calcium_synchronizer = ParameterSynchronizer(
        calcium.values,
        ep_block[solution_indices(epfun, :s, :Ca)],
        NodalIntergridInterpolation(heatfun.dh, calcium.dh, :φₘ, :Ca),
    )
    coupledfun = GenericSplitFunction(
        (epfun, mechfun),
        (ep_block, mech_block),
        (stretch_synchronizer, calcium_synchronizer),
    )
    return (; coupledfun, epfun, stretch, calcium)
end

ep_timestepper() = LieTrotterGodunov((
    BackwardEulerSolver(inner_solver = KrylovJL_CG(atol = 1e-10, rtol = 1e-10)),
    ForwardEulerCellSolver(),
))

function solve_coupled(; Gₛ, tspan = (0.0, 40.0), dt = 1.0, dt_ep = 0.25)
    setup = electromechanical_bar(; Gₛ)
    (; coupledfun) = setup
    timestepper = LieTrotterGodunov((
        ep_timestepper(),
        HomotopyPathSolver(
            NewtonRaphsonSolver(max_iter = 10, inner_solver = LinearSolve.UMFPACKFactorization()),
        ),
    ))
    dts = OrdinaryDiffEqOperatorSplitting.TreeOption(coupledfun, dt)
    dts[1] .= dt_ep
    problem = OperatorSplittingProblem(coupledfun, create_initial_condition(coupledfun), tspan)
    integrator = init(problem, timestepper; dt = dts, verbose = false)
    solve!(integrator)
    return (; setup..., integrator, u = integrator.u)
end

@testset "Electromechanics on two meshes" begin
    tspan = (0.0, 40.0)
    uncoupled = solve_coupled(; Gₛ = 0.0, tspan)
    coupled = solve_coupled(; Gₛ = 1.0, tspan)
    @test uncoupled.integrator.sol.retcode == Thunderbolt.SciMLBase.ReturnCode.Success
    @test coupled.integrator.sol.retcode == Thunderbolt.SciMLBase.ReturnCode.Success

    @testset "Excitation-contraction coupling" begin
        (; coupledfun, calcium, u) = uncoupled
        ca_ep = u[solution_indices(coupledfun, :s, :Ca)]
        # The wave has not reached the right end yet, so calcium is high on the left only.
        @test maximum(ca_ep) > 0.5
        @test minimum(ca_ep) < 1e-2
        # The mechanics sees the calcium of the electrophysiology, interpolated to its own mesh.
        @test maximum(calcium.values) ≈ maximum(ca_ep) rtol = 0.05
        @test all(x -> minimum(ca_ep) - 1e-12 ≤ x ≤ maximum(ca_ep) + 1e-12, calcium.values)
        @test maximum(abs, getvariable(u, coupledfun, :d)) > 0.1
    end

    @testset "Mechano-electric feedback" begin
        # Clamped at both ends, the active part of the bar shortens and stretches the passive part.
        @test minimum(coupled.stretch) < 0.95
        @test maximum(coupled.stretch) > 1.05

        φ₀ = getvariable(uncoupled.u, uncoupled.coupledfun, :φₘ)
        φ₁ = getvariable(coupled.u, coupled.coupledfun, :φₘ)
        @test count(>(0.5), φ₁) > count(>(0.5), φ₀)
    end

    @testset "Without feedback the electrophysiology is the standalone one" begin
        (; epfun) = uncoupled
        problem = OperatorSplittingProblem(epfun, create_initial_condition(epfun), tspan)
        integrator = init(problem, ep_timestepper(); dt = 0.25, verbose = false)
        solve!(integrator)
        nep = solution_size(epfun)
        @test uncoupled.u[1:nep] ≈ integrator.u rtol = 1e-8
    end
end
