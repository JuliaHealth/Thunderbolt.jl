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

    stretch = DofFieldCoefficient(ep_mesh, :λ => LagrangeCollection{1}())
    fill!(stretch.values, 1.0)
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
    ep_model = ReactionDiffusionSplit(
        MonodomainModel(
            ConstantCoefficient(1.0),
            ConstantCoefficient(1.0),
            ConstantCoefficient(SymmetricTensor{2, 3}((0.1, 0.0, 0.0, 0.02, 0.0, 0.02))),
            stimulus,
            cell_model,
            (; λ = stretch),
            :φₘ,
            :s,
        ),
    )
    ep_discretization = FiniteElementDiscretization(Dict(:φₘ => LagrangeCollection{1}()))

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
    mech_discretization = FiniteElementDiscretization(
        Dict(:d => LagrangeCollection{1}()^3);
        dbcs = [clamp("left"), clamp("right")],
    )

    model = ElectromechanicsModel(
        ep_model,
        mech_model,
        (stretch => FiberStretch(:d, microstructure), calcium => (:s, :Ca)),
    )
    coupledfun =
        semidiscretize(model, (ep_discretization, mech_discretization), (ep_mesh, mech_mesh))
    epfun = semidiscretize(ep_model, ep_discretization, ep_mesh)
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

    @testset "Solution layout" begin
        (; coupledfun, epfun) = uncoupled
        @test Set(solution_variable_names(coupledfun)) == Set([:φₘ, :s, :d])
        @test solution_indices(coupledfun, :φₘ) == solution_indices(epfun, :φₘ)
        @test first(solution_indices(coupledfun, :d)) == solution_size(epfun) + 1
    end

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
        @test minimum(coupled.stretch.values) < 0.95
        @test maximum(coupled.stretch.values) > 1.05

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
