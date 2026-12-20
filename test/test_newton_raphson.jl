using Test, Thunderbolt, Tensors
using DiffEqBase, OrdinaryDiffEqOperatorSplitting
import LinearSolve
import LinearSolve: UMFPACKFactorization, KrylovJL_GMRES
import LinearAlgebra: norm
import SparseArrays

# What `nlsolve!` asks of the stage it solves.
mutable struct CountingStage{S} <: Thunderbolt.AbstractStageFunction
    inner::S
    njacobian::Int
    nresidual::Int
end
CountingStage(inner) = CountingStage(inner, 0, 0)
Thunderbolt.getoperator(sf::CountingStage) = Thunderbolt.getoperator(sf.inner)
Thunderbolt.getfunction(sf::CountingStage) = Thunderbolt.getfunction(sf.inner)
Thunderbolt.stage_parameters(sf::CountingStage) = Thunderbolt.stage_parameters(sf.inner)
function Thunderbolt.update_stage_linearization!(
    sf::CountingStage,
    r::AbstractVector,
    z::AbstractVector,
)
    sf.njacobian += 1
    return Thunderbolt.update_stage_linearization!(sf.inner, r, z)
end
function Thunderbolt.evaluate_stage_residual!(
    sf::CountingStage,
    r::AbstractVector,
    z::AbstractVector,
)
    sf.nresidual += 1
    return Thunderbolt.evaluate_stage_residual!(sf.inner, r, z)
end

# A Newton monitor which records the times of the solves that end.
struct SolveLog
    times::Vector{Float64}
end
Thunderbolt.nonlinear_step_monitor(cache, t, f, u, ::SolveLog) = nothing
Thunderbolt.nonlinear_finalize_monitor(cache, t, f, log::SolveLog) = push!(log.times, t)

# A stretched cuboid: a solve from the unloaded state takes several Newton steps. A time integration
# hands its error norm to the Newton solver with each step. The tests below take none, so they hand
# over the norm of their solve themselves.
function cuboid_function(; load = 1.0, n = 2)
    mesh = generate_mesh(Hexahedron, (n, n, n))
    microstructure = ConstantCoefficient(
        OrthotropicMicrostructure(Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))),
    )
    dbcs = [
        Dirichlet(:d, getfacetset(mesh, "left"), (x, t) -> [0.0], [1])
        Dirichlet(:d, getfacetset(mesh, "front"), (x, t) -> [0.0], [2])
        Dirichlet(:d, getfacetset(mesh, "bottom"), (x, t) -> [0.0], [3])
        Dirichlet(:d, getfacetset(mesh, "right"), (x, t) -> [0.2load * t], [1])
        Dirichlet(:d, getfacetset(mesh, "top"), (x, t) -> [0.1load * t], [2])
        Dirichlet(:d, getfacetset(mesh, "back"), (x, t) -> [-0.1load * t], [3])
    ]
    return semidiscretize(
        QuasiStaticModel(:d, PK1Model(HolzapfelOgden2009Model(), microstructure)),
        FiniteElementDiscretization(Dict(:d => LagrangeCollection{1}()^3); dbcs),
        mesh,
    )
end

function cuboid_cache(newton; tol = nothing, kwargs...)
    f = cuboid_function(; kwargs...)
    integrator = init(QuasiStaticProblem(f, (0.0, 1.0)), HomotopyPathSolver(newton), dt = 1.0)
    tol === nothing ||
        Thunderbolt.set_error_norm!(integrator.cache, Thunderbolt.WeightedRMSNorm(tol, tol))
    return f, integrator.cache
end

# Start the load step from the unloaded state, as `perform_step!` would.
function prepare_step!(f, cache)
    fill!(cache.uₙ, 0.0)
    Thunderbolt.update_constraints!(f, cache, 1.0)
    Thunderbolt.set_stage_parameters!(
        cache.stage_function,
        Thunderbolt._homotopy_stage_evaluation(f, 1.0),
    )
    return cache.uₙ
end

# The textbook loop: residual and Jacobian together at every iterate, the last one included.
function eager_newton!(u, sf, tol, ch)
    J = Thunderbolt.getJ(Thunderbolt.getoperator(sf))
    r = zeros(size(J, 1))
    steps = 0
    while true
        fill!(r, 0.0)
        Thunderbolt.update_stage_linearization!(sf, r, u)
        apply_zero!(J, r, ch)
        norm(r[Ferrite.free_dofs(ch)]) < tol && steps > 0 && return steps
        u .-= SparseArrays.sparse(J) \ r
        steps += 1
    end
end

@testset "Newton assembles the Jacobian only for a step that is taken" begin
    tol = 1e-10
    # The reference loop below ends on the residual norm, so the solver has to as well.
    direct = NewtonRaphsonSolver(;
        inner_solver = UMFPACKFactorization(),
        convergence = ResidualTolerance(tol),
        max_iter = 20,
    )

    @testset "a converging solve" begin
        f, cache = cuboid_cache(direct)
        u = prepare_step!(f, cache)
        stage = CountingStage(cache.stage_function)
        @test Thunderbolt.nlsolve!(u, stage, cache.inner_solver_cache, 1.0)
        solution = copy(u)
        steps = cache.inner_solver_cache.iter
        @test steps ≥ 2
        @test stage.njacobian == steps
        @test stage.nresidual == steps

        reference = prepare_step!(f, cache)
        @test eager_newton!(reference, cache.stage_function, tol, Thunderbolt.getch(f)) == steps
        @test solution ≈ reference rtol = 1e-12
    end

    @testset "simplified Newton keeps the Jacobian of iteration 0" begin
        simplified = NewtonRaphsonSolver(;
            inner_solver = UMFPACKFactorization(),
            max_iter = 200,
            jacobian = FrozenJacobian(),
            enforce_monotonic_convergence = false,
        )
        # A frozen Jacobian only reaches a mild load.
        f, cache = cuboid_cache(simplified; load = 0.05, tol = 1e-6)
        u = prepare_step!(f, cache)
        stage = CountingStage(cache.stage_function)
        @test Thunderbolt.nlsolve!(u, stage, cache.inner_solver_cache, 1.0)
        @test stage.njacobian == 1
        @test stage.nresidual == cache.inner_solver_cache.iter
    end

    @testset "a solve which runs out of iterations" begin
        limited = NewtonRaphsonSolver(; inner_solver = UMFPACKFactorization(), max_iter = 1)
        f, cache = cuboid_cache(direct)
        cache_limited = Thunderbolt.setup_solver_cache(cache.stage_function, limited)
        Thunderbolt.set_error_norm!(cache_limited, Thunderbolt.WeightedRMSNorm(1e-14, 1e-14))
        u = prepare_step!(f, cache)
        stage = CountingStage(cache.stage_function)
        @test !Thunderbolt.nlsolve!(u, stage, cache_limited, 1.0)
        @test last(Thunderbolt.contraction_rates(cache_limited)) == Inf
        @test stage.njacobian == stage.nresidual
    end
end

function solve_load_step(jacobian; load)
    newton = NewtonRaphsonSolver(; inner_solver = UMFPACKFactorization(), max_iter = 50, jacobian)
    f, cache = cuboid_cache(newton; load, tol = 1e-10)
    u = prepare_step!(f, cache)
    stage = CountingStage(cache.stage_function)
    converged = Thunderbolt.nlsolve!(u, stage, cache.inner_solver_cache, 1.0)
    return (; converged, u = copy(u), stage, steps = cache.inner_solver_cache.iter)
end

@testset "A recycled Jacobian outlives the solve it was assembled in" begin
    # The load stepping solver solves for the unloaded state at setup, so each load step below
    # starts with the Jacobian of that solve at hand.
    @testset "a mild load step needs fewer assemblies" begin
        fresh = solve_load_step(FreshJacobian(); load = 0.05)
        recycled = solve_load_step(RecycledJacobian(); load = 0.05)
        @test recycled.converged
        @test recycled.u ≈ fresh.u rtol = 1e-6
        @test recycled.stage.njacobian < fresh.stage.njacobian
    end

    @testset "a load step it cannot serve is repeated as an ordinary Newton" begin
        fresh = solve_load_step(FreshJacobian(); load = 1.0)
        recycled = solve_load_step(RecycledJacobian(); load = 1.0)
        @test recycled.converged
        @test recycled.u ≈ fresh.u rtol = 1e-12
        @test recycled.steps == fresh.steps
        # The abandoned attempt shows only in the residual evaluations it cost.
        @test recycled.stage.nresidual > fresh.stage.nresidual
    end

    @testset "and so is one whose step the kept Jacobian does not confirm" begin
        # Natural monotonicity test: from where its step led, the kept Jacobian asks for a longer
        # one. The attempt ends there instead of going on from that iterate, whether the Jacobian
        # was to be replaced next (`Θmax = 1/4`) or kept once more (`Θmax = 0.9`).
        fresh = solve_load_step(FreshJacobian(); load = 0.3)
        for Θmax in (1 / 4, 0.9)
            recycled = solve_load_step(RecycledJacobian(; Θmax); load = 0.3)
            @test recycled.converged
            @test recycled.u ≈ fresh.u rtol = 1e-12
            @test recycled.steps == fresh.steps
            # The abandoned attempt shows only in the residual evaluations of its two iterates.
            @test recycled.stage.nresidual == fresh.stage.nresidual + 2
            @test recycled.stage.njacobian == fresh.stage.njacobian
        end
    end
end

# Hands every step but the first the Jacobian of the initial guess, and records what it was told.
struct RecordingJacobian
    Θs::Vector{Float64}
end
function Thunderbolt.needs_new_jacobian(strategy::RecordingJacobian, sf, iter, Θ)
    iter > 0 && push!(strategy.Θs, Θ)
    return iter == 0
end

# Records the residual norm of each iterate a step is taken from and the tolerance of its linear solve.
struct RecordingMonitor
    residualnorms::Vector{Float64}
    ηs::Vector{Float64}
end
function Thunderbolt.nonlinear_step_monitor(cache, t, f, u, monitor::RecordingMonitor)
    push!(monitor.residualnorms, Thunderbolt.residual_norm(cache, f))
    push!(monitor.ηs, Thunderbolt.linear_tolerance(cache.forcing_cache))
    return nothing
end
Thunderbolt.nonlinear_finalize_monitor(cache, t, f, ::RecordingMonitor) = nothing

@testset "Forcing and Jacobian reuse know of each other" begin
    @testset "contraction with an exact linear solve" begin
        @test Thunderbolt.exact_solve_contraction(0.3, 0.0) == 0.3
        @test Thunderbolt.exact_solve_contraction(0.32, 0.1) ≈ 0.2
        # Nothing is left for the Jacobian to answer for.
        @test Thunderbolt.exact_solve_contraction(0.05, 0.1) == 0.0
    end

    @testset "tolerance of the linear solve" begin
        linear_cache = LinearSolve.init(
            LinearSolve.LinearProblem(SparseArrays.sparse([2.0 0.0; 0.0 2.0]), ones(2)),
            KrylovJL_GMRES(),
        )
        # The tolerance of the step from the second iterate, after a first step with tolerance `η₀`
        # contracted the residual by 0.2.
        function second_tolerance(η₀, reused)
            forcing = Thunderbolt.setup_forcing_cache(
                EisenstatWalkerForcing(; η₀, safeguard = false),
                linear_cache,
                Float64,
            )
            Thunderbolt.update_linear_tolerance!(forcing, linear_cache, 1.0, 0, reused)
            @test Thunderbolt.linear_tolerance(forcing) == η₀
            Thunderbolt.update_linear_tolerance!(forcing, linear_cache, 0.2, 1, reused)
            @test linear_cache.reltol == Thunderbolt.linear_tolerance(forcing)
            return Thunderbolt.linear_tolerance(forcing)
        end
        @test second_tolerance(0.01, false) ≈ 0.9 * 0.2^2
        # A reused Jacobian contracts linearly, so the tolerance follows the contraction itself ...
        @test second_tolerance(0.01, true) ≈ 0.9 * (0.2 - 0.01) / 1.01
        # ... unless the tolerance of the last solve already explains it. Then it is tightened.
        @test second_tolerance(0.5, true) ≈ 0.9 * 0.2^2
        @test second_tolerance(0.15, true) ≈ 0.9 * (0.2 - 0.15) / 1.15
    end

    @testset "the Newton iteration tells each about the other" begin
        strategy = RecordingJacobian(Float64[])
        monitor = RecordingMonitor(Float64[], Float64[])
        forcing = EisenstatWalkerForcing(safeguard = false)
        newton = NewtonRaphsonSolver(;
            inner_solver = KrylovJL_GMRES(),
            # The frozen Jacobian contracts this problem too slowly to wait for convergence.
            max_iter = 8,
            jacobian = strategy,
            forcing,
            monitor,
            enforce_monotonic_convergence = false,
        )
        f, cache = cuboid_cache(newton; load = 0.05, tol = 1e-6)
        u = prepare_step!(f, cache)
        # The setup solved for the unloaded state already.
        foreach(empty!, (strategy.Θs, monitor.residualnorms, monitor.ηs))
        Thunderbolt.nlsolve!(u, cache.stage_function, cache.inner_solver_cache, 1.0)

        (; residualnorms, ηs) = monitor
        @test length(strategy.Θs) == length(residualnorms) - 1 ≥ 2
        for k in eachindex(strategy.Θs)
            Θ = residualnorms[k+1] / residualnorms[k]
            # The strategy is told what the Jacobian contracted, without the linear tolerance,
            @test strategy.Θs[k] ≈ Thunderbolt.exact_solve_contraction(Θ, ηs[k])
            # and the forcing that the step is taken with a reused Jacobian.
            η = forcing.γ * max(strategy.Θs[k], min(Θ, ηs[k])^forcing.α)
            @test ηs[k+1] ≈ min(forcing.ηₘₐₓ, η)
        end
        @test any(
            k -> strategy.Θs[k] < residualnorms[k+1] / residualnorms[k],
            eachindex(strategy.Θs),
        )
    end
end

# Records the residual norm and the iterate each step is taken from.
struct HistoryMonitor
    residualnorms::Vector{Float64}
    iterates::Vector{Vector{Float64}}
end
function Thunderbolt.nonlinear_step_monitor(cache, t, f, u, monitor::HistoryMonitor)
    push!(monitor.residualnorms, Thunderbolt.residual_norm(cache, f))
    push!(monitor.iterates, copy(u))
    return nothing
end
Thunderbolt.nonlinear_finalize_monitor(cache, t, f, ::HistoryMonitor) = nothing

@testset "Newton keeps the residual and the increment contraction apart" begin
    monitor = HistoryMonitor(Float64[], Vector{Float64}[])
    newton = NewtonRaphsonSolver(;
        inner_solver = UMFPACKFactorization(),
        convergence = ResidualTolerance(1e-8),
        max_iter = 20,
        monitor,
    )
    f, cache = cuboid_cache(newton)
    # The increments are measured in the error norm whatever the test is. With the same weight for
    # every unknown its ratios are those of the Euclidean norm.
    Thunderbolt.set_error_norm!(cache, Thunderbolt.WeightedRMSNorm(1.0, 0.0))
    u = prepare_step!(f, cache)
    # The setup solved for the unloaded state already.
    foreach(empty!, (monitor.residualnorms, monitor.iterates))
    @test Thunderbolt.nlsolve!(u, cache.stage_function, cache.inner_solver_cache, 1.0)

    (; residual_ratios, increment_ratios) = cache.inner_solver_cache
    residualnorms = monitor.residualnorms
    incrementnorms = norm.(diff([monitor.iterates; [u]]))
    @test length(residualnorms) ≥ 3
    # One ratio per step after the first, closed by the `0.0` of the converged iterate.
    @test residual_ratios ≈ [residualnorms[2:end] ./ residualnorms[1:(end-1)]; 0.0]
    @test increment_ratios ≈ [incrementnorms[2:end] ./ incrementnorms[1:(end-1)]; 0.0] rtol = 1e-4
    # The step size controllers read the smaller of the two.
    @test Thunderbolt.contraction_rates(cache.inner_solver_cache) ==
          min.(residual_ratios, increment_ratios)
end

@testset "The increment test means the same on a refined mesh" begin
    @test NewtonRaphsonSolver().convergence == ScaledIncrementTolerance()

    abstol = 1e-6
    errornorm = Thunderbolt.WeightedRMSNorm(abstol, 0.0)
    newton = NewtonRaphsonSolver(; inner_solver = UMFPACKFactorization(), max_iter = 20)

    @testset "its norm" begin
        norms = map((2, 4)) do n
            f, cache = cuboid_cache(newton; n)
            # The same field on both meshes: every unconstrained unknown moves by `abstol`.
            Δu = fill(abstol, ndofs(f.dh))
            apply_zero!(Δu, Thunderbolt.getch(f))
            scaled = Thunderbolt.increment_norm(errornorm, Δu, zero(Δu), cache.stage_function)
            (; scaled, euclidean = norm(Δu))
        end
        @test norms[1].scaled ≈ norms[2].scaled ≈ 1.0
        @test norms[2].euclidean > 2 * norms[1].euclidean
    end

    @testset "its estimate of the distance to the solution" begin
        test = ScaledIncrementTolerance(; κ = 0.1)
        # Steps which halve leave as much to go as the last one covered.
        @test !Thunderbolt.has_converged(test, 1.0, 0.2, 0.5)
        @test Thunderbolt.has_converged(test, 1.0, 0.1, 0.5)
        # A tenth of the last step is left if the steps shrink by a factor of eleven.
        @test Thunderbolt.has_converged(test, 1.0, 1.0, 1 / 11)
        # A step which did not contract is judged by its own length,
        @test !Thunderbolt.has_converged(test, 1.0, 0.2, 1.5)
        @test Thunderbolt.has_converged(test, 1.0, 0.05, 1.5)
        # and so is the first step of a solve, which has none to compare with.
        @test !Thunderbolt.has_converged(test, 1.0, 0.2, NaN)
        @test Thunderbolt.has_converged(test, 1.0, 0.05, NaN)
    end

    @testset "its estimate from the simplified Newton correction" begin
        test = ScaledIncrementTolerance(; κ = 0.1)
        @test Thunderbolt.uses_simplified_correction(test)
        # The chord iteration which the correction starts contracts by `2Θ̄`. With `Θ̄ = 1/4` the
        # iterate is twice the correction away from the solution.
        @test Thunderbolt.confirms_convergence(test, 0.05, 0.25)
        @test !Thunderbolt.confirms_convergence(test, 0.06, 0.25)
        # A linear problem leaves nothing to correct.
        @test Thunderbolt.confirms_convergence(test, 0.0, 0.0)
        # There is no estimate without a contraction below one half.
        @test !Thunderbolt.confirms_convergence(test, 1e-12, 0.5)

        off = ScaledIncrementTolerance(; simplified_correction = false)
        @test !Thunderbolt.uses_simplified_correction(off)
        @test !Thunderbolt.uses_simplified_correction(ResidualTolerance(1e-8))
    end

    @testset "a solve which the simplified Newton correction ends" begin
        # A mild load, so that the first Newton steps get close.
        function solve(convergence, tol)
            solver = NewtonRaphsonSolver(;
                inner_solver = UMFPACKFactorization(),
                max_iter = 20,
                convergence,
            )
            f, cache = cuboid_cache(solver; load = 0.05, tol)
            u = prepare_step!(f, cache)
            stage = CountingStage(cache.stage_function)
            @test Thunderbolt.nlsolve!(u, stage, cache.inner_solver_cache, 1.0)
            nfree = length(Ferrite.free_dofs(Thunderbolt.getch(f)))
            return (; u = copy(u), stage.njacobian, stage.nresidual, nfree)
        end
        tol = 1e-4
        ends = solve(ScaledIncrementTolerance(), tol)
        steps = solve(ScaledIncrementTolerance(; simplified_correction = false), tol)
        reference = solve(ScaledIncrementTolerance(), 1e-12)
        # It spares the Jacobian of the last step, and the residual evaluation after it.
        @test ends.njacobian == steps.njacobian - 1
        @test ends.nresidual == steps.nresidual - 1
        weights = tol .* (1 .+ abs.(reference.u))
        distance = norm((ends.u - reference.u) ./ weights) / sqrt(ends.nfree)
        @test distance ≤ newton.convergence.κ
    end

    @testset "a solve ends within its tolerance of the solution" begin
        for n in (2, 4)
            f, cache = cuboid_cache(newton; n)
            Thunderbolt.set_error_norm!(cache, errornorm)
            u = prepare_step!(f, cache)
            @test Thunderbolt.nlsolve!(u, cache.stage_function, cache.inner_solver_cache, 1.0)
            solution = copy(u)

            f, cache = cuboid_cache(newton; n, tol = 1e-12)
            reference = prepare_step!(f, cache)
            @test Thunderbolt.nlsolve!(
                reference,
                cache.stage_function,
                cache.inner_solver_cache,
                1.0,
            )
            distance =
                norm(solution - reference) / sqrt(length(Ferrite.free_dofs(Thunderbolt.getch(f))))
            @test distance ≤ newton.convergence.κ * abstol
        end
    end
end

# A stage whose mass weight can be set, as a change of the time step size would.
mutable struct WeightedStage{S} <: Thunderbolt.AbstractStageFunction
    inner::S
    weight::Float64
end
Thunderbolt.step_size_weight(sf::WeightedStage) = sf.weight

@testset "A recycled Jacobian is given up when the weight of the mass matrix moved" begin
    newton = NewtonRaphsonSolver(; inner_solver = UMFPACKFactorization())
    _, cache = cuboid_cache(newton)
    recycled = Thunderbolt.setup_jacobian_cache(RecycledJacobian(; Δt_tol = 0.3))
    stage = WeightedStage(cache.stage_function, 4.0)
    @test Thunderbolt.needs_new_jacobian(recycled, stage, 0, NaN)
    Thunderbolt.jacobian_assembled!(recycled, stage)
    Thunderbolt.solve_finished!(recycled, true)
    for (weight, renew) in
        ((4.0, false), (4.0 * 1.25, false), (4.0 * 1.35, true), (4.0 * 0.65, true))
        stage.weight = weight
        @test Thunderbolt.needs_new_jacobian(recycled, stage, 0, NaN) == renew
    end
end

@testset "A recycled Jacobian is not given up for the number of solves it has served" begin
    newton = NewtonRaphsonSolver(; inner_solver = UMFPACKFactorization())
    _, cache = cuboid_cache(newton)
    recycled = Thunderbolt.setup_jacobian_cache(RecycledJacobian())
    stage = WeightedStage(cache.stage_function, 4.0)
    Thunderbolt.jacobian_assembled!(recycled, stage)
    for _ = 1:100
        Thunderbolt.solve_finished!(recycled, true)
    end
    @test !Thunderbolt.needs_new_jacobian(recycled, stage, 0, NaN)
    # A solve which failed with it ends its service.
    Thunderbolt.solve_finished!(recycled, false)
    @test Thunderbolt.needs_new_jacobian(recycled, stage, 0, NaN)
end

@testset "Continuation solves for its initial state" begin
    newton = NewtonRaphsonSolver(; inner_solver = UMFPACKFactorization(), max_iter = 20)
    f = cuboid_function()
    # The load is on at the start of the interval, so the unloaded state does not solve it.
    tspan = (1.0, 2.0)
    problem = QuasiStaticProblem(f, tspan)
    newton_steps(integrator) = integrator.cache.inner_solver_cache.iter

    @testset "to the tolerances of `init`" begin
        loose = init(problem, HomotopyPathSolver(newton); dt = 1.0, abstol = 1e-2, reltol = 1e-2)
        tight = init(problem, HomotopyPathSolver(newton); dt = 1.0, abstol = 1e-12, reltol = 1e-12)
        @test newton_steps(tight) > newton_steps(loose) > 0
    end

    @testset "again on `reinit!`" begin
        integrator = init(problem, HomotopyPathSolver(newton); dt = 1.0)
        initial = copy(integrator.u)
        solve!(integrator)
        DiffEqBase.reinit!(integrator)
        @test integrator.u ≈ initial
    end

    @testset "unless the solver is told to skip it" begin
        integrator = init(problem, HomotopyPathSolver(newton; initial_solve = false); dt = 1.0)
        @test iszero(integrator.u)
    end

    # There the state at the start is the parent's, which a solve of the subproblem does not reach.
    @testset "but not as a subproblem of an operator splitting" begin
        solves = SolveLog(Float64[])
        logged = NewtonRaphsonSolver(;
            inner_solver = UMFPACKFactorization(),
            max_iter = 20,
            monitor = solves,
        )
        n = solution_size(f)
        split = GenericSplitFunction((f, Thunderbolt.NullFunction(1)), (1:n, (n+1):(n+1)))
        integrator = init(
            OperatorSplittingProblem(split, zeros(n + 1), tspan),
            LieTrotterGodunov((HomotopyPathSolver(logged), Thunderbolt.PassiveChildSolver()));
            dt = 1.0,
        )
        @test isempty(solves.times)
        solve!(integrator)
        DiffEqBase.reinit!(integrator)
        @test solves.times == [last(tspan)]
    end
end
