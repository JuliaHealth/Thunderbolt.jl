"""
    EisenstatWalkerForcing

Eisenstat-Walker Algorithm 2 from Eisenstat & Walker (1996) for adaptive inner solver
tolerances in Newton's method. On each Newton step k, the relative tolerance for the
linear solve is set to:

    ηₖ = γ · (‖rₖ‖ / ‖rₖ₋₁‖)^α

with an optional safeguard to prevent ηₖ from dropping too fast:

    ηₖ = max(ηₖ, γ·ηₖ₋₁^α)  if  γ·ηₖ₋₁^α > safeguard_threshold

Only active when the linear solver is iterative (a Krylov subspace method).
"""
struct EisenstatWalkerForcing{T <: AbstractFloat}
    η₀::T
    ηₘₐₓ::T
    γ::T
    α::T
    safeguard::Bool
    safeguard_threshold::T
end

function EisenstatWalkerForcing(;
    η₀                  = 0.5,
    ηₘₐₓ                = 0.9,
    γ                   = 0.9,
    α                   = 2.0,
    safeguard           = true,
    safeguard_threshold = 0.1,
)
    T = promote_type(typeof(η₀), typeof(ηₘₐₓ), typeof(γ), typeof(α), typeof(safeguard_threshold))
    return EisenstatWalkerForcing{T}(η₀, ηₘₐₓ, γ, α, safeguard, safeguard_threshold)
end

mutable struct EisenstatWalkerForcingCache{T}
    η::T
    rnorm::T            # residual norm of the previous Newton step
    const p::EisenstatWalkerForcing{T}
end

"""
    setup_forcing_cache(forcing, linear_solver_cache, T)
    update_linear_tolerance!(forcing_cache, linear_solver_cache, residualnorm, iter)

The two methods a forcing strategy implements. The first builds its state for a linear solver cache,
or returns `nothing` where there is no tolerance to adapt. The second is called before the linear
solve of Newton iteration `iter` with the norm of the residual which is the right hand side.

`forcing = nothing` solves every linear system to the tolerance of the linear solver.
"""
setup_forcing_cache(::Nothing, linear_solver_cache, ::Type) = nothing
# Direct factorizations have no tolerance to adapt.
function setup_forcing_cache(f::EisenstatWalkerForcing, linear_solver_cache, ::Type{T}) where {T}
    if !(linear_solver_cache.alg isa LinearSolve.AbstractKrylovSubspaceMethod)
        @warn "EisenstatWalkerForcing requires a Krylov linear solver; adaptive tolerance disabled." maxlog=1
        return nothing
    end
    return EisenstatWalkerForcingCache(
        T(f.η₀),
        typemax(T),
        EisenstatWalkerForcing{T}(f.η₀, f.ηₘₐₓ, f.γ, f.α, f.safeguard, f.safeguard_threshold),
    )
end

update_linear_tolerance!(::Nothing, linear_solver_cache, residualnorm, iter) = nothing
function update_linear_tolerance!(
    fc::EisenstatWalkerForcingCache,
    linear_solver_cache,
    residualnorm,
    iter,
)
    p = fc.p
    if iter == 0
        fc.η = min(p.η₀, p.ηₘₐₓ)
    else
        ηprev = fc.η
        η = p.γ * (residualnorm / fc.rnorm)^p.α
        if p.safeguard
            ηsg = p.γ * ηprev^p.α
            if ηsg > p.safeguard_threshold && ηsg > η
                η = ηsg
            end
        end
        fc.η = clamp(η, zero(η), p.ηₘₐₓ)
    end
    fc.rnorm = residualnorm
    LinearSolve.update_tolerances!(linear_solver_cache; reltol = fc.η)
    @debug "Eisenstat-Walker η=$(fc.η) at iter=$iter" _group=:nlsolve
    return nothing
end

"""
    FreshJacobian()

Ordinary Newton [Deu:2004:nmn; Sec. 2.2.1](@cite): every step is taken with the Jacobian of its own
iterate.
"""
struct FreshJacobian end

"""
    FrozenJacobian()

Simplified Newton [Deu:2004:nmn; Sec. 2.2.2](@cite): the Jacobian of the initial guess, and whatever
the linear solver built from it, serves every step of the solve. This saves the assembly and the
factorization of the later steps at the expense of linear convergence.
"""
struct FrozenJacobian end

"""
    RecycledJacobian(; Θmax = 1/4, max_age = 20, Δt_tol = 0.3)

Newton-like iteration [Deu:2004:nmn; Sec. 2.1.3](@cite) with a Jacobian which outlives the solve it
was assembled in: a solve starts with the matrix, the factorization and the preconditioner the
previous one ended with. A new Jacobian is assembled at the current iterate if

  * the last step contracted the residual by a factor worse than `Θmax`,
  * the Jacobian has served `max_age` solves, or
  * the time step size differs from the one it was assembled for by more than the fraction `Δt_tol`.

A solve which fails with a recycled Jacobian is repeated from its initial guess with a
[`FreshJacobian`](@ref), so recycling can cost iterations but not a time step.
"""
Base.@kwdef struct RecycledJacobian
    Θmax::Float64 = 1 / 4
    max_age::Int = 20
    Δt_tol::Float64 = 0.3
end

mutable struct RecycledJacobianCache
    const parameters::RecycledJacobian
    # Solves the Jacobian has served. Negative if there is none to recycle.
    age::Int
    # Time step size the Jacobian was assembled for
    Δt::Float64
end

"""
    setup_jacobian_cache(strategy)
    needs_new_jacobian(jacobian_cache, sf, iter, Θ) -> Bool
    jacobian_assembled!(jacobian_cache, sf)
    solve_finished!(jacobian_cache, converged)
    fallback_jacobian(jacobian_cache)

The methods a Jacobian strategy implements, of which only `needs_new_jacobian` is mandatory. It
decides whether the step from iterate `iter` of the stage `sf` is taken with a Jacobian assembled
there, or with the one at hand. `Θ` is the residual contraction of the step which led to this
iterate, and `NaN` for the initial guess.

The cache lives as long as the solver cache, which is what lets a strategy carry a Jacobian from one
solve into the next. The Newton iteration reports each assembly and the outcome of each solve to it,
and repeats a failed solve with the `fallback_jacobian`, if the strategy names one.
"""
setup_jacobian_cache(strategy) = strategy
setup_jacobian_cache(strategy::RecycledJacobian) = RecycledJacobianCache(strategy, -1, NaN)

needs_new_jacobian(::FreshJacobian, sf, iter, Θ) = true
needs_new_jacobian(::FrozenJacobian, sf, iter, Θ) = iter == 0
function needs_new_jacobian(cache::RecycledJacobianCache, sf, iter, Θ)
    (; Θmax, max_age, Δt_tol) = cache.parameters
    iter > 0 && return Θ > Θmax
    cache.age < 0 && return true
    Δt = stage_context(sf).Δt
    return cache.age ≥ max_age || abs(Δt - cache.Δt) > Δt_tol * abs(cache.Δt)
end

jacobian_assembled!(jacobian_cache, sf) = nothing
function jacobian_assembled!(cache::RecycledJacobianCache, sf)
    cache.age = 0
    cache.Δt = stage_context(sf).Δt
    return nothing
end

solve_finished!(jacobian_cache, converged::Bool) = nothing
function solve_finished!(cache::RecycledJacobianCache, converged::Bool)
    cache.age = converged ? cache.age + 1 : -1
    return nothing
end

fallback_jacobian(jacobian_cache) = nothing
fallback_jacobian(::RecycledJacobianCache) = FreshJacobian()

"""
    NewtonRaphsonSolver{T}

Newton-Raphson solver to solve nonlinear problems of the form `F(u) = 0`.

It solves an [`AbstractStageFunction`](@ref), so what it needs from a problem is that stage's
[`update_stage_linearization!`](@ref) and [`evaluate_stage_residual!`](@ref), not a method on the
semidiscrete function itself.

It is the [`MultiLevelNewtonRaphsonSolver`](@ref) of a problem without a local level, and shares its
iteration.

`jacobian` decides which steps are taken with a new Jacobian: [`FreshJacobian`](@ref) (ordinary
Newton), [`FrozenJacobian`](@ref) (simplified Newton) or [`RecycledJacobian`](@ref) (Jacobian kept
across solves). Whichever it is, the Jacobian is assembled only for a step that is taken, so after a
solve it belongs to an iterate before the converged one.

`forcing` adapts the tolerance of an iterative linear solver to the progress of the Newton iteration,
see [`EisenstatWalkerForcing`](@ref).
"""
Base.@kwdef struct NewtonRaphsonSolver{T} <: AbstractNonlinearSolver
    # Convergence tolerance
    tol::T = 1e-4
    # Maximum number of iterations
    max_iter::Int = 100
    # Read once, by `setup_solver_cache`. Untyped because the field takes both a `LinearSolve`
    # algorithm and a `KrylovMGSolver` description, which share no supertype -- and because the whole
    # solver stack above it (this solver, its cache, the stage, the time scheme, the integrator)
    # would otherwise be respecialized per linear solver choice for a value read at setup.
    inner_solver::Any = LinearSolve.KrylovJL_GMRES()
    # Called once per Newton iteration, so dynamic dispatch here costs nothing measurable. Untyped
    # because the monitor protocol is a pair of methods (`nonlinear_step_monitor`,
    # `nonlinear_finalize_monitor`), not a subtype relation, so a user monitor is any type at all.
    monitor::Any = DefaultProgressMonitor()
    enforce_monotonic_convergence::Bool = true
    # Both are protocols of a few methods called once per Newton iteration, like the monitor. See
    # `setup_forcing_cache` and `setup_jacobian_cache`.
    forcing::Any = nothing
    jacobian::Any = FreshJacobian()
end

"""
    _newton_increment_step!(u, sf, cache, linear_solver_cache, t, f, reset_increment) -> (ok, ‖Δu‖)

Solve `J Δu = r` for the current Newton increment and subtract it from `u`.

The linear cache is an argument rather than a field read of `cache`.
[`MultiLevelNewtonRaphsonSolverCache`](@ref) holds it untyped so that the Newton stack is not
specialized on the linear algorithm; this call is the one place per Newton iteration where that costs
a dispatch, and every vector sized operation happens on the specialized side of it.

`reset_increment` zeroes `Δu` before the solve. The Eisenstat-Walker criterion is relative to ‖r₀‖,
which a warm started increment satisfies trivially — Krylov.jl would then return after 0–1 steps.

‖Δu‖ is returned in the residual's precision, which is the one the convergence history `Θks` is kept
in. That also keeps the return type inferable at the call sites, where only `linear_solver_cache` is
of unknown type.
"""
function _newton_increment_step!(u, sf, cache, linear_solver_cache, t, f, reset_increment::Bool)
    T = eltype(cache.residual)
    Δu = linear_solver_cache.u
    reset_increment && fill!(Δu, zero(eltype(Δu)))
    @timeit_debug "solve" sol = LinearSolve.solve!(linear_solver_cache)
    nonlinear_step_monitor(cache, t, f, u, cache.parameters.monitor)
    solve_succeeded =
        LinearSolve.SciMLBase.successful_retcode(sol) ||
        sol.retcode == LinearSolve.ReturnCode.Default # The latter seems off...
    solve_succeeded || return (false, zero(T))

    eliminate_constraints_from_increment!(Δu, sf, cache)
    # Only the entries the linear system solves for; the condensed tail is written by the assembly,
    # not by the increment.
    @inbounds @views u[uncondensed_range(sf)] .-= Δu
    return (true, convert(T, norm(Δu)))
end
