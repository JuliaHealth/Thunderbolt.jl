"""
    EisenstatWalkerForcing

Eisenstat-Walker Algorithm 2 from Eisenstat & Walker (1996) for adaptive inner solver
tolerances in Newton's method. On each Newton step k, the relative tolerance for the
linear solve is set to:

    ηₖ = γ · (‖rₖ‖ / ‖rₖ₋₁‖)^α

with an optional safeguard to prevent ηₖ from dropping too fast:

    ηₖ = max(ηₖ, γ·ηₖ₋₁^α)  if  γ·ηₖ₋₁^α > safeguard_threshold

A step taken with a reused Jacobian ([`FrozenJacobian`](@ref), [`RecycledJacobian`](@ref)) contracts
the residual linearly, at the rate `Θᴶ` that Jacobian allows, and solving the linear system much more
accurately than that is wasted work [BlaKoh:1993:ein](@cite). For such a step

    ηₖ = γ · max(Θᴶₖ₋₁, min(‖rₖ‖ / ‖rₖ₋₁‖, ηₖ₋₁)^α)

with `Θᴶ` estimated by [`exact_solve_contraction`](@ref). The second term takes over where the last
solve was too loose to tell what the Jacobian contracts, and tightens the tolerance until it does.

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
    exact_solve_contraction(Θ, η)

What a Newton step would at least have contracted the residual by with an exact linear solve, if it
contracted it by `Θ` with a linear solve of relative tolerance `η`. This inverts the estimate
`Θ ≤ η + (1 + η) Θᴶ` of [BlaKoh:1993:ein; Eq. 6.4](@cite), and is what separates the quality of a
reused Jacobian from the accuracy its linear system was solved to.
"""
exact_solve_contraction(Θ, η) = max(Θ - η, zero(Θ)) / (1 + η)

"""
    setup_forcing_cache(forcing, linear_solver_cache, T)
    update_linear_tolerance!(forcing_cache, linear_solver_cache, residualnorm, iter, reused)
    linear_tolerance(forcing_cache)

The methods a forcing strategy implements. The first builds its state for a linear solver cache, or
returns `nothing` where there is no tolerance to adapt. The second is called before the linear solve
of Newton iteration `iter` with the norm of the residual which is the right hand side, and `reused`
tells whether the Jacobian of that solve was assembled at an earlier iterate. The third returns the
relative tolerance the last linear solve was given.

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

linear_tolerance(::Nothing) = 0.0
linear_tolerance(fc::EisenstatWalkerForcingCache) = fc.η

update_linear_tolerance!(::Nothing, linear_solver_cache, residualnorm, iter, reused) = nothing
function update_linear_tolerance!(
    fc::EisenstatWalkerForcingCache,
    linear_solver_cache,
    residualnorm,
    iter,
    reused::Bool,
)
    p = fc.p
    if iter == 0
        fc.η = min(p.η₀, p.ηₘₐₓ)
    else
        ηprev = fc.η
        Θ = residualnorm / fc.rnorm
        η = if reused
            p.γ * max(exact_solve_contraction(Θ, ηprev), min(Θ, ηprev)^p.α)
        else
            p.γ * Θ^p.α
        end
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
    RecycledJacobian(; Θmax = 1/4, Δt_tol = 0.3)

Newton-like iteration [Deu:2004:nmn; Sec. 2.1.3](@cite) with a Jacobian which outlives the solve it
was assembled in: a solve starts with the matrix, the factorization and the preconditioner the
previous one ended with. A new Jacobian is assembled at the current iterate if

  * the last step contracted the residual by a factor worse than `Θmax`, not counting what the
    tolerance of the linear solver accounts for ([`exact_solve_contraction`](@ref)), or
  * the weight with which the time step size enters the Jacobian ([`step_size_weight`](@ref))
    differs from the one it was assembled with by more than the fraction `Δt_tol`.

The contraction test is the residual based convergence monitor of the simplified Newton method
[Deu:2004:nmn; Sec. 2.2.2](@cite), whose first contraction factor is at most `1/4` inside its
convergence domain.

A solve which fails with a recycled Jacobian is repeated from its initial guess with a
[`FreshJacobian`](@ref). That includes a solve in which the kept Jacobian does not confirm a step
(`enforce_monotonic_convergence` of the [`NewtonRaphsonSolver`](@ref)), so that the iteration does
not go on from an iterate which such a step has thrown far from the solution. The test needs a
factorization. With a Krylov method the iteration does go on from there, and the convergence test
can accept an iterate on the way back (see [`ScaledIncrementTolerance`](@ref)).

Recycling can cost more than iterations all the same: a step size control which reads the
contractions of a solve ([`HomotopyPathSolver`](@ref)) reads those of the kept Jacobian, and may
reject a converged step or shorten the next one for them.

The topic guide has the background: [Jacobian recycling](@ref theory_jacobian-recycling).
"""
Base.@kwdef struct RecycledJacobian
    Θmax::Float64 = 1 / 4
    Δt_tol::Float64 = 0.3
end

mutable struct RecycledJacobianCache
    const parameters::RecycledJacobian
    # False before the first assembly and after a failed solve: no Jacobian to recycle
    available::Bool
    # `step_size_weight` the Jacobian was assembled with
    weight::Float64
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
iterate as the Jacobian is responsible for it ([`exact_solve_contraction`](@ref)), and `NaN` for the
initial guess.

The cache lives as long as the solver cache, which is what lets a strategy carry a Jacobian from one
solve into the next. The Newton iteration reports each assembly and the outcome of each solve to it,
and repeats a failed solve with the `fallback_jacobian`, if the strategy names one.
"""
setup_jacobian_cache(strategy) = strategy
setup_jacobian_cache(strategy::RecycledJacobian) = RecycledJacobianCache(strategy, false, NaN)

needs_new_jacobian(::FreshJacobian, sf, iter, Θ) = true
needs_new_jacobian(::FrozenJacobian, sf, iter, Θ) = iter == 0
function needs_new_jacobian(cache::RecycledJacobianCache, sf, iter, Θ)
    (; Θmax, Δt_tol) = cache.parameters
    iter > 0 && return Θ > Θmax
    return !cache.available || abs(step_size_weight(sf) / cache.weight - 1) > Δt_tol
end

jacobian_assembled!(jacobian_cache, sf) = nothing
function jacobian_assembled!(cache::RecycledJacobianCache, sf)
    cache.available = true
    cache.weight = step_size_weight(sf)
    return nothing
end

solve_finished!(jacobian_cache, converged::Bool) = nothing
function solve_finished!(cache::RecycledJacobianCache, converged::Bool)
    converged || (cache.available = false)
    return nothing
end

fallback_jacobian(jacobian_cache) = nothing
fallback_jacobian(::RecycledJacobianCache) = FreshJacobian()

"""
    ResidualTolerance(tol)

Convergence test of the Newton iteration: the Euclidean norm of the residual is below `tol`.

The residual is a vector of nodal forces. Its norm changes with the mesh and, through the weights of
the time discretization, with the time step size, so the same `tol` asks for a different accuracy on
another mesh or with another step size. [`ScaledIncrementTolerance`](@ref) does not have this
problem.
"""
struct ResidualTolerance{T}
    tol::T
end

"""
    WeightedRMSNorm(abstol, reltol)

The norm a time integration measures errors in [HaiWan:1996:sod; Sec. IV.8](@cite), i.e. the root
mean square over the `n` unconstrained unknowns, each against its own tolerance:

    ‖Δu‖ = √(1/n ∑ᵢ (Δuᵢ / (abstol + reltol |uᵢ|))²)

A vector of norm one is as large as the error which the tolerances allow. The integrator builds the
norm from the `abstol` and `reltol` given to `init` and hands it to the nonlinear solver of its
scheme before every step ([`set_error_norm!`](@ref)), so the tolerances of a Newton iteration are
those of the time integration, as in OrdinaryDiffEq. A solve outside of a time integration is
measured against the defaults of `init`.

The increment is in the units of the solution whatever the mesh and the time step size are, and its
root mean square does not grow with the number of unknowns, so `abstol` means the same on every
uniform refinement. Two limits: the root mean square weighs all unknowns alike, which on a graded
mesh is not their share of the volume, and a single `abstol` cannot serve fields of different units.

The norm is one on the state which the time integration carries. Where that is more than the
unknown of the stage, the scheme measures the increment of all of it. [`NewmarkSolver`](@ref) solves
for the displacement and reconstructs the velocity from it, `Δv = γ/(β Δt) Δu`, so there the mean
runs over both fields, each against its own `abstol + reltol |·|`. A displacement which is accurate
enough by itself is not accurate enough for the velocity it implies, the less so the smaller the
time step is.
"""
struct WeightedRMSNorm{T}
    abstol::T
    reltol::T
end

"""
    increment_norm(norm, Δu, u, sf)

Norm of the increment `Δu` which led to the iterate `u` of the stage `sf`. The Newton iteration
measures its steps with it, and the ratios of increments which it records are ratios of this norm. A
scheme whose stage reconstructs state from its unknown has a method of its own.
"""
function increment_norm(norm::WeightedRMSNorm, Δu, u, sf)
    (; abstol, reltol) = norm
    free = Ferrite.free_dofs(getch(getfunction(sf)))
    s = zero(eltype(Δu))
    @inbounds for i in free
        s += abs2(Δu[i] / (abstol + reltol * abs(u[i])))
    end
    return sqrt(s / length(free))
end

"""
    set_error_norm!(cache, norm)

Hand the error norm of a time integration to what in `cache` measures with it. The integrator calls
this before every step on the cache of its time stepping scheme, which passes the norm on to its
nonlinear solver. Whatever has no use for it ignores it.
"""
set_error_norm!(cache, norm) = nothing

"""
    ScaledIncrementTolerance(; κ = 0.03, simplified_correction = true)

Convergence test of the Newton iteration on its increments, as in the implicit Runge-Kutta codes of
Hairer and Wanner [HaiWan:1996:sod; Sec. IV.8](@cite). The increments are measured in the error norm
of the time integration ([`WeightedRMSNorm`](@ref)), and the iteration has converged once

    η ‖Δuₖ‖ ≤ κ    with    η = Θₖ / (1 - Θₖ),    Θₖ = ‖Δuₖ‖ / ‖Δuₖ₋₁‖,

i.e. once the estimated distance to the solution is the fraction `κ` of the error which the time
integration tolerates. The tolerance is one on every solve: what the solves of a time integration
leave behind adds up over its steps.

The estimate presumes an iteration which keeps contracting at the rate of its last step. The test
reads the increments and not the residual, so an iterate far from the solution can pass it if the
steps there are short, as they are while an iteration recovers slowly from a step which overshot.

A step without a contraction to go by is judged by its own length, `η = 1`. That is the first step
of a solve, and a step which did not contract, so that an iteration which has reached the accuracy
of its residual evaluation ends instead of failing. Hairer and Wanner take `η^0.8` of the previous
solve for the first step, which fits their iteration with a fixed matrix. With a new Jacobian in
every step the last contraction of a solve is far smaller than the first one of the next, and the
rule ends solves after one step.

For a linear problem, or for a small time step from a good start value, the first step of a solve
is all it takes, and a second one with a new Jacobian only finds that out. With
`simplified_correction` the iterate is judged before that step, by its simplified Newton correction
`Δū = J⁻¹ r`, the step which the Jacobian of the step before would take from it
[Deu:2004:nmn; Sec. 3.3.3](@cite). After a Newton step that correction is `Θ̄ = ‖Δū‖ / ‖Δuₖ‖` times
as long as the step, and the chord iteration which it starts contracts by about `2Θ̄`, so the solve
ends at the iterate if

    ‖Δū‖ / (1 - 2Θ̄) ≤ κ    and    Θ̄ < 1/2.

Both are estimates and no bounds. After a step with an older Jacobian `Θ̄` is the last contraction of
a chord iteration, whose contractions rise from step to step, so there the factor two covers a rise
to twice the last one and no more. The correction only measures: it is not added
to the iterate, which keeps the residual and the local problems those of the solution that is
returned. It is computed where the linear solver holds a factorization, also inside a
[`SchurComplementLinearSolver`](@ref), so that it costs substitutions and no factorization. For a
Krylov method it would cost as much as the step it is to spare. What it spares
is the factorization and, unless the Jacobian was assembled with the residual (see
[`NewtonRaphsonSolver`](@ref)), the assembly.

!!! note "Solves which one step would do, with a Krylov method"
    Without the correction a solve takes a second step unless its first one was shorter than the
    tolerance. [`ResidualTolerance`](@ref) spares that step, and a Jacobian which is reused
    ([`RecycledJacobian`](@ref)) spares its assembly.
"""
struct ScaledIncrementTolerance{T}
    κ::T
    simplified_correction::Bool
end
ScaledIncrementTolerance(; κ = 0.03, simplified_correction = true) =
    ScaledIncrementTolerance(float(κ), simplified_correction)

"""
    has_converged(test, residualnorm, incrementnorm, Θ) -> Bool

Whether the convergence `test` ends the Newton iteration at an iterate of residual norm
`residualnorm`. The step which led there had the norm `incrementnorm` ([`increment_norm`](@ref)) and
was `Θ` times as long as the one before it, `NaN` for the first step of a solve. A test is any type
with a method of this.
"""
has_converged(test::ResidualTolerance, residualnorm, incrementnorm, Θ) = residualnorm < test.tol
function has_converged(test::ScaledIncrementTolerance, residualnorm, incrementnorm, Θ)
    η = Θ < 1 ? Θ / (1 - Θ) : one(Θ)
    return η * incrementnorm ≤ test.κ
end

"""
    uses_simplified_correction(test) -> Bool
    confirms_convergence(test, correctionnorm, Θ̄) -> Bool

The optional second half of a convergence test, see [`has_converged`](@ref). Where an iterate has
not ended the solve and the next step asks for a new Jacobian, a test which uses the simplified
Newton correction is handed its norm `correctionnorm`, and what that is of the norm of the step
which led to the iterate, `Θ̄`. If it confirms convergence the solve ends at the iterate, and the
correction is not added.
"""
uses_simplified_correction(test) = false
uses_simplified_correction(test::ScaledIncrementTolerance) = test.simplified_correction
confirms_convergence(test::ScaledIncrementTolerance, correctionnorm, Θ̄) =
    Θ̄ < 1 / 2 && correctionnorm ≤ test.κ * (1 - 2Θ̄)

"""
    NewtonRaphsonSolver(; inner_solver, max_iter, jacobian, forcing, convergence,
        enforce_monotonic_convergence, monitor)

Newton-Raphson solver to solve nonlinear problems of the form `F(u) = 0`.

It solves an [`AbstractStageFunction`](@ref), so what it needs from a problem is that stage's
[`update_stage_linearization!`](@ref) and [`evaluate_stage_residual!`](@ref), not a method on the
semidiscrete function itself.

It is the [`MultiLevelNewtonRaphsonSolver`](@ref) of a problem without a local level, and shares its
iteration.

`jacobian` decides which steps are taken with a new Jacobian: [`FreshJacobian`](@ref) (ordinary
Newton), [`FrozenJacobian`](@ref) (simplified Newton) or [`RecycledJacobian`](@ref) (Jacobian kept
across solves). The Jacobian is assembled only for a step that is taken, so after a solve it belongs
to an iterate before the converged one. The exception is `FreshJacobian` on a problem with a local
level ([`MultiLevelNewtonRaphsonSolver`](@ref)): there the Jacobian is assembled with the residual
of every iterate, the converged one included, so that each iterate passes over the local problems
once.

`forcing` adapts the tolerance of an iterative linear solver to the progress of the Newton iteration,
see [`EisenstatWalkerForcing`](@ref).

`convergence` decides when the iteration ends: [`ScaledIncrementTolerance`](@ref) or
[`ResidualTolerance`](@ref). The solver has no tolerance of its own. The default test measures the
increments against the error tolerances of the time integration, the `abstol` and `reltol` of
`init`, and `convergence = ScaledIncrementTolerance(; κ)` sets the fraction of them which a solve
may leave.

`enforce_monotonic_convergence` ends a solve as failed at a step which contracted neither the
residual nor the increment. Of a kept Jacobian it asks more, where the linear solver holds a
factorization: steps with the same Jacobian have to get shorter, and before the Jacobian is
replaced, the step which it would take from the current iterate (the simplified Newton correction)
has to be shorter than the last one it took. This is the natural monotonicity test
[Deu:2004:nmn; Sec. 3.3.2](@cite), applied to the steps of a kept Jacobian. A step with a new
Jacobian which is followed by one with another new Jacobian is not held to it: the first step of an
ordinary Newton iteration often fails the test, and the iteration converges all the same. With the
option the step size controls of the load stepping ([`HomotopyPathSolver`](@ref)) also reject a
step whose solve converged, if one of its contractions was above their limit.
"""
Base.@kwdef struct NewtonRaphsonSolver <: AbstractNonlinearSolver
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
    # A protocol as well, see `has_converged`.
    convergence::Any = ScaledIncrementTolerance()
end

_linear_solve_succeeded(sol) =
    LinearSolve.SciMLBase.successful_retcode(sol) || sol.retcode == LinearSolve.ReturnCode.Default # The latter seems off...

"""
    _newton_increment_step!(u, sf, cache, linear_solver_cache, t, f, reset_increment) -> (ok, ‖Δu‖)

Solve `J Δu = r` for the current Newton increment and subtract it from `u`.

The linear cache is an argument rather than a field read of `cache`.
[`MultiLevelNewtonRaphsonSolverCache`](@ref) holds it untyped so that the Newton stack is not
specialized on the linear algorithm; this call is the one place per Newton iteration where that costs
a dispatch, and every vector sized operation happens on the specialized side of it.

`reset_increment` zeroes `Δu` before the solve. The Eisenstat-Walker criterion is relative to ‖r₀‖,
which a warm started increment satisfies trivially — Krylov.jl would then return after 0–1 steps.

‖Δu‖ is returned in the residual's precision, which is the one the convergence history is kept in.
That also keeps the return type inferable at the call sites, where only `linear_solver_cache` is of
unknown type.
"""
function _newton_increment_step!(u, sf, cache, linear_solver_cache, t, f, reset_increment::Bool)
    T = eltype(cache.residual)
    Δu = linear_solver_cache.u
    reset_increment && fill!(Δu, zero(eltype(Δu)))
    @timeit_debug "solve" sol = LinearSolve.solve!(linear_solver_cache)
    nonlinear_step_monitor(cache, t, f, u, cache.parameters.monitor)
    _linear_solve_succeeded(sol) || return (false, zero(T))

    eliminate_constraints_from_increment!(Δu, sf, cache)
    # Only the entries the linear system solves for; the condensed tail is written by the assembly,
    # not by the increment.
    @inbounds @views u[uncondensed_range(sf)] .-= Δu
    return (true, convert(T, increment_norm(cache.error_norm, Δu, u, sf)))
end

# A further solve with the Jacobian at hand is a substitution here, and an iteration of its own for a
# Krylov method. The Schur complement solver hands every solve with the large block to its inner
# solver.
has_factorization(linear_solver_cache) = is_factorization(linear_solver_cache.alg)
is_factorization(alg) = alg isa LinearSolve.AbstractFactorization
is_factorization(alg::SchurComplementLinearSolver) = is_factorization(alg.inner_alg)

"""
    _simplified_correction_norm(u, sf, cache, linear_solver_cache) -> ‖Δū‖

Norm of the simplified Newton correction `Δū = J⁻¹ r` of the iterate `u`: the step from there with
the Jacobian which the linear solver has factorized, one of an earlier iterate. `u` stays as it is.
`Inf` if the linear solve failed.

The Jacobian of `u` may have been assembled with its residual already. The linear solver is kept
from factorizing it for this solve, which takes a factorization that does not live in the matrix.
[`SchurComplementLinearSolver`](@ref) reads its coupling blocks from the matrix, so in that case
only the large block is the earlier one.
"""
function _simplified_correction_norm(u, sf, cache, linear_solver_cache)
    T = eltype(cache.residual)
    Δū = linear_solver_cache.u
    isfresh = linear_solver_cache.isfresh
    linear_solver_cache.isfresh = false
    sol = LinearSolve.solve!(linear_solver_cache)
    linear_solver_cache.isfresh = isfresh
    _linear_solve_succeeded(sol) || return T(Inf)
    eliminate_constraints_from_increment!(Δū, sf, cache)
    return convert(T, increment_norm(cache.error_norm, Δū, u, sf))
end
