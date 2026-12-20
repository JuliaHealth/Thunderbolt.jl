"""
    RecycledLocalJacobian(; Θmax = 1/10, reltol = 1e-8, abstol = 1e-14)

Chord iteration for the local problems: every quadrature point keeps the factorization of one local
Jacobian across its local solves. It is replaced by the Jacobian of

  * the converged state, whenever the sensitivities of the local problem are formed, i.e. with every
    assembly of the global Jacobian, and
  * the current iterate, if the last step contracted the local residual by a factor worse than
    `Θmax`, or if the point has none yet.

The sensitivities are always formed with the Jacobian of the converged state.

The iteration ends at an iterate whose residual norm is at most `reltol` times that of the initial
guess, or at most `abstol`. This replaces the `tol` of the [`GenericLocalNonlinearSolver`](@ref),
which counts on the Newton step taken after it is met to square the residual. A step with a new
Jacobian is such a step, and ends the iteration if it is taken from below `tol`.

A local solve which the chord iteration does not finish within `max_iters` steps, or finishes in an
inadmissible state, is repeated from its initial guess as the ordinary Newton, so recycling can cost
iterations but not a time step.

The store takes `n² + n` numbers per quadrature point for a local problem of `n` unknowns.
"""
Base.@kwdef struct RecycledLocalJacobian
    Θmax::Float64 = 1 / 10
    reltol::Float64 = 1e-8
    abstol::Float64 = 1e-14
end

"""
    GenericLocalNonlinearSolver(; max_iters = 10, tol = 1e-4, jacobian = FreshJacobian())

Newton iteration for the local problem of one quadrature point, see
[`MultiLevelNewtonRaphsonSolver`](@ref). It takes at most `max_iters` steps, the last of them from
the first iterate whose residual norm is below `tol`.

`jacobian` decides which steps are taken with a new local Jacobian: [`FreshJacobian`](@ref) (every
step) or [`RecycledLocalJacobian`](@ref) (one factorization kept per quadrature point).
"""
Base.@kwdef struct GenericLocalNonlinearSolver{JacobianStrategyType} <: AbstractNonlinearSolver
    max_iters::Int = 10
    tol::Float64 = 1e-4
    jacobian::JacobianStrategyType = FreshJacobian()
end

"""
    LocalSolveReport

Outcome of the local Newton at one quadrature point: its return code, its residual norm at exit, the
number of Newton passes it took and the number of local Jacobians it assembled. A point whose local
problem is closed form records nothing and keeps the default, `Default`/`0.0`/`0`/`0` -- not a
failure, and no iterations to report.
"""
struct LocalSolveReport
    retcode::SciMLBase.ReturnCode.T
    residual::Float64
    iterations::Int
    jacobians::Int
end
LocalSolveReport() = LocalSolveReport(SciMLBase.ReturnCode.Default, 0.0, 0, 0)

_local_solve_failed(report::LocalSolveReport) =
    report.retcode ∉ (SciMLBase.ReturnCode.Default, SciMLBase.ReturnCode.Success)

"""
    setup_local_solve_reports(dh, lvh, ndofs_per_quadrature_point, cellset)

One report slot per quadrature point, in a single contiguous vector addressed per cell.

Each local solve writes exactly its own slot, so the store needs no counter and never grows -- which
is what makes it safe under threaded assembly. `duplicate_for_device` shares it rather than copying
it, so failures recorded by a worker remain visible to the global solver.

The flat layout is chosen with a device port in mind, but this is **not** GPU ready: nothing adapts
`DenseDataRange`, and a shared host vector is exactly what an `Adapt.adapt_structure` would have to
replace.

The per-cell quadrature point count is recovered from the [`InternalVariableHandler`](@ref), which
lays out `nqp * ndofs_per_quadrature_point` condensed unknowns per cell. `cellset` restricts the
store to the subdomain this solver serves; cells outside it get an empty range.

Dividing to recover `nqp` presumes one size for every quadrature point of the cell, the same assumption
the element layout and the local solver cache make; see [`internal_variable_size`](@ref) for the case that
breaks it.
"""
function setup_local_solve_reports(dh, lvh, ndofs_per_quadrature_point::Int, cellset)
    ndofs_per_quadrature_point == 0 && return nothing
    ncells     = getncells(get_grid(dh))
    offsets    = Vector{Int}(undef, ncells+1)
    offsets[1] = 1
    for cellid = 1:ncells
        ndofs_cell = length(FerriteOperators.internal_variable_range(lvh, cellid))
        nqp =
            (cellset === nothing || cellid ∈ cellset) ? ndofs_cell ÷ ndofs_per_quadrature_point : 0
        offsets[cellid+1] = offsets[cellid] + nqp
    end
    return DenseDataRange(fill(LocalSolveReport(), offsets[end]-1), offsets)
end

"""
    RecycledLocalJacobianCache

The factorizations [`RecycledLocalJacobian`](@ref) keeps: LU factors and pivots of one local Jacobian
per quadrature point, in the layout of the `reports`. A slot whose first pivot is zero holds none.

Each local solve reads and writes exactly its own slot, so like the `reports` the store is shared
between the workers rather than copied. `initial_guess` is scratch of one local solve and is not.
"""
struct RecycledLocalJacobianCache
    parameters::RecycledLocalJacobian
    factors::Array{Float64, 3}
    ipiv::Matrix{LinearAlgebra.BlasInt}
    offsets::Vector{Int}
    initial_guess::Vector{Float64}
end

"""
    setup_local_jacobian_cache(strategy, reports, n)

State of the local Jacobian `strategy` for local problems of `n` unknowns, with one slot per entry
of `reports`. It is what the local Newton dispatches on, see [`local_newton!`](@ref).
"""
setup_local_jacobian_cache(strategy, reports, n::Int) = throw(
    ArgumentError(
        "$(strategy) is not a Jacobian strategy of the local solver. Those are `FreshJacobian` " *
        "and `RecycledLocalJacobian`.",
    ),
)
setup_local_jacobian_cache(strategy::FreshJacobian, reports, n::Int) = strategy
# Without a report store there is no local problem, hence nothing to recycle.
setup_local_jacobian_cache(::RecycledLocalJacobian, ::Nothing, n::Int) = FreshJacobian()
function setup_local_jacobian_cache(strategy::RecycledLocalJacobian, reports, n::Int)
    nslots = length(reports.data)
    return RecycledLocalJacobianCache(
        strategy,
        zeros(n, n, nslots),
        zeros(LinearAlgebra.BlasInt, n, nslots),
        reports.offsets,
        zeros(n),
    )
end

Base.show(io::IO, cache::RecycledLocalJacobianCache) =
    print(io, cache.parameters, " with ", size(cache.factors, 3), " slots")

duplicate_for_device(device, cache::RecycledLocalJacobianCache) = RecycledLocalJacobianCache(
    cache.parameters,
    cache.factors,
    cache.ipiv,
    cache.offsets,
    copy(cache.initial_guess),
)

@inline _local_jacobian_slot(cache::RecycledLocalJacobianCache, cellid, qpi) =
    cache.offsets[cellid] + qpi - 1

@inline _has_local_jacobian(cache::RecycledLocalJacobianCache, slot) = cache.ipiv[1, slot] != 0

# `x ← J⁻¹x` with the factorization of a slot, in LAPACK's layout of factors and pivots. Written out
# rather than left to LAPACK, whose small solves do not scale over the threads of an assembly.
function _solve_with_local_jacobian!(x, cache::RecycledLocalJacobianCache, slot)
    (; factors, ipiv) = cache
    n = length(x)
    checkbounds(factors, n, n, slot)
    for i = 1:n
        p = ipiv[i, slot]
        x[i], x[p] = x[p], x[i]
    end
    @inbounds for j = 1:n
        xj = x[j]
        @simd for i = (j+1):n
            x[i] -= factors[i, j, slot] * xj
        end
    end
    @inbounds for j = n:-1:1
        xj = x[j] / factors[j, j, slot]
        x[j] = xj
        @simd for i = 1:(j-1)
            x[i] -= factors[i, j, slot] * xj
        end
    end
    return x
end

@inline function _store_local_jacobian!(cache::RecycledLocalJacobianCache, slot, Jfac::LU)
    copyto!(view(cache.factors,:,:,slot), Jfac.factors)
    copyto!(view(cache.ipiv, :, slot), Jfac.ipiv)
    return nothing
end

@inline _drop_local_jacobian!(cache::RecycledLocalJacobianCache, slot) =
    (cache.ipiv[1, slot] = 0; nothing)

"""
Tag for the dual numbers of the local solve -- both the Newton's Jacobian and the corrector's
derivative. It exists so the configs carrying the dual work buffers can be built once at setup
instead of once per quadrature point solve, which is what `ForwardDiff` does when it is not handed
one. The two are never active at the same time: the corrector runs after the Newton has converged.

Naming the tag rather than deriving it from the residual closure is what makes that possible: the
closure is created per quadrature point, so a tag derived from it is not available at setup. It is a
custom tag in ForwardDiff's sense, so `checktag` passes it through.

The safety this gives up -- detection of perturbation confusion under nested differentiation -- the
local solve does not have to begin with: [`GenericLocalNonlinearSolverCache`](@ref) holds `Float64`
buffers, so a dual from an outer differentiation cannot reach this Newton in the first place.
"""
struct LocalSolveADTag end

"""
    GenericLocalNonlinearSolverCache

Immutable: everything that changes during a solve lives in the arrays it holds, the outer solver's
current tolerance in `outer_tol`, the per-quadrature-point outcomes in `reports` and what the local
Jacobian strategy keeps between the solves in `jacobian_cache`.

Immutability is a precondition for a device port, not a sufficient one -- the struct holds `Vector`s
and so is not `isbits`, and no `Adapt.adapt_structure` exists for it. What it buys today is that
`duplicate_for_device` can hand a worker a value rather than aliasing mutable solver state.
"""
Base.@kwdef struct GenericLocalNonlinearSolverCache{
    ParametersType <: GenericLocalNonlinearSolver,
    JacobianType,
    ResidualType,
    CorrectorRhsType,
    ReportsType,
    TolType,
    JacobianConfigType,
    DerivativeConfigType,
    JacobianCacheType,
}
    params::ParametersType
    J::JacobianType
    residual::ResidualType
    rhs_corrector::CorrectorRhsType
    reports::ReportsType = nothing
    outer_tol::TolType = [0.0]
    # Dual work buffers for the local Jacobian and for the corrector, see `LocalSolveADTag`.
    jacobian_config::JacobianConfigType = nothing
    derivative_config::DerivativeConfigType = nothing
    # See `setup_local_jacobian_cache`. A type parameter, because the quadrature point loop
    # dispatches on it.
    jacobian_cache::JacobianCacheType = FreshJacobian()
end

"""
The `ForwardDiff.JacobianConfig` a local problem of `n` unknowns needs, tagged with
[`LocalSolveADTag`](@ref).
"""
setup_local_jacobian_config(residual::AbstractVector) = ForwardDiff.JacobianConfig(
    nothing,
    residual,
    residual,
    ForwardDiff.Chunk(residual),
    LocalSolveADTag(),
)

"""
The `ForwardDiff.DerivativeConfig` the corrector solves need -- they differentiate the same residual
with respect to a single scalar. Tagged with [`LocalSolveADTag`](@ref).
"""
setup_local_derivative_config(residual::AbstractVector{T}) where {T} =
    ForwardDiff.DerivativeConfig(nothing, residual, zero(T), LocalSolveADTag())

function duplicate_for_device(device, cache::GenericLocalNonlinearSolverCache)
    residual = duplicate_for_device(device, cache.residual)
    GenericLocalNonlinearSolverCache(;
        params        = cache.params,
        J             = duplicate_for_device(device, cache.J),
        residual      = residual,
        rhs_corrector = duplicate_for_device(device, cache.rhs_corrector),
        # Both are deliberately shared rather than copied: workers write disjoint report slots and a
        # failure must survive the worker, and the tolerance is written once per outer iteration and
        # has to reach every worker.
        reports   = cache.reports,
        outer_tol = cache.outer_tol,
        # Not shared: the configs *are* the scratch the derivatives are evaluated into, so two
        # workers sharing one would overwrite each other's duals.
        jacobian_config   = setup_local_jacobian_config(residual),
        derivative_config = setup_local_derivative_config(residual),
        jacobian_cache    = duplicate_for_device(device, cache.jacobian_cache),
    )
end

"""
    record_local_solve!(local_solver_cache, cellid, qpi, retcode, residualnorm, iterations, jacobians)

Record the outcome of one local solve in the shared per-quadrature-point store.
"""
@inline function record_local_solve!(
    local_solver_cache::GenericLocalNonlinearSolverCache,
    cellid,
    qpi,
    retcode,
    residualnorm,
    iterations,
    jacobians,
)
    reports = local_solver_cache.reports
    reports === nothing && return nothing
    get_data_for_index(reports, cellid)[qpi] =
        LocalSolveReport(retcode, residualnorm, iterations, jacobians)
    return nothing
end

"""
    local_solve_report(local_solver_cache, cellid, qpi)

The outcome recorded for one quadrature point of the current assembly pass.
"""
@inline function local_solve_report(
    local_solver_cache::GenericLocalNonlinearSolverCache,
    cellid,
    qpi,
)
    reports = local_solver_cache.reports
    reports === nothing && return LocalSolveReport()
    return get_data_for_index(reports, cellid)[qpi]
end

"""
    factorized_local_jacobian!(residual!, Q, local_solver_cache)

Assemble the Jacobian of `residual!(R, Q)` at `Q` and factorize it. The factorization lives in the
scratch of the cache, so the next call overwrites it. `local_solver_cache.residual` holds the
residual at `Q` afterwards.

A singular Jacobian is returned as a failed factorization rather than thrown -- `J \\ R` would throw
-- so that the step is rejected and an adaptive integrator can retry it at a shorter `dt`.
"""
@inline function factorized_local_jacobian!(
    residual!::F,
    Q,
    lcache::GenericLocalNonlinearSolverCache,
) where {F}
    # The dual work buffers come from the cache rather than being rebuilt here: `ForwardDiff.jacobian!`
    # allocates a fresh config per call otherwise, which is the bulk of what a local solve allocates.
    # See `LocalSolveADTag` for why the tag is a named one and what that costs.
    ForwardDiff.jacobian!(lcache.J, residual!, lcache.residual, Q, lcache.jacobian_config)
    return lu!(lcache.J; check = false)
end

# The factorized Jacobian at the state a converged local solve returns, if the caller asked for it.
@inline _exit_jacobian!(::Val{true}, residual!::F, Q, lcache) where {F} =
    factorized_local_jacobian!(residual!, Q, lcache)
@inline _exit_jacobian!(::Val{false}, residual!::F, Q, lcache) where {F} = nothing

"""
    local_newton!(residual!, admissible, Q, local_solver_cache, jacobian_cache, cellid, qpi, linearize) -> (retcode, residualnorm, iterations, jacobians, Jfac)

Iterate `Q` to a root of `residual!(R, Q)`, the local problem of quadrature point `qpi` of cell
`cellid`. The first four returns are what a [`LocalSolveReport`](@ref) holds.

A converged state which `admissible(Q)` rejects is still a failure: the usual cause is a step too
long for the internal variable's own dynamics, so it is reported as one an adaptive integrator could
act on by shortening `dt`.

`linearize = Val(true)` asks for the factorized Jacobian at the converged state as `Jfac`, which is
what the sensitivities of the local problem are formed with. It is always assembled there, whatever
the iteration ran with. `Jfac` is `nothing` for `Val(false)` and for a failed solve.

`jacobian_cache` is the local Jacobian strategy, see [`setup_local_jacobian_cache`](@ref).
"""
function local_newton!(
    residual!::F,
    admissible::A,
    Q,
    lcache::GenericLocalNonlinearSolverCache,
    ::FreshJacobian,
    cid,
    qpi,
    linearize::Val,
) where {F, A}
    R = lcache.residual
    # Inexact Newton: the outer solve writes the square of its own residual norm into `outer_tol`, so
    # the local problems are solved loosely while the global iterate is far from the solution and at
    # full accuracy once it is close. `params.tol` is the floor -- the local residual is an absolute
    # quantity on a scale unrelated to the global one, so demanding more than `params.tol` is neither
    # useful nor reachable within `max_iters`. `outer_tol = 0` means "no relaxation".
    rtol = max(lcache.params.tol, lcache.outer_tol[1])
    # Passes taken, kept outside the loop because the return after it reports on the same solve.
    iters = 0
    for newton_iter = 1:lcache.params.max_iters
        iters = newton_iter
        Jfac = factorized_local_jacobian!(residual!, Q, lcache)
        residual!(R, Q)
        residualnorm = norm(R)
        if !issuccess(Jfac)
            @debug "Local Newton hit a singular Jacobian at cell $cid qp $qpi. ||r|| = $residualnorm" _group =
                :nlsolve
            retcode = SciMLBase.ReturnCode.InternalLinearSolveFailed
            return retcode, residualnorm, iters, iters, nothing
        end
        # `R` holds the increment after this, and is refilled by the next residual evaluation.
        ldiv!(Jfac, R)
        Q .-= R
        if residualnorm < rtol
            break
        elseif newton_iter == lcache.params.max_iters
            @debug "Local Newton hit max iterations at cell $cid qp $qpi. ||r|| = $residualnorm (rtol = $rtol)" _group =
                :nlsolve
            return SciMLBase.ReturnCode.MaxIters, residualnorm, iters, iters, nothing
        elseif isnan(residualnorm)
            @debug "Local Newton diverged at cell $cid qp $qpi. ||r|| = $residualnorm" _group =
                :nlsolve
            return SciMLBase.ReturnCode.ConvergenceFailure, residualnorm, iters, iters, nothing
        end
    end
    # The reported residual is the one of the state returned, which the Jacobian assembly evaluates
    # on the way.
    Jfac = _exit_jacobian!(linearize, residual!, Q, lcache)
    Jfac === nothing && residual!(R, Q)
    residualnorm = norm(R)
    jacobians = iters + (Jfac !== nothing)
    if !admissible(Q)
        @debug "Local Newton converged to an inadmissible state at cell $cid qp $qpi. ||r|| = $residualnorm" _group =
            :nlsolve
        return SciMLBase.ReturnCode.Infeasible, residualnorm, iters, jacobians, nothing
    end
    return SciMLBase.ReturnCode.Success, residualnorm, iters, jacobians, Jfac
end

# The chord iteration. The stored Jacobian may belong to another time step size or another
# activation, so a step is judged by the residual evaluated after it: against the previous one for
# the Jacobian, against the one of the initial guess for convergence. The latter is relative because
# the initial guess is the state of the previous global iterate: the local error then shrinks with
# the global increment, as it does behind a Newton step and as an absolute tolerance would not have
# it.
function local_newton!(
    residual!::F,
    admissible::A,
    Q,
    lcache::GenericLocalNonlinearSolverCache,
    jacobian_cache::RecycledLocalJacobianCache,
    cid,
    qpi,
    linearize::Val,
) where {F, A}
    R = lcache.residual
    (; Θmax, reltol, abstol) = jacobian_cache.parameters
    max_iters = lcache.params.max_iters
    rtol = max(lcache.params.tol, lcache.outer_tol[1])
    slot = _local_jacobian_slot(jacobian_cache, cid, qpi)
    copyto!(jacobian_cache.initial_guess, Q)
    retcode = SciMLBase.ReturnCode.Default
    iters = 0
    jacobians = 0
    residualnorm = residualnormprev = Inf
    target = abstol
    newton_step = false
    while true
        residual!(R, Q)
        residualnorm = norm(R)
        isfinite(residualnorm) || break
        iters == 0 && (target = max(abstol, reltol * residualnorm))
        if newton_step || residualnorm ≤ target
            # An inadmissible state may be the chord iteration's doing, so it is not final yet.
            admissible(Q) && (retcode = SciMLBase.ReturnCode.Success)
            break
        end
        iters == max_iters && break
        if !_has_local_jacobian(jacobian_cache, slot) || residualnorm > Θmax * residualnormprev
            Jnew = factorized_local_jacobian!(residual!, Q, lcache)
            jacobians += 1
            issuccess(Jnew) || break
            _store_local_jacobian!(jacobian_cache, slot, Jnew)
            # A step from below `rtol` with the Jacobian of its own iterate is the last step of the
            # ordinary Newton, and ends the iteration like it. Without this a residual which stalls
            # at its rounding error above `target` would take a new Jacobian in every pass.
            newton_step = residualnorm < rtol
        end
        _solve_with_local_jacobian!(R, jacobian_cache, slot)
        Q .-= R
        residualnormprev = residualnorm
        iters += 1
    end
    if retcode == SciMLBase.ReturnCode.Success
        Jfac = _exit_jacobian!(linearize, residual!, Q, lcache)
        jacobians += Jfac !== nothing
    else
        # Not strict: what the chord iteration did not solve is solved again by the ordinary Newton.
        @debug "Local chord iteration failed at cell $cid qp $qpi. ||r|| = $residualnorm. Repeating the solve with a FreshJacobian." _group =
            :nlsolve
        copyto!(Q, jacobian_cache.initial_guess)
        _drop_local_jacobian!(jacobian_cache, slot)
        retcode, residualnorm, newiters, newjacobians, Jfac =
            local_newton!(residual!, admissible, Q, lcache, FreshJacobian(), cid, qpi, linearize)
        iters += newiters
        jacobians += newjacobians
    end
    if Jfac !== nothing && issuccess(Jfac)
        _store_local_jacobian!(jacobian_cache, slot, Jfac)
    end
    return retcode, residualnorm, iters, jacobians, Jfac
end

"""
    cell_condensation_report(local_solver_cache, cellid, nqp) -> CondensationReport

One cell's `nqp` local outcomes as the [`CondensationReport`](@ref) a condensation sweep folds:
`solves` counts the local problems the cell posed, `converged` is their conjunction, and the cell
names itself as `worst_cell` only where some point actually iterated -- `0` is the convention for
"no iterations anywhere", which is what a closed-form local solve reports.

`dt_factor` stays `1`: no stepper in this package is adaptive, so there is nobody to request a step
reduction from and a fabricated factor would be read as one.

Read after the sweep's own solves have written their slots, so what it folds is this pass.
"""
function cell_condensation_report(local_solver_cache::GenericLocalNonlinearSolverCache, cellid, nqp)
    converged        = true
    iterations       = 0
    worst_iterations = 0
    worst_qp         = 0
    worst_residual   = 0.0
    for qpi = 1:nqp
        report = local_solve_report(local_solver_cache, cellid, qpi)
        converged &= !_local_solve_failed(report)
        iterations += report.iterations
        worst_residual = max(worst_residual, report.residual)
        if report.iterations > worst_iterations
            worst_iterations = report.iterations
            worst_qp = qpi
        end
    end
    return CondensationReport{Float64}(
        converged,
        nqp,
        iterations,
        worst_iterations,
        worst_iterations > 0 ? cellid : 0,
        worst_qp,
        worst_residual,
        1.0,
    )
end

# A closed-form local problem is condensed without a local solver cache, so nothing recorded an
# outcome: `nqp` solves happened, none of them iterated.
cell_condensation_report(::Nothing, cellid, nqp) =
    CondensationReport{Float64}(true, nqp, 0, 0, 0, 0, 0.0, 1.0)

"""
    describe_local_solve_failures(local_solver_cache)

Every failing quadrature point of the last assembly pass, as `cell`/`qp` pairs with their local
residual norm and return code. Empty when nothing failed.

The detail behind [`CondensationReport`](@ref)'s summary: the report is a fold and carries one
argmax, while this walks the store the fold read and so can say how many points failed and where.
Only a solver owning that store — the multilevel Newton — can ask.
"""
function describe_local_solve_failures(local_solver_cache::GenericLocalNonlinearSolverCache)
    reports = local_solver_cache.reports
    reports === nothing && return ""
    io = IOBuffer()
    for cellid = 1:(length(reports.offsets)-1)
        for (qpi, report) in enumerate(get_data_for_index(reports, cellid))
            _local_solve_failed(report) || continue
            println(
                io,
                "  cell $cellid qp $qpi: $(report.retcode), ||r|| = $(report.residual) after $(report.iterations) iterations",
            )
        end
    end
    return String(take!(io))
end
function describe_local_solve_failures(local_solver_cache::Union{Tuple, AbstractVector})
    return join(describe_local_solve_failures.(local_solver_cache))
end

"""
    reset_local_solve_status!(local_solver_cache)

Clear the recorded outcomes before an assembly pass, so [`cell_condensation_report`](@ref) and
[`describe_local_solve_failures`](@ref) report on *that* pass alone.

Without this the failures latch, and the first one would poison every later assembly — including any
retry of the step, which is the only way a local failure can ever be recovered from.

Note that recovering additionally requires the time integrator to actually retry at a shorter `dt`.
`BackwardEulerSolver` does not: it is not adaptive, so a local failure currently ends the solve with
`ConvergenceFailure`.
"""
function reset_local_solve_status!(local_solver_cache::GenericLocalNonlinearSolverCache)
    reports = local_solver_cache.reports
    reports === nothing || fill!(reports.data, LocalSolveReport())
    return nothing
end
function reset_local_solve_status!(local_solver_cache::Tuple)
    foreach(reset_local_solve_status!, local_solver_cache)
end
function reset_local_solve_status!(local_solver_cache::AbstractVector)
    foreach(reset_local_solve_status!, local_solver_cache)
end

function set_local_solver_tol(local_solver_cache::GenericLocalNonlinearSolverCache, tol)
    local_solver_cache.outer_tol[1] = tol
end
function set_local_solver_tol(local_solver_cache::Tuple, tol)
    set_local_solver_tol.(local_solver_cache, tol)
end
function set_local_solver_tol(local_solver_cache::AbstractVector, tol)
    set_local_solver_tol.(local_solver_cache, tol)
end

# A problem without a local level carries no local solver cache, and there is nothing to do for it.
reset_local_solve_status!(::Nothing) = nothing
set_local_solver_tol(::Nothing, tol) = nothing
describe_local_solve_failures(::Nothing) = ""

"""
    MultiLevelNewtonRaphsonSolver(; newton, local_solver)

Multilevel Newton-Raphson solver [RabSanHsu:1979:mna](@ref) for nonlinear problems of the form `F(u,v) = 0; G(u,v) = 0`.

Like [`NewtonRaphsonSolver`](@ref) it solves an [`AbstractStageFunction`](@ref), so what it needs
from a problem is that stage's [`update_stage_linearization!`](@ref) and
[`evaluate_stage_residual!`](@ref).

The local level is closed inside the stage: every evaluation of the global residual first solves
`G(u,v) = 0` for `v` (the condensation phase), so the global level iterates on `F(u,v(u)) = 0`.
`newton` carries the settings of that iteration, among them its `jacobian` strategy and its
`forcing`. Note what a step with a reused Jacobian does *not* skip: the condensation phase, because
the residual is a function of the condensed state. What it skips is the sensitivities of the local
problems and the assembly of the global Jacobian.

With a new Jacobian in every step ([`FreshJacobian`](@ref)) the Jacobian is assembled with the
residual of every iterate, the converged one included: one pass over the local problems per iterate,
and one Jacobian per solve which no step uses.

A problem without a local level is solved by the same iteration, see [`NewtonRaphsonSolver`](@ref).
"""
Base.@kwdef struct MultiLevelNewtonRaphsonSolver <: AbstractNonlinearSolver
    # Both fields are read once, at setup, where they choose which caches to build. Abstractly typed
    # so that this description -- and every time scheme that holds one -- has a single type whatever
    # Newton and local solver settings it carries.
    newton::NewtonRaphsonSolver = NewtonRaphsonSolver()
    local_solver::AbstractNonlinearSolver = GenericLocalNonlinearSolver()
end

"""
    MultiLevelNewtonRaphsonSolverCache

State of the Newton iteration behind [`MultiLevelNewtonRaphsonSolver`](@ref) and
[`NewtonRaphsonSolver`](@ref). The latter is the case `local_solver_cache = nothing`: no local level
has to be told about the progress of the global one.
"""
# The operator is deliberately absent: it belongs to the `AbstractStageFunction` being solved, which
# is what knows which nonlinear problem this is. One owner, so a scheme cannot hand the solver one
# operator and the cache another.
mutable struct MultiLevelNewtonRaphsonSolverCache{ResidualType, T, LocalCacheType} <:
               AbstractNonlinearSolverCache
    # Cache for the right hand side f(u)
    residual::ResidualType
    #
    const parameters::NewtonRaphsonSolver
    # LinearSolve's cache is legitimately specialized on its algorithm; nothing above it is. Held
    # untyped so this cache -- and every stage and scheme cache that holds one -- has the same type
    # for every linear solver. `_newton_increment_step!` is the function barrier that recovers
    # specialization for the vector sized work: one dispatch per Newton iteration.
    linear_solver_cache::Any
    # Untyped for the same reason, and consulted once per Newton iteration.
    forcing_cache::Any
    jacobian_cache::Any
    # What the increments are measured in, see `increment_norm`. A time integration replaces it with
    # its own before every step.
    error_norm::Any
    # Contraction of the steps of the last solve in the two norms the convergence theory knows,
    # ‖rₖ‖/‖rₖ₋₁‖ and ‖Δuₖ‖/‖Δuₖ₋₁‖. Both end with `0.0` for a converged solve and with `Inf` for
    # a failed one. `contraction_rates` is what reads them.
    residual_ratios::Vector{T}
    increment_ratios::Vector{T}
    #
    iter::Int
    # Initial guess of the current solve, kept for a Jacobian strategy which names a fallback
    backup::Vector{T}
    # This parameter stays. The local solver cache is handed down to the element caches and read
    # inside the quadrature point loop, which is the one place in this stack where a dynamic dispatch
    # is not free.
    const local_solver_cache::LocalCacheType
end

set_error_norm!(cache::MultiLevelNewtonRaphsonSolverCache, norm) =
    (cache.error_norm = norm; nothing)

"""
    contraction_rates(cache)

Contraction of the Newton steps of the last solve, as the convergence driven step size controllers
read it: for each step the smaller of the residual ratio `‖rₖ‖/‖rₖ₋₁‖` and the increment ratio
`‖Δuₖ‖/‖Δuₖ₋₁‖`. The cache keeps the two apart, as `residual_ratios` and `increment_ratios`.

The last entry is `0.0` for a converged solve and `Inf` for a failed one.
"""
contraction_rates(cache::MultiLevelNewtonRaphsonSolverCache) =
    min.(cache.residual_ratios, cache.increment_ratios)

function Base.show(io::IO, cache::MultiLevelNewtonRaphsonSolverCache)
    println(io, "MultiLevelNewtonRaphsonSolverCache:")
    Base.show(io, cache.parameters)
    if cache.local_solver_cache isa Union{Tuple, AbstractVector}
        foreach(local_solver_cache -> Base.show(io, local_solver_cache), cache.local_solver_cache)
    elseif cache.local_solver_cache !== nothing
        Base.show(io, cache.local_solver_cache)
    end
end

"""
    setup_solver_cache(sf::AbstractStageFunction, solver::NewtonRaphsonSolver, local_solver_cache = nothing)

Allocate the Newton work buffers for the stage `sf`. `local_solver_cache` is the one the stage's
operator closes its local problems with, and `nothing` for a stage without a local level.

The residual is sized by the *linear system*, i.e. by [`uncondensed_range`](@ref), not by the stage's
unknowns. The two coincide unless the function condenses internal variables at quadrature point
level, in which case the condensed tail lives in the solution vector but has no equation in the
global system -- and `apply_zero!` would refuse a right hand side longer than the matrix.
"""
function setup_solver_cache(
    sf::AbstractStageFunction,
    solver::NewtonRaphsonSolver,
    local_solver_cache = nothing,
)
    @unpack inner_solver = solver
    f = getfunction(sf)
    J = getJ(getoperator(sf))
    T = eltype(J)
    nlinear = length(uncondensed_range(sf))
    residual = Vector{T}(undef, nlinear)
    Δu = Vector{T}(undef, nlinear)

    # Connect both solver caches. `KrylovMGSolver` reaches `init` as a description and has to be built
    # into a LinearSolve algorithm with its `precs` callable first, and it carries its own iteration
    # budget.
    inner_prob = LinearSolve.LinearProblem(J, residual; u0 = Δu)
    maxiters = _linear_maxiters(inner_solver)
    init_kw = maxiters === nothing ? (;) : (; maxiters = maxiters)
    inner_cache = init(
        inner_prob,
        _materialize_inner_solver(f, inner_solver);
        alias = LinearAliasSpecifier(alias_A = true, alias_b = true),
        init_kw...,
    )
    @assert inner_cache.b === residual
    @assert inner_cache.A === J

    return MultiLevelNewtonRaphsonSolverCache(
        residual,
        solver,
        inner_cache,
        setup_forcing_cache(solver.forcing, inner_cache, T),
        setup_jacobian_cache(solver.jacobian),
        # The defaults of `init`, for a solve outside of a time integration.
        WeightedRMSNorm(T(1.0e-6), T(1.0e-3)),
        T[],
        T[],
        0,
        T[],
        local_solver_cache,
    )
end

# Whether the Jacobian is assembled with the residual of every iterate, before it is known whether a
# step follows. That is one pass over the elements per iterate, and a Jacobian at the converged
# iterate which no step uses. It is the order where every step takes a new Jacobian and there are
# local problems, which a residual evaluation of its own would solve a second time.
assembles_with_residual(jacobian_cache, local_solver_cache) = false
assembles_with_residual(::FreshJacobian, local_solver_cache) = local_solver_cache !== nothing

"""
    _evaluate_stage!(cache, sf, u, with_jacobian) -> Bool

Assemble the residual at `u`, solving the local problems on the way, and eliminate the constraints.
`with_jacobian` assembles the Jacobian too and notifies the linear solver that its matrix and its
preconditioner are out of date. `false` if the stage failed.
"""
function _evaluate_stage!(cache::MultiLevelNewtonRaphsonSolverCache, sf, u, with_jacobian::Bool)
    (; residual, linear_solver_cache, local_solver_cache) = cache
    fill!(residual, 0.0)
    reset_local_solve_status!(local_solver_cache)
    stage_ok = if with_jacobian
        @timeit_debug "update operator" update_stage_linearization!(sf, residual, u)
    else
        # The local problems are still solved -- the condensed state is what the residual is a
        # function of -- only their sensitivities are not, since no tangent is requested.
        @timeit_debug "update residual" evaluate_stage_residual!(sf, residual, u)
    end
    if !stage_ok
        # `condense_stage!` has already named the worst offender from the folded report. This solver
        # additionally holds the per-quadrature-point store the fold summarised, so it can list
        # every failing point -- how many and where, which one argmax cannot say.
        @debug "Local solve failures of this pass:\n$(describe_local_solve_failures(local_solver_cache))" _group =
            :nlsolve
        return false
    end
    if with_jacobian
        @timeit_debug "elimination" eliminate_constraints_from_linearization!(cache, sf)
        # Both flags: the matrix changed, and so must anything built from it. Setting only `isfresh`
        # left a `precs` preconditioner built once from the numerically empty Jacobian and never
        # rebuilt, because Thunderbolt mutates `op.J` in place and LinearSolve raises `precsisfresh`
        # only on a `setproperty!` of `A`.
        linear_solver_cache.isfresh = true
        linear_solver_cache.precsisfresh = true
        jacobian_assembled!(cache.jacobian_cache, sf)
    else
        # Both flags stay down, so the linear solver reuses what it built from the Jacobian at hand.
        @timeit_debug "elimination" eliminate_constraints_from_residual!(cache, sf)
    end
    return true
end

"""
    _newton!(u, sf, cache, jacobian_cache, t) -> (converged, reused)

The Newton iteration with the Jacobian strategy `jacobian_cache`. `reused` tells whether any step was
taken with a Jacobian which was not assembled at its own iterate, i.e. whether a failure may be the
strategy's rather than the problem's.
"""
function _newton!(
    u::AbstractVector,
    sf::AbstractStageFunction,
    cache::MultiLevelNewtonRaphsonSolverCache,
    jacobian_cache,
    t,
)
    (; residual, linear_solver_cache, forcing_cache, local_solver_cache) = cache
    (; residual_ratios, increment_ratios) = cache
    (; max_iter, monitor, enforce_monotonic_convergence, convergence) = cache.parameters
    T = eltype(residual)
    f = getfunction(sf)
    resize!(residual_ratios, 0)
    resize!(increment_ratios, 0)
    set_local_solver_tol(local_solver_cache, 0.0)
    residualnormprev = zero(T)
    incrementnormprev = zero(T)
    reused = false
    # Whether the last step was taken with a Jacobian which was not assembled at its own iterate
    kept = false
    cache.iter = -1
    while true
        cache.iter += 1
        iter = cache.iter
        # The initial guess always takes a step, so a Jacobian wanted there is assembled together
        # with the residual. After that the residual decides whether another step follows, and is
        # evaluated alone unless the Jacobian comes with it, see `assembles_with_residual`.
        fresh = if iter == 0
            needs_new_jacobian(jacobian_cache, sf, iter, T(NaN))
        else
            assembles_with_residual(jacobian_cache, local_solver_cache)
        end
        _evaluate_stage!(cache, sf, u, fresh) || return (false, reused)

        residualnorm = residual_norm(cache, sf)
        # Inexact local solves: the local level needs no more accuracy than the global level has.
        set_local_solver_tol(local_solver_cache, residualnorm^2)
        # How the step which led here compares to the one before it, if there was one.
        Θstep = iter ≥ 2 ? last(increment_ratios) : T(NaN)
        if iter > 0 && has_converged(convergence, residualnorm, incrementnormprev, Θstep)::Bool
            push!(residual_ratios, 0.0)
            push!(increment_ratios, 0.0)
            break
        elseif iter > max_iter
            push!(residual_ratios, Inf)
            push!(increment_ratios, Inf)
            @debug "Reached maximum Newton iterations. Aborting. ||r|| = $residualnorm" _group=:nlsolve
            return (false, reused)
        elseif isnan(residualnorm)
            push!(residual_ratios, Inf)
            push!(increment_ratios, Inf)
            @debug "Newton-Raphson diverged. Aborting. ||r|| = $residualnorm" _group=:nlsolve
            return (false, reused)
        end

        if iter > 0
            # The Jacobian is judged by what it contracts, not by how loosely its system was solved.
            Θ = exact_solve_contraction(
                residualnorm / residualnormprev,
                linear_tolerance(forcing_cache),
            )
            if needs_new_jacobian(jacobian_cache, sf, iter, Θ)
                # Before the Jacobian at hand is replaced, its simplified Newton correction of the
                # iterate tells two things: whether a step which was taken with it as a kept
                # Jacobian led closer to the solution, and whether a further step is needed at all.
                tested = enforce_monotonic_convergence && kept
                if (tested || uses_simplified_correction(convergence)) &&
                   has_factorization(linear_solver_cache)
                    correctionnorm =
                        _simplified_correction_norm(u, sf, cache, linear_solver_cache)::T
                    Θ̄ = correctionnorm / incrementnormprev
                    if tested && !(correctionnorm < incrementnormprev)
                        push!(residual_ratios, Inf)
                        push!(increment_ratios, Inf)
                        @debug "Step not confirmed by its kept Jacobian. Aborting. Θ̄ = $Θ̄" _group=:nlsolve
                        return (false, reused)
                    end
                    if uses_simplified_correction(convergence) &&
                       confirms_convergence(convergence, correctionnorm, Θ̄)::Bool
                        push!(residual_ratios, 0.0)
                        push!(increment_ratios, 0.0)
                        break
                    end
                end
                if !fresh
                    _evaluate_stage!(cache, sf, u, true) || return (false, reused)
                    fresh = true
                end
            end
        end
        reused |= !fresh
        kept = !fresh

        update_linear_tolerance!(forcing_cache, linear_solver_cache, residualnorm, iter, !fresh)
        solve_succeeded, incrementnorm = _newton_increment_step!(
            u,
            sf,
            cache,
            linear_solver_cache,
            t,
            f,
            forcing_cache !== nothing,
        )
        solve_succeeded || return (false, reused)

        if iter > 0
            Θr = residualnorm / residualnormprev
            ΘΔ = incrementnorm / incrementnormprev
            # A step from a vanishing residual or increment has no ratio to speak of.
            push!(residual_ratios, residualnormprev ≈ 0.0 ? zero(T) : Θr)
            push!(increment_ratios, incrementnormprev ≈ 0.0 ? zero(T) : ΘΔ)
            # Try to prevent oversolving when we really just wanted to force the solve to happen once.
            if residualnorm < eps(T) || incrementnorm < eps(T)
                break
            end
            if enforce_monotonic_convergence && min(Θr, ΘΔ) ≥ 1.0
                @debug "Newton-Raphson diverged. Aborting. ||r|| = $residualnorm" _group=:nlsolve
                return (false, reused)
            end
            # A step with a kept Jacobian is the simplified Newton correction of the step before
            # it, so the same test as above comes without a further solve.
            if enforce_monotonic_convergence &&
               kept &&
               ΘΔ ≥ 1.0 &&
               has_factorization(linear_solver_cache)
                @debug "Step not confirmed by its kept Jacobian. Aborting. Θ̄ = $ΘΔ" _group=:nlsolve
                return (false, reused)
            end
        end

        residualnormprev  = residualnorm
        incrementnormprev = incrementnorm
    end
    nonlinear_finalize_monitor(cache, t, f, monitor)
    return (true, reused)
end

"""
    nlsolve!(z, sf::AbstractStageFunction, cache, t)

Solve the stage `sf` for its unknowns `z`.

`t` is the time, used for monitoring only. Everything the operator needs travels in
`stage_parameters(sf)`, a [`StageEvaluation`](@ref): the time the step is solved at is its `ctx`,
the previous solution and reconstructed rates are its `slots`, and its `p` is the parameter bag
`FerriteOperators` hands the elements through `query_cell_parameters`.

`p` carries the **parameters being optimized**, so that a solve can be differentiated with respect
to them. Note "being optimized", not "the model's parameters": a material with ten parameters of
which nine are known from experiment contributes exactly one entry to `p`, so calibrating it is a 1D
problem rather than a 10D one. The known nine stay in the model struct. Time and history are `ctx`
and `slots` and never belong here.

A stage with nothing to optimize leaves `p` at `nothing`, which is the common case;
`RSAFDQ20223DFunction` is the exception, passing the solver-supplied chamber reference volumes.

Which steps are taken with a new Jacobian is the decision of the solver's Jacobian strategy, see
[`setup_jacobian_cache`](@ref). The stage does not take part in it: it is asked for a residual, or
for a residual and a Jacobian.
"""
function nlsolve!(
    u::AbstractVector,
    sf::AbstractStageFunction,
    cache::MultiLevelNewtonRaphsonSolverCache,
    t,
)
    jacobian_cache = cache.jacobian_cache
    fallback = fallback_jacobian(jacobian_cache)
    fallback === nothing || copyto!(resize!(cache.backup, length(u)), u)
    converged, reused = _newton!(u, sf, cache, jacobian_cache, t)
    if !converged && reused && fallback !== nothing
        @debug "Newton-Raphson failed with a reused Jacobian. Repeating the solve with $fallback." _group=:nlsolve
        rollback_stage!(u, cache.backup, sf)
        converged, _ = _newton!(u, sf, cache, fallback, t)
    end
    solve_finished!(jacobian_cache, converged)
    return converged
end
