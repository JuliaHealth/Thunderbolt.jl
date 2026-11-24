Base.@kwdef struct GenericLocalNonlinearSolver <: AbstractNonlinearSolver
    max_iters::Int = 10
    tol::Float64 = 1e-4
end

"""
    LocalSolveReport

Outcome of the local Newton at one quadrature point: its return code, its residual norm at exit and
the number of Newton passes it took. A point whose local problem is closed form records nothing and
keeps the default, `Default`/`0.0`/`0` -- not a failure, and no iterations to report.
"""
struct LocalSolveReport
    retcode::SciMLBase.ReturnCode.T
    residual::Float64
    iterations::Int
end
LocalSolveReport() = LocalSolveReport(SciMLBase.ReturnCode.Default, 0.0, 0)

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
current tolerance in `outer_tol` and the per-quadrature-point outcomes in `reports`.

Immutability is a precondition for a device port, not a sufficient one -- the struct holds `Vector`s
and so is not `isbits`, and no `Adapt.adapt_structure` exists for it. What it buys today is that
`duplicate_for_device` can hand a worker a value rather than aliasing mutable solver state.
"""
Base.@kwdef struct GenericLocalNonlinearSolverCache{
    JacobianType,
    ResidualType,
    CorrectorRhsType,
    ReportsType,
    TolType,
    JacobianConfigType,
    DerivativeConfigType,
}
    params::GenericLocalNonlinearSolver
    J::JacobianType
    residual::ResidualType
    rhs_corrector::CorrectorRhsType
    reports::ReportsType = nothing
    outer_tol::TolType = [0.0]
    # Dual work buffers for the local Jacobian and for the corrector, see `LocalSolveADTag`.
    jacobian_config::JacobianConfigType = nothing
    derivative_config::DerivativeConfigType = nothing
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
    )
end

"""
    record_local_solve!(local_solver_cache, cellid, qpi, retcode, residualnorm, iterations)

Record the outcome of one local solve in the shared per-quadrature-point store.
"""
@inline function record_local_solve!(
    local_solver_cache::GenericLocalNonlinearSolverCache,
    cellid,
    qpi,
    retcode,
    residualnorm,
    iterations,
)
    reports = local_solver_cache.reports
    reports === nothing && return nothing
    get_data_for_index(reports, cellid)[qpi] = LocalSolveReport(retcode, residualnorm, iterations)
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
    const parameters::NewtonRaphsonSolver{T}
    # LinearSolve's cache is legitimately specialized on its algorithm; nothing above it is. Held
    # untyped so this cache -- and every stage and scheme cache that holds one -- has the same type
    # for every linear solver. `_newton_increment_step!` is the function barrier that recovers
    # specialization for the vector sized work: one dispatch per Newton iteration.
    linear_solver_cache::Any
    # Untyped for the same reason, and consulted once per Newton iteration.
    forcing_cache::Any
    jacobian_cache::Any
    # Contraction of the steps of the last solve, each the smaller of the residual ratio
    # ‖rₖ‖/‖rₖ₋₁‖ and the increment ratio ‖Δuₖ‖/‖Δuₖ₋₁‖
    Θks::Vector{T} # TODO modularize this
    #
    iter::Int
    # Initial guess of the current solve, kept for a Jacobian strategy which names a fallback
    backup::Vector{T}
    # This parameter stays. The local solver cache is handed down to the element caches and read
    # inside the quadrature point loop, which is the one place in this stack where a dynamic dispatch
    # is not free.
    const local_solver_cache::LocalCacheType
end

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
    solver::NewtonRaphsonSolver{T},
    local_solver_cache = nothing,
) where {T}
    @unpack inner_solver = solver
    f = getfunction(sf)
    J = getJ(getoperator(sf))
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
        T[],
        0,
        T[],
        local_solver_cache,
    )
end

# A Jacobian assembled together with the residual is assembled before it is known whether a step
# follows, which wastes the one of the converged iterate. That is the cheaper side of the trade only
# where every step takes a new Jacobian *and* a separate residual evaluation would have to solve the
# local problems a second time.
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
    (; residual, linear_solver_cache, forcing_cache, local_solver_cache, Θks) = cache
    (; tol, max_iter, monitor, enforce_monotonic_convergence) = cache.parameters
    T = eltype(residual)
    f = getfunction(sf)
    resize!(Θks, 0)
    set_local_solver_tol(local_solver_cache, 0.0)
    residualnormprev = zero(T)
    incrementnormprev = zero(T)
    reused = false
    cache.iter = -1
    while true
        cache.iter += 1
        iter = cache.iter
        # The initial guess always takes a step, so a Jacobian wanted there is assembled together
        # with the residual. After that the residual alone decides whether another step follows, so
        # the converged iterate costs no Jacobian assembly and factorization.
        fresh = if iter == 0
            needs_new_jacobian(jacobian_cache, sf, iter, T(NaN))
        else
            assembles_with_residual(jacobian_cache, local_solver_cache)
        end
        _evaluate_stage!(cache, sf, u, fresh) || return (false, reused)

        residualnorm = residual_norm(cache, sf)
        # Inexact local solves: the local level needs no more accuracy than the global level has.
        set_local_solver_tol(local_solver_cache, residualnorm^2)
        if residualnorm < tol && iter > 0
            push!(Θks, 0.0)
            break
        elseif iter > max_iter
            push!(Θks, Inf)
            @debug "Reached maximum Newton iterations. Aborting. ||r|| = $residualnorm" _group=:nlsolve
            return (false, reused)
        elseif isnan(residualnorm)
            push!(Θks, Inf)
            @debug "Newton-Raphson diverged. Aborting. ||r|| = $residualnorm" _group=:nlsolve
            return (false, reused)
        end

        if !fresh && iter > 0
            Θ = residualnorm / residualnormprev
            if needs_new_jacobian(jacobian_cache, sf, iter, Θ)
                _evaluate_stage!(cache, sf, u, true) || return (false, reused)
                fresh = true
            end
        end
        reused |= !fresh

        update_linear_tolerance!(forcing_cache, linear_solver_cache, residualnorm, iter)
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
            Θk = min(residualnorm / residualnormprev, incrementnorm / incrementnormprev)
            if residualnormprev ≈ 0.0 || incrementnormprev ≈ 0.0
                push!(Θks, 0.0)
            else
                push!(Θks, Θk)
            end
            # Try to prevent oversolving when we really just wanted to force the solve to happen once.
            if residualnorm < eps(T) || incrementnorm < eps(T)
                break
            end
            if enforce_monotonic_convergence && Θk ≥ 1.0
                @debug "Newton-Raphson diverged. Aborting. ||r|| = $residualnorm" _group=:nlsolve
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
