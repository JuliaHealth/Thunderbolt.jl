#####################################################################
#              Newmark-β time integration for elastodynamics        #
#####################################################################
@doc raw"""
    NewmarkSolver(; β, γ, inner_solver, system_matrix_type, monitor)

Newmark-β integration of the second order system ``M \ddot{u} + f_\mathrm{int}(u) = f_\mathrm{ext}``.

Given ``(u_n, v_n, a_n)`` the scheme forms the predictors
```math
\tilde{u} = u_n + \Delta t\, v_n + (\tfrac12 - \beta)\Delta t^2 a_n , \qquad
\tilde{v} = v_n + (1 - \gamma)\Delta t\, a_n
```
and solves the balance of momentum at ``t_{n+1}`` for the **displacement**, with
```math
a(u) = \frac{u - \tilde{u}}{\beta \Delta t^2} , \qquad v(u) = \tilde{v} + \gamma \Delta t\, a(u) .
```
The nonlinear solver therefore sees the residual and tangent
```math
r(u) = M a(u) + f_\mathrm{int}(u) - f_\mathrm{ext} , \qquad
J(u) = K(u) + \frac{1}{\beta \Delta t^2} M .
```

!!! note "Displacement form, not acceleration form"
    Textbooks usually solve the *acceleration* form, whose effective mass matrix
    ``M + \beta \Delta t^2 K`` is constant and can be factorized once. That relies on `K` being
    constant, which is true for linear elasticity and false for every material in this package. With
    a nonlinear internal force the unknown has to be the quantity the material is a function of. For
    a linear material the two forms are the same system scaled by ``\beta\Delta t^2``.

The defaults ``\beta = 1/4``, ``\gamma = 1/2`` are the average acceleration rule: unconditionally
stable, second order, and energy conserving. ``\gamma > 1/2`` adds numerical dissipation and drops
the scheme to first order; [`GeneralizedAlphaSolver`](@ref) dissipates at second order.

An unknown outside the mesh has no velocity and no acceleration. If its equation is of first order,
as for the states of a circuit in a monolithic 3D-0D problem, it is advanced by the θ-method with
``\theta = \beta/\gamma``, which is the trapezoidal rule for the defaults.

If the unknowns outside the mesh constrain the displacement, as a chamber pressure does through the
chamber volume, the scheme has to damp: an error in such a constraint otherwise changes its sign
from step to step and grows. This needs ``\gamma > 1/2`` and ``\beta > \gamma/2``, and the
average acceleration rule is refused. The initial velocity is projected onto the time derivative
of the constraint, by the correction of least kinetic energy.

Error tolerances are `init` keywords (`reltol`, `abstol`) as everywhere else in SciML, not fields
here.

The model is `M ü + f_int(u, u̇) = f_ext`. Damping enters through a rate dependent material
([`KelvinVoigtModel`](@ref)) or boundary condition ([`ViscousRobinBC`](@ref)); there is no damping
matrix.
"""
Base.@kwdef struct NewmarkSolver{T, SystemMatrixType} <: AbstractSolver
    β::T = 1 / 4
    γ::T = 1 / 2
    # Read once, at setup, to build the stage's nonlinear solver cache.
    inner_solver::AbstractNonlinearSolver      = MultiLevelNewtonRaphsonSolver()
    system_matrix_type::Type{SystemMatrixType} = ThreadedSparseMatrixCSR{Float64, Int64}
    # DO NOT USE THIS (will be replaced by proper logging system)
    monitor::Any = DefaultProgressMonitor()
end

@doc raw"""
    GeneralizedAlphaSolver(; ρ∞, inner_solver, system_matrix_type, monitor)

Generalized-α integration of the second order system of [`NewmarkSolver`](@ref), in the form of
Arnold and Brüls [ArnBru:2007:cgs](@cite). The Newmark formulas act on an acceleration-like variable
``\hat{a}`` instead of the acceleration ``a`` of the balance of momentum at ``t_{n+1}``, with
```math
(1 - \alpha_m)\,\hat{a}_{n+1} + \alpha_m \hat{a}_n = (1 - \alpha_f)\,a_{n+1} + \alpha_f a_n ,
\qquad \hat{a}_0 = a_0 .
```
The parameters follow from the spectral radius ``\rho_\infty \in [0, 1]`` of the scheme at infinite
frequency [ChuHul:1993:tia](@cite),
```math
\alpha_m = \frac{2\rho_\infty - 1}{\rho_\infty + 1} , \quad
\alpha_f = \frac{\rho_\infty}{\rho_\infty + 1} , \quad
\gamma = \tfrac12 + \alpha_f - \alpha_m , \quad
\beta = \tfrac14 \left( \gamma + \tfrac12 \right)^2 .
```
``\rho_\infty = 1`` is the average acceleration rule. ``\rho_\infty < 1`` damps what the step does not
resolve and keeps the second order at a fixed step size, also for the multiplier of a constraint
such as the chamber pressure of a 3D-0D problem. Unknowns outside the mesh are treated as by
[`NewmarkSolver`](@ref); a first order one is then advanced with ``\theta = \beta/\gamma > 1/2``,
which is of first order.

The step size is fixed: the scheme has no step size control.
"""
Base.@kwdef struct GeneralizedAlphaSolver{T, SystemMatrixType} <: AbstractSolver
    ρ∞::T
    inner_solver::AbstractNonlinearSolver      = MultiLevelNewtonRaphsonSolver()
    system_matrix_type::Type{SystemMatrixType} = ThreadedSparseMatrixCSR{Float64, Int64}
    # DO NOT USE THIS (will be replaced by proper logging system)
    monitor::Any = DefaultProgressMonitor()
end

const NewmarkFamilySolver = Union{NewmarkSolver, GeneralizedAlphaSolver}

SciMLBase.isadaptive(::NewmarkSolver) = true
SciMLBase.isadaptive(::GeneralizedAlphaSolver) = false

# The parameters of the Newmark formulas and of the recurrence of the acceleration-like variable.
_scheme_parameters(solver::NewmarkSolver) =
    (; solver.β, solver.γ, αₘ = zero(solver.β), αf = zero(solver.β))
function _scheme_parameters(solver::GeneralizedAlphaSolver)
    ρ∞ = solver.ρ∞
    0 ≤ ρ∞ ≤ 1 || throw(ArgumentError("ρ∞ = $ρ∞ is not a spectral radius in [0, 1]."))
    αₘ = (2ρ∞ - 1) / (ρ∞ + 1)
    αf = ρ∞ / (ρ∞ + 1)
    γ = 1 / 2 + αf - αₘ
    return (; β = (γ + 1 / 2)^2 / 4, γ, αₘ, αf)
end

# Whether an error in a constraint on the displacement decays from step to step.
_damps_constraints(solver::NewmarkSolver) = solver.γ > 1 / 2 && solver.β > solver.γ / 2
_damps_constraints(solver::GeneralizedAlphaSolver) = solver.ρ∞ < 1

"""
    InertiaStageOperator

The nonlinear operator of one stage of a second order scheme: the internal force operator plus the
inertia contribution `M a(u)`, with the acceleration affine in the stage unknown,

    a(u) = (u - ũ) / c .

The scheme writes `ũ` and `c` once per step -- for Newmark `ũ = uₙ + Δt vₙ + (½ - β)Δt² aₙ` and
`c = βΔt²`. The operator delegates to the wrapped one for
`f_int`/`K` and then adds `M a(u)` to the residual and `M/c` to the linearization, so the nonlinear
solver keeps seeing a plain operator.

`M` and `K` are assembled separately and recombined rather than fused into one element loop. That is
the same choice [`BackwardEulerAffineODEStage`](@ref) makes, and it is what keeps a change of `Δt`
cheap — the mass matrix is constant, only its scalar weight moves.

An algebraic term may hold the time derivative of its constraints on the displacement by second
multipliers `μ` ([`constraint_rate_dofs`](@ref)), which decouple the displacement of a step from its
velocity; see [LunSim:2006:scm](@cite) for Newmark and α-methods with constraints on displacement
and velocity. Velocity and acceleration are then affine in `u + Δt W μ`, with one column `M⁻¹Gᵀ` in
`W` per constraint, for the gradient `G` of the constraint at the initial state.
"""
mutable struct InertiaStageOperator{OpType, MassOpType, PositionsType, VectorType, T} <:
               AbstractNonlinearOperator
    const op::OpType
    const M::MassOpType
    # Where the stored entries of `M` sit among those of the matrix of `op`.
    const mass_positions::PositionsType
    # Displacement at which the acceleration vanishes, written once per step. One entry per
    # displacement dof, which lead the numbering of the stage.
    const ũ::VectorType
    # Scratch for a(u) in the numbering of the stage, as `M` multiplies it. An algebraic unknown has
    # no acceleration: its entry is never written and `M` has no entry for it.
    const aₜₘₚ::VectorType
    # The scale of the current step: `a(u) = (u - ũ)/c`
    c::T
    # The second multipliers: their dofs, the dofs of the constraints they belong to, `W` and `M W`.
    multipliers::Vector{Int}
    constraints::Vector{Int}
    W::Matrix{T}
    MW::SparseMatrixCSC{T, Int}
    # Scratch for `Δt W μ`, and for the anchor of the rate slot shifted by it.
    const shift::VectorType
    const anchor::VectorType
    Δt::T
end

# Δt W μ, against which the second multipliers shift the anchors of velocity and acceleration.
function _anchor_shift!(sop::InertiaStageOperator, u::AbstractVector)
    isempty(sop.multipliers) || mul!(sop.shift, sop.W, view(u, sop.multipliers), sop.Δt, false)
    return sop.shift
end

# The states with the anchor of the rate slot shifted, so that the elements form the velocity of
# the scheme.
function _shift_rate(sop::InertiaStageOperator, states::NamedTuple)
    isempty(sop.multipliers) && return states
    shift = _anchor_shift!(sop, states.u)
    (; slope, anchor) = states.v
    copyto!(sop.anchor, anchor)
    @inbounds @views @.. sop.anchor[1:length(shift)] -= shift
    return merge(states, (v = AffineRate(slope, sop.anchor),))
end

getJ(op::InertiaStageOperator) = getJ(op.op)
condensed_operator(op::InertiaStageOperator) = condensed_operator(op.op)
Base.eltype(sop::InertiaStageOperator) = eltype(getJ(sop))
Base.size(sop::InertiaStageOperator, args...) = size(getJ(sop), args...)

# The matrix of the wrapped operator holds the inertia since the last linearization.
LinearAlgebra.mul!(out::AbstractVector, sop::InertiaStageOperator, x::AbstractVector) =
    mul!(out, sop.op, x)

# out ← out + α M x. Of a block matrix only the leading block carries mass, and it is applied alone
# because the generic product of a block matrix with a plain vector visits every entry.
_add_mass_action!(out, M, x, α) = mul!(out, M, x, α, true)
function _add_mass_action!(out, M::BlockMatrix, x, α)
    M₁₁ = blocks(M)[1, 1]
    n = size(M₁₁, 1)
    mul!(view(out, 1:n), M₁₁, view(x, 1:n), α, true)
    return out
end

# The index in `nonzeros(J)` of every stored entry of `M`, block by block for a block matrix. The
# terms of the tangent outside the cells add entries to its pattern which the mass does not have.
function _nonzero_positions(J::SparseMatrixCSC, M::SparseMatrixCSC)
    Jrows, Mrows = rowvals(J), rowvals(M)
    positions = Vector{Int}(undef, nnz(M))
    for col in axes(M, 2), k in nzrange(M, col)
        range = nzrange(J, col)
        i = searchsortedfirst(view(Jrows, range), Mrows[k])
        i ≤ length(range) && Jrows[range[i]] == Mrows[k] ||
            error("The mass matrix has the entry ($(Mrows[k]), $col), which the tangent has not.")
        positions[k] = range[i]
    end
    return positions
end
_nonzero_positions(J::BlockMatrix, M::BlockMatrix) = map(_nonzero_positions, blocks(J), blocks(M))
# Any other matrix type has to share its pattern with the mass.
function _nonzero_positions(J, M)
    length(nonzeros(J)) == length(nonzeros(M)) || error(
        "The mass matrix and the tangent are $(nameof(typeof(J))) matrices of different sparsity " *
        "pattern, which cannot be combined.",
    )
    return Colon()
end

# J ← J + α M
function _add_scaled!(J, M, α, positions)
    @views nonzeros(J)[positions] .+= α .* nonzeros(M)
    return nothing
end
_add_scaled!(J::BlockMatrix, M::BlockMatrix, α, positions) =
    foreach((Jb, Mb, p) -> _add_scaled!(Jb, Mb, α, p), blocks(J), blocks(M), positions)

# a(u) = (u - ũ)/c, on the displacement dofs. `u` carries the algebraic unknowns and the condensed
# internal variables behind them, which have no acceleration.
function _newmark_acceleration!(a, sop::InertiaStageOperator, u::AbstractVector)
    n = length(sop.ũ)
    shift = _anchor_shift!(sop, u)
    @inbounds @views @.. a[1:n] = (u[1:n] + shift - sop.ũ) / sop.c
    return a
end

function _add_inertia_residual!(residual, sop::InertiaStageOperator, u::AbstractVector)
    a = _newmark_acceleration!(sop.aₜₘₚ, sop, u)
    _add_mass_action!(residual, FerriteOperators.operator_payload(sop.M), a, true)
    return nothing
end

# J ← K + M/c
function _add_inertia_linearization!(sop::InertiaStageOperator, ∂v)
    J = getJ(sop)
    _add_scaled!(J, FerriteOperators.operator_payload(sop.M), inv(sop.c), sop.mass_positions)
    # The columns of the second multipliers: `M Δt W / c` from the inertia and, with the weight `∂v`
    # of the rate slot, the velocity `∂v Δt W` in the rows of the constraint rates. Any other row
    # which reads the rate, such as the one of a dashpot, lacks its entry.
    (; multipliers, constraints, W, MW, Δt) = sop
    isempty(multipliers) && return nothing
    n = length(sop.ũ)
    for (constraint, μₖ) in zip(constraints, multipliers)
        # The row of the constraint holds its gradient.
        G = view(Vector(J[constraint, :]), 1:n)
        for (l, μₗ) in enumerate(multipliers)
            J[μₖ, μₗ] += ∂v * Δt * dot(G, view(W, :, l))
        end
    end
    for (l, μₗ) in enumerate(multipliers), i in nzrange(MW, l)
        J[rowvals(MW)[i], μₗ] += Δt / sop.c * nonzeros(MW)[i]
    end
    return nothing
end

# The inertia is the scheme's own term, so every entry point of the wrapped operator gains it. `u` is
# read out of the `:u` slot: the acceleration is a function of the stage unknowns alone.
function FerriteOperators.update_linearization!(
    sop::InertiaStageOperator,
    residual::AbstractVector,
    states::NamedTuple,
    p,
    ctx,
)
    update_linearization!(sop.op, residual, _shift_rate(sop, states), p, ctx)
    _add_inertia_residual!(residual, sop, states.u)
    _add_inertia_linearization!(sop, false)
    return nothing
end

function FerriteOperators.evaluate!(
    sop::InertiaStageOperator,
    residual::AbstractVector,
    states::NamedTuple,
    p,
    ctx,
)
    evaluate!(sop.op, residual, _shift_rate(sop, states), p, ctx)
    _add_inertia_residual!(residual, sop, states.u)
    return nothing
end

function FerriteOperators.assemble_weighted_jacobian!(
    W::AbstractMatrix,
    sop::InertiaStageOperator,
    weights::NamedTuple,
    states::NamedTuple,
    p,
    ctx,
)
    assemble_weighted_jacobian!(W, sop.op, weights, _shift_rate(sop, states), p, ctx)
    _add_inertia_linearization!(sop, get(weights, :v, false))
    return W
end

FerriteOperators.condense_internal!(
    sop::InertiaStageOperator,
    weights::Union{NamedTuple, Nothing},
    states::NamedTuple,
    p,
    ctx,
) = condense_internal!(sop.op, weights, _shift_rate(sop, states), p, ctx)

"""
    NewmarkStage(f, op, mapping, velocity_dofs, p)

The nonlinear problem one Newmark step poses.

Newmark condenses the velocity out: the step solves for the displacement and the condensed internal
variables against the *structural* problem's dof handler, and the velocity follows from the converged
displacement. So the stage's unknowns are a strict subset of the state's, wired to it by a
[`SolutionVectorMapping`](@ref) rather than by an assumed layout.

`update_state!` reconstructs the velocity from the same [`AffineRate`](@ref) the element is handed
to form the deformation rate, so the global corrector and the element's rate cannot drift apart.
"""
mutable struct NewmarkStage{FType, OpType, MapType, PType} <: AbstractStageFunction
    # The structural sub-problem: what the operator assembles against, and whose constraints and
    # residual norm the Newton uses.
    const f::FType
    const op::OpType
    const mapping::MapType
    # `velocity_dofs[i]` is the state dof carrying the velocity at structural dof `i`.
    const velocity_dofs::Vector{Int}
    p::PType
end

getoperator(sf::NewmarkStage) = sf.op
getfunction(sf::NewmarkStage) = sf.f
stage_mapping(sf::NewmarkStage) = sf.mapping
stage_parameters(sf::NewmarkStage) = sf.p
set_stage_parameters!(sf::NewmarkStage, p) = (sf.p = p; sf)

function update_state!(u::AbstractVector, sf::NewmarkStage, z::AbstractVector)
    scatter!(u, z, stage_mapping(sf))
    # v = ∂v∂u (u - uᵥ), in the structural numbering, written into the state's velocity block. This is
    # the same relation the element uses to form the deformation rate -- one statement, not two.
    rate = stage_parameters(sf).slots.v
    shift = _anchor_shift!(sf.op, z)
    @inbounds for (i, d) in enumerate(sf.velocity_dofs)
        u[d] = rate.slope * (z[i] + shift[i] - rate.anchor[i])
    end
    return u
end

struct NewmarkStageCache{StageType, SolverType, T}
    # The nonlinear problem one Newmark step poses: solve for the displacement and the condensed
    # internal variables, then reconstruct the velocity. The operator lives on it -- one owner, as for
    # `NewtonRaphsonSolverCache`.
    stage_function::StageType
    nlsolver::SolverType
    # The stage unknowns and the previous state gathered into the stage numbering.
    z::Vector{Float64}
    zprev::Vector{Float64}
    β::T
    γ::T
    αₘ::T
    αf::T
end

mutable struct NewmarkSolverCache{
    T,
    SolutionType <: AbstractVector{T},
    PrevSolutionType <: AbstractVector{T},
    TmpType <: AbstractVector{T},
    VelocityViewType <: AbstractVector{T},
    AccelerationType <: AbstractVector{T},
    VelocityReferenceType <: AbstractVector{T},
    StageType,
} <: AbstractTimeSolverCache
    # Current solution buffer
    uₙ::SolutionType
    # Last solution buffer
    uₙ₋₁::PrevSolutionType
    # Temporary buffer for interpolations and stuff
    tmp::TmpType
    # The velocity block of the solution vector. A view rather than a buffer: the velocity is state of
    # this second order system, so the integrator's own `u .= uprev` rollback covers it and no bespoke
    # restore is needed. The previous step's velocity is read straight out of `uprev` where it is
    # wanted, so it needs no field here.
    vₙ::VelocityViewType
    # The acceleration is *not* state -- it is determined by `(u, v)` through the balance of momentum
    # -- so it stays scheme workspace, kept only to avoid re-solving `M a = f_ext - f_int` each step.
    #
    # Caching it is what forces the rollback buffer. A step whose *solve* fails leaves `aₙ` untouched,
    # because `perform_step!` returns before the corrector. A step the error controller rejects does
    # not: the solve succeeded, `aₙ` already holds the rejected attempt's value, and the retry needs
    # the last accepted one to form its predictors. `aₙ₋₁` is that value.
    aₙ::AccelerationType
    aₙ₋₁::AccelerationType
    # The acceleration-like variable the Newmark formulas act on, and its rollback buffer. It is the
    # acceleration itself unless the scheme shifts it (generalized-α).
    âₙ::AccelerationType
    âₙ₋₁::AccelerationType
    # Scratch for the predictors
    ũ::AccelerationType
    ṽ::AccelerationType
    # The `uᵥ` of this step's velocity reconstruction, held at the structural problem's length so that the
    # element query can slice a cell out of it exactly as it does for the previous solution.
    uᵥ::VelocityReferenceType
    stage::StageType
    # DO NOT USE THIS (will be replaced by proper logging system). Read once per step, so untyped.
    monitor::Any
end

"""
    velocity(integrator)      -> v at `integrator.t`
    acceleration(integrator)  -> a at `integrator.t`
    velocity(integrator, t)   -> v interpolated to `t`
    acceleration(integrator, t)

The velocity and acceleration the scheme reconstructed.

The velocity is a field of the solution vector and could also be read out of it directly; these
accessors exist because the *interpolated* velocity at an interior `t` is not something a consumer can
assemble by hand. The acceleration has no block of its own -- it is determined by the state rather
than part of it -- so this is the only way to reach it.

**Pass the time whenever the solution is read at a chosen time rather than at a step boundary.**
`TimeChoiceIterator` and `intervals` interpolate `u` to the requested `t` but leave the integrator
sitting at the end of the step that bracketed it, so the no-argument form returns a velocity from a
*different* time than the `u` handed to the loop body:

```julia
for (u, t) in TimeChoiceIterator(integrator, 0.0:dtvis:tend)
    v = velocity(integrator, t)      # matches `u`
    v_wrong = velocity(integrator)   # the end of the bracketing step
end
```

!!! note "Accuracy"
    The displacement and the velocity come from the cubic Hermite interpolant through `(u, v)` at both
    step ends, which is second order and consistent with the update formulas -- in particular the
    velocity returned is the derivative of the displacement returned. The acceleration is that
    interpolant's second derivative, which is linear in the step and therefore only an approximation
    of the scheme's own. The condensed internal variables stay linear; they have no derivative here.
"""
velocity(cache::NewmarkSolverCache) = cache.vₙ
@doc (@doc velocity) acceleration(cache::NewmarkSolverCache) = cache.aₙ
velocity(integrator::ThunderboltTimeIntegrator) = velocity(integrator.cache)
acceleration(integrator::ThunderboltTimeIntegrator) = acceleration(integrator.cache)

# `aₙ₋₁` is written by `accept_step!`, which runs in the header of the *following* step, so after a
# completed step it holds the previous step's value and pairs with `integrator.tprev`. The previous
# velocity needs no such care: it is the velocity block of `integrator.uprev`.
velocity(integrator::ThunderboltTimeIntegrator, t) =
    _newmark_hermite(integrator, integrator.cache, t, Val(1))
acceleration(integrator::ThunderboltTimeIntegrator, t) =
    _newmark_hermite(integrator, integrator.cache, t, Val(2))

# The scheme has `u` and `v` at both ends of the step, so the unique cubic matching all four is
# available at no extra assembly, and it is second order rather than the first order a linear
# interpolant gives. Its first and second derivatives are the velocity and the acceleration, which is
# what keeps the three fields mutually consistent -- a linear interpolation of each separately does
# not satisfy `v = dₜu`.
interpolate_solution!(out, integrator::ThunderboltTimeIntegrator, cache::NewmarkSolverCache, t) =
    _newmark_hermite!(out, integrator, cache, t, Val(0))

@doc raw"""
    _newmark_hermite!(out, integrator, cache, t, ::Val{D})

`D`-th time derivative at `t` of the cubic Hermite interpolant through the displacement and
velocity blocks of `uprev` and `u`.

With ``\theta = (t - t_{n-1})/\Delta t`` the interpolant is
```math
u(\theta) = h_{00}u_{n-1} + \Delta t\, h_{10} v_{n-1} + h_{01} u_n + \Delta t\, h_{11} v_n
```
with the standard Hermite basis. `D = 0` gives the displacement, `D = 1` the velocity, `D = 2` the
acceleration. The velocity is *exact* at both endpoints by construction; the acceleration is the
interpolant's, which is linear in `θ` and therefore only an approximation of the scheme's own.
"""
function _newmark_hermite!(out, integrator::ThunderboltTimeIntegrator, cache, t, ::Val{D}) where {D}
    f = integrator.f
    udofs = f.state_mapping.dofs
    vdofs = f.velocity_dofs
    iv = internal_variable_range(f)
    Δt = integrator.t - integrator.tprev
    # Before the first step there is no interval to interpolate over. The current state answers any
    # `t` that can be asked at that point, and a zero-width interval would divide by zero.
    if Δt == zero(Δt)
        _newmark_endpoint!(out, integrator, cache, Val(D))
        return out
    end
    θ = (t - integrator.tprev) / Δt

    uprev, u = integrator.uprev, integrator.u
    c₀, c₁, c₂, c₃ = _hermite_weights(θ, Δt, Val(D))
    # The displacement block and the velocity block of the *same* interpolant: the velocity written
    # out is the derivative of the displacement written out, so a consumer reading both at one `t`
    # sees a consistent pair rather than two independently interpolated fields.
    d₀, d₁, d₂, d₃ = _hermite_weights(θ, Δt, Val(D + 1))
    @inbounds for i ∈ eachindex(vdofs)
        du, dv = udofs[i], vdofs[i]
        out[du] = c₀ * uprev[du] + c₁ * uprev[dv] + c₂ * u[du] + c₃ * u[dv]
        out[dv] = d₀ * uprev[du] + d₁ * uprev[dv] + d₂ * u[du] + d₃ * u[dv]
    end
    # The algebraic unknowns and the condensed internal variables have no derivative here, so they
    # stay linear.
    if D == 0
        algebraic = @view udofs[(length(vdofs)+1):end]
        for dofs in (algebraic, iv)
            isempty(dofs) && continue
            _linear_interpolation!(
                @view(out[dofs]),
                t,
                @view(uprev[dofs]),
                @view(u[dofs]),
                integrator.tprev,
                integrator.t,
            )
        end
    end
    return out
end

function _newmark_hermite(integrator::ThunderboltTimeIntegrator, cache, t, ::Val{D}) where {D}
    out = zeros(eltype(integrator.u), length(integrator.u))
    _newmark_hermite!(out, integrator, cache, t, Val(D))
    # The `D`-th derivative lives in the *displacement* block whatever `D` is -- the velocity block
    # carries the next one, so that a state vector filled at `D = 0` is internally consistent. Reading
    # it here would return the derivative one order too high.
    f = integrator.f
    return out[@view f.state_mapping.dofs[eachindex(f.velocity_dofs)]]
end

function _newmark_endpoint!(out, integrator, cache, ::Val{D}) where {D}
    f = integrator.f
    if D == 0
        copyto!(out, integrator.u)
    else
        # In the displacement block, as the interpolant writes its derivatives.
        fill!(out, zero(eltype(out)))
        src = D == 1 ? cache.vₙ : cache.aₙ
        udofs = f.state_mapping.dofs
        @inbounds for i ∈ eachindex(f.velocity_dofs)
            out[udofs[i]] = src[i]
        end
    end
    return nothing
end

# Hermite basis and its first two derivatives with respect to `t`, as the four weights of
# `(uprev, vprev, u, v)`.
@inline function _hermite_weights(θ, Δt, ::Val{0})
    θ² = θ * θ
    θ³ = θ² * θ
    return (2θ³ - 3θ² + 1, Δt * (θ³ - 2θ² + θ), -2θ³ + 3θ², Δt * (θ³ - θ²))
end
@inline function _hermite_weights(θ, Δt, ::Val{1})
    θ² = θ * θ
    return ((6θ² - 6θ) / Δt, 3θ² - 4θ + 1, (-6θ² + 6θ) / Δt, 3θ² - 2θ)
end
@inline _hermite_weights(θ, Δt, ::Val{2}) =
    ((12θ - 6) / Δt^2, (6θ - 4) / Δt, (-12θ + 6) / Δt^2, (6θ - 2) / Δt)
# The cubic's third derivative is constant, and is what the velocity block of an acceleration query
# carries.
@inline _hermite_weights(θ, Δt, ::Val{3}) = (12 / Δt^3, 6 / Δt^2, -12 / Δt^3, 6 / Δt^2)

# Newmark poses the internal forces *and* the inertia, so its operator is the structural one wrapped
# together with the mass. The handler is the structural problem's: the state carries a velocity field
# that neither term has an equation for.
function setup_stage_operator(
    f::ElastodynamicsFunction,
    solver::NewmarkFamilySolver,
    local_solver_cache,
    t₀,
)
    structural = f.structural
    dh = structural.dh
    # One strategy for both, so that the mass has the layout of the tangent.
    strategy = _stage_strategy(get_strategy(f), dh, getch(structural), solver)
    op = setup_operator(
        strategy,
        _annotate_with_local_solver_cache(structural.integrator, local_solver_cache),
        dh;
        slots = THUNDERBOLT_STAGE_SLOTS,
    )
    mass_operator = setup_operator(strategy, f.mass_term, solver, dh)
    _assert_combinable_mass(mass_operator)
    @timeit_debug "mass assembly" update_operator!(
        mass_operator,
        nothing,
        TimeIntegrationContext(t₀, zero(t₀), zero(t₀)),
    )

    n = length(f.velocity_dofs)
    return InertiaStageOperator(
        op,
        mass_operator,
        _nonzero_positions(getJ(op), FerriteOperators.operator_payload(mass_operator)),
        zeros(n),
        zeros(ndofs(dh)),
        one(Float64), # overwritten by the first step
        Int[],
        Int[],
        zeros(n, 0),
        spzeros(n, 0),
        zeros(n),
        zeros(solution_size(structural)),
        zero(Float64),
    )
end

function setup_solver_cache(
    f::ElastodynamicsFunction,
    solver::NewmarkFamilySolver,
    t₀;
    uprev       = nothing,
    u           = nothing,
    alias_uprev = true,
    alias_u     = false,
)
    vtype = Vector{Float64}
    # The stage assembles against the structural problem, so its sizes -- not the state's -- are what
    # the operator, the residual and the acceleration are built from.
    structural = f.structural
    nfe = ndofs(structural.dh)
    (; β, γ, αₘ, αf) = _scheme_parameters(solver)
    algebraic_model = _algebraic_term(structural.integrator, structural.dh)
    isempty(constraint_dofs(algebraic_model, structural.dh)) ||
        _damps_constraints(solver) ||
        error(
            "The algebraic term of the problem constrains the displacement, and the parameters " *
            "of the $(nameof(typeof(solver))) do not damp an error in such a constraint: it " *
            "changes its sign from step to step and grows. Use `GeneralizedAlphaSolver` with " *
            "`ρ∞ < 1`.",
        )

    if u === nothing
        _u = vtype(undef, solution_size(f))
        @warn "Cannot initialize u for $(typeof(solver))."
    else
        _u = alias_u ? u : recursivecopy(u)
    end

    if uprev === nothing
        _uprev = vtype(undef, solution_size(f))
        _uprev .= _u
    else
        _uprev = alias_uprev ? uprev : recursivecopy(uprev)
    end

    local_solver_cache = setup_local_solver_cache(f, solver.inner_solver)
    stage_op = setup_stage_operator(f, solver, local_solver_cache, t₀)
    z₀ = zeros(solution_size(structural))
    gather!(z₀, _u, f.state_mapping)
    check_initial_condition(algebraic_model, stage_op.op, z₀)
    stage_function = NewmarkStage(
        structural,
        stage_op,
        f.state_mapping,
        f.velocity_dofs,
        _newmark_stage_evaluation(
            structural,
            t₀,
            zero(t₀),
            one(Float64),
            zeros(solution_size(structural)),
            zeros(solution_size(structural)),
        ),
    )
    nlsolver =
        setup_stage_nlsolver_cache(stage_function, solver.inner_solver, local_solver_cache, nfe)

    vₙ = view(_u, f.velocity_dofs)
    if !isempty(constraint_dofs(algebraic_model, structural.dh))
        constraints = _initial_constraints(f, stage_op, _u, vₙ, t₀)
        _project_initial_velocity!(vₙ, f, constraints, t₀)
        multipliers = constraint_rate_dofs(algebraic_model, structural.dh)
        if !isempty(multipliers)
            stage_op.multipliers = multipliers
            stage_op.constraints = constraint_dofs(algebraic_model, structural.dh)
            stage_op.W = constraints.W
            stage_op.MW = sparse(constraints.Gᵀ)
        end
    end
    _uprev[f.velocity_dofs] .= vₙ
    aₙ = _consistent_initial_acceleration(f, stage_op, _u, vₙ, t₀)

    return NewmarkSolverCache(
        _u,
        _uprev,
        copy(_u),
        vₙ,
        aₙ,
        copy(aₙ),
        copy(aₙ),
        copy(aₙ),
        zeros(length(vₙ)),
        zeros(length(vₙ)),
        zeros(solution_size(structural)),
        NewmarkStageCache(
            stage_function,
            nlsolver,
            zeros(solution_size(structural)),
            zeros(solution_size(structural)),
            β,
            γ,
            αₘ,
            αf,
        ),
        solver.monitor,
    )
end

# The stage evaluation and the states of the stage operator at the initial state.
#
# Two things have to be right about it, and the Newmark parameter object is what makes both
# expressible:
#
#  * the internal state must not advance -- the forces are wanted at `Q₀`, not one step past it.
#    A vanishing timestep does that: `(Q - Qprev)/Δt = L(F, Q)` forces `Q → Qprev` as `Δt → 0`, so
#    the local solve returns the state it was handed.
#  * the deformation rate must be `∇v₀`, not zero. A rate dependent material's stress reads it, and
#    at `t₀` the body is moving at `v₀`. Since the anchor divides by the slope, `v(u₀) = v₀` holds
#    for *any* nonzero slope; unity is a conditioning choice rather than a dimensional one. The
#    seemingly natural `1/Δt` would place the anchor at `u₀ - v₀Δt`, which cancels to `u₀` in
#    floating point at the vanishing `Δt` used here, and then recover the velocity by dividing
#    that cancellation by `Δt`.
#
# `u₀` is copied because writing the condensed tail back is what the assembly does with it.
function _initial_stage_states(f::ElastodynamicsFunction, u₀, v₀, t₀)
    structural = f.structural
    z = zeros(solution_size(structural))
    gather!(z, u₀, f.state_mapping)
    ∂v∂u = one(eltype(z))
    uᵥ = copy(z)
    @inbounds @views @.. uᵥ[1:length(v₀)] = z[1:length(v₀)] - v₀ / ∂v∂u
    ztrial = copy(z)
    e = _newmark_stage_evaluation(structural, t₀, eps(Float64), ∂v∂u, uᵥ, copy(z))
    states = merge((u = ztrial,), e.slots)
    e.condensed && (states = merge(states, (q = InternalSource(ztrial),)))
    return z, e, states
end

# M⁻¹ r on the displacement block, because an algebraic unknown carries no mass. On a copy of the
# mass matrix: `apply_zero!` rewrites the constrained rows and columns, and the stage operator keeps
# using `M` for every step afterwards. A prescribed dof keeps a unit row against a vanishing
# right-hand side.
function _solve_mass(f::ElastodynamicsFunction, stage_op, r)
    M = _displacement_block(FerriteOperators.operator_payload(stage_op.M), eachindex(r))
    apply_zero!(M, r, getch(f.structural))
    return M \ r
end

# The constraint rows `g` of the algebraic term at the initial state: the unknowns `z` of the stage,
# the gradients `∂g` with respect to them, read off the stage matrix (no material enters these
# rows), the gradients `Gᵀ` with respect to the displacement without its prescribed dofs, one column
# per constraint, and `W = M⁻¹Gᵀ`.
function _initial_constraints(f::ElastodynamicsFunction, stage_op, u₀, v₀, t₀)
    structural = f.structural
    rows = constraint_dofs(_algebraic_term(structural.integrator, structural.dh), structural.dh)
    op = stage_op.op
    z, e, states = _initial_stage_states(f, u₀, v₀, t₀)
    e.condensed && condense_internal!(op, e.weights, states, e.p, e.ctx)
    J = getJ(op)
    assemble_weighted_jacobian!(J, op, e.weights, states, e.p, e.ctx)
    ∂g = stack((Vector(J[i, :]) for i in rows); dims = 1)
    Gᵀ = permutedims(∂g[:, eachindex(v₀)])
    # The mass solve zeroes the prescribed dofs of its right-hand side.
    W = stack(_solve_mass(f, stage_op, view(Gᵀ, :, k)) for k in axes(Gᵀ, 2))
    return (; z, ∂g, Gᵀ, W)
end

@doc raw"""
    _project_initial_velocity!(v₀, f, constraints, t₀)

Make the initial velocity satisfy the time derivative of the constraint rows ``g`` of the algebraic
term, ``\partial_u g\,\dot{u} = 0``, by the correction of least kinetic energy,
```math
v_0 \leftarrow v_0 - M^{-1} G^T \left( G M^{-1} G^T \right)^{-1} \partial_u g\,\dot{u} ,
\qquad G = \partial_d g .
```
The rates of the unknowns outside the mesh are the ones the term states
([`algebraic_rate!`](@ref)). A velocity violating the constraint is otherwise corrected by the first
steps, through a constraint force which grows as the step shrinks.
"""
function _project_initial_velocity!(v₀, f::ElastodynamicsFunction, constraints, t₀)
    (; z, ∂g, Gᵀ, W) = constraints
    dh = f.structural.dh
    u̇ = zeros(ndofs(dh))
    u̇[eachindex(v₀)] .= v₀
    algebraic_rate!(u̇, _algebraic_term(f.structural.integrator, dh), dh, z, t₀)
    v₀ .-= W * ((Gᵀ' * W) \ (∂g * u̇))
    return v₀
end

@doc raw"""
    _consistent_initial_acceleration(f, stage_op, u₀, v₀, t₀)

Solve ``M a_0 = f_\mathrm{ext}(t_0) - f_\mathrm{int}(u_0)`` for the initial acceleration of the
displacement, with the algebraic unknowns as `u₀` holds them.

Newmark needs an acceleration to start from, and it is not free to choose: it is what the balance of
momentum says at `t₀`. Starting from `a₀ = 0` instead is only correct when the initial state is an
equilibrium, and is silently wrong otherwise — which is exactly the interesting case, a structure
released from a deflected state.
"""
function _consistent_initial_acceleration(f::ElastodynamicsFunction, stage_op, u₀, v₀, t₀)
    z, e, states = _initial_stage_states(f, u₀, v₀, t₀)
    r = zeros(ndofs(f.structural.dh))
    if e.condensed
        # Only the internal forces are wanted, so this condenses residual-only. That also drops the
        # correctors, which is the honest outcome: they would belong to this vanishing-`Δt` anchor
        # state and not to any step, and the first real step condenses again before assembling.
        #
        # The report is deliberately not checked, and this is the one condensation in the package
        # where that is right. The vanishing `Δt` above poses `(Q - Qprev)/Δt = L(F, Q)`, whose root
        # sits a few ulps from `Qprev` -- so close that the local Newton cannot reduce its residual
        # below any tolerance and exhausts its iterations while standing exactly where the anchor
        # wants it. Non-convergence here is the degenerate problem's signature, not a failure, and
        # the flag carries no information about the model. A real failure of this bootstrap surfaces
        # as a wrong `a₀`, which the first step's own condensation then reports honestly.
        condense_internal!(stage_op.op, nothing, states, e.p, e.ctx)
    end
    evaluate!(stage_op.op, r, states, e.p, e.ctx)
    # The displacement dofs lead the structural numbering.
    return _solve_mass(f, stage_op, -r[eachindex(v₀)])
end

_displacement_block(M, d) = SparseMatrixCSC(M)[d, d]
_displacement_block(M::BlockMatrix, d) = SparseMatrixCSC(blocks(M)[1, 1])

@doc raw"""
    _newmark_affine_velocity!(uᵥ, ũ, ṽ, ∂v∂u)

Write the displacement at which the reconstructed velocity vanishes, i.e. the `uᵥ` of the
[`AffineRate`](@ref) this step hands the element.

Inserting the corrector ``v = \tilde{v} + \gamma\Delta t\,(u - \tilde{u})/(\beta\Delta t^2)`` into
``v(u) = \partial_u v\,(u - u_v)`` and collecting terms gives ``u_v = \tilde{u} - \tilde{v}/\partial_u v``.
The element then forms the rate from the *same* two ingredients backward Euler uses, and needs to know
nothing about Newmark.
"""
function _newmark_affine_velocity!(uᵥ, ũ, ṽ, ∂v∂u)
    @inbounds @views @.. uᵥ[1:length(ũ)] = ũ - ṽ / ∂v∂u
    return uᵥ
end

@doc raw"""
    _newmark_stage_evaluation(structural, t, Δt, ∂v∂u, uᵥ, uprev)

The discretization one Newmark step hands the elements.

The two time quantities stay apart. `Δt` is the interval the internal variable integrates over —
``d_tQ = L(F, Q)`` is first order whatever the global scheme does with ``u`` — while the velocity is
reconstructed as ``v(u) = \partial_u v\,(u - u_v)``. Under Newmark the two differ by
``\gamma/\beta``, and `weights` is what carries the reconstruction slope into the scheme matrix.
"""
_newmark_stage_evaluation(structural, t, Δt, ∂v∂u, uᵥ, uprev) = StageEvaluation(;
    slots     = (uprev = uprev, qprev = InternalSource(uprev), v = AffineRate(∂v∂u, uᵥ)),
    ctx       = TimeIntegrationContext(t, Δt, Δt),
    weights   = (u = true, v = ∂v∂u),
    condensed = has_internal_variables(structural),
)

# The scheme reports its error estimate to the *controller* via `set_error_estimate!`,
# so this dispatches on the integrator rather than on `(f, cache, t, Δt)`. Nothing about the step size
# control is stored on the solver cache.
function OrdinaryDiffEqCore.perform_step!(
    integrator::ThunderboltTimeIntegrator,
    cache::NewmarkSolverCache,
)
    if !perform_step!(integrator.f, cache, integrator.t, integrator.dt)
        integrator.force_stepfail = true
        return nothing
    end
    _newmark_report_error!(integrator, cache, integrator.dt)
    return nothing
end

function perform_step!(f::ElastodynamicsFunction, cache::NewmarkSolverCache, t, Δt)
    (; uₙ, uₙ₋₁, vₙ, aₙ, âₙ, ũ, ṽ, uᵥ, stage) = cache
    (; stage_function, nlsolver, β, γ, αₘ, αf) = stage
    stage_op = getoperator(stage_function)
    # The predictors and the stage unknowns live in the structural numbering, which the displacement
    # dofs lead.
    z = stage.z
    d = eachindex(vₙ)

    update_constraints!(f, cache, t + Δt)
    init_stage!(z, stage_function, uₙ)
    zprev = stage.zprev
    init_stage!(zprev, stage_function, uₙ₋₁)

    # Predictors, in the same shape as the Ferrite reference implementation.
    @inbounds @views @.. ũ = zprev[d] + Δt * vₙ + (1 / 2 - β) * Δt^2 * âₙ
    @inbounds @.. ṽ = vₙ + (1 - γ) * Δt * âₙ
    # The acceleration of the balance of momentum is affine in the displacement as well: insert
    # â(u) = (u - ũ)/(βΔt²) into (1 - αₘ) â(u) + αₘ âₙ = (1 - αf) a(u) + αf aₙ.
    stage_op.c = β * Δt^2 * (1 - αf) / (1 - αₘ)
    stage_op.Δt = Δt
    @inbounds @.. stage_op.ũ = ũ - β * Δt^2 / (1 - αₘ) * (αₘ * âₙ - αf * aₙ)

    # The two time quantities backward Euler conflates. `Δt` is what the *internal variable* integrates
    # over: `dₜQ = L(F, Q)` stays first order whatever the global scheme does with `u`, so its local
    # problem is unchanged. The `AffineRate` is how the deformation rate is formed and linearized.
    ∂v∂u = γ / (β * Δt)
    _newmark_affine_velocity!(uᵥ, ũ, ṽ, ∂v∂u)
    # A first order unknown outside the mesh reads the same rate slot, which makes its scheme the
    # θ-method with θ = β/γ. The rate of the previous step is recomputed, into the anchor itself.
    dh = f.structural.dh
    algebraic = (length(d)+1):ndofs(dh)
    fill!(view(uᵥ, algebraic), 0)
    algebraic_rate!(uᵥ, _algebraic_term(f.structural.integrator, dh), dh, zprev, t)
    @inbounds @views @.. uᵥ[algebraic] = zprev[algebraic] + (1 - β / γ) * Δt * uᵥ[algebraic]
    set_stage_parameters!(
        stage_function,
        _newmark_stage_evaluation(f.structural, t + Δt, Δt, ∂v∂u, uᵥ, zprev),
    )
    if !nlsolve!(z, stage_function, nlsolver, t + Δt)
        return false
    end

    # The acceleration is scheme workspace, so it is corrected here; the velocity is state and is
    # reconstructed by `update_state!` as the stage writes itself back.
    a = _newmark_acceleration!(stage_op.aₜₘₚ, stage_op, z)
    @inbounds @views @.. aₙ = a[d]
    @inbounds @views @.. âₙ = (z[d] + stage_op.shift - ũ) / (β * Δt^2)
    update_state!(uₙ, stage_function, z)

    return true
end

@doc raw"""
    _newmark_report_error!(integrator, cache, Δt)

Local error estimate of Zienkiewicz and Xie [ZieXie:1991:sae](@cite),

```math
e_{n+1} = \Delta t^2 \left( \beta - \tfrac{1}{6} \right) \left( a_{n+1} - a_n \right) ,
```

scaled into the usual `EEst ≤ 1` convention against `abstol + reltol·max(|u_{n+1}|, |u_n|)` and handed
to the controller with [`set_error_estimate!`](@ref).

It compares the Newmark update against the third order accurate one obtained with ``\beta = 1/6``, so
the difference of the two accelerations across the step is the whole estimate. Since
``a_{n+1} - a_n = O(\Delta t)``, the estimate is ``O(\Delta t^3)`` — the local error of a second order
scheme, which is what makes `alg_adaptive_order = 2` correct.

!!! note "Why no second right hand side evaluation"
    In the first order `(v, u)` formulation the acceleration is not part of the state, so an
    implementation there has to evaluate the right hand side again at the new state to recover it. The
    displacement form does not: the converged Newton *is* the statement
    `M a_{n+1} = f_ext - f_int(u_{n+1})`, so `aₙ` already holds that acceleration to solver tolerance
    and the estimator is free.

    An estimator formed from the solved acceleration and a fresh right hand side evaluation at the
    same state is identically zero, so the estimate has to straddle the step.

The first step is estimated like any other: `aₙ₋₁` then holds the consistent initial acceleration.

`β = 1/6` makes the estimator vanish identically, which is correct — that is the member of the family
the estimate is taken against — but it leaves the scheme with no error estimate.
"""
function _newmark_report_error!(integrator, cache::NewmarkSolverCache, Δt)
    controller_cache = integrator.controller_cache
    controller_cache === nothing && return nothing # fixed step size, nothing to report to

    (; uₙ, uₙ₋₁, aₙ, aₙ₋₁) = cache
    (; β) = cache.stage
    reltol = integrator.opts.reltol
    abstol = integrator.opts.abstol
    udofs = integrator.f.state_mapping.dofs
    err = zero(eltype(uₙ))
    # `aₙ` is in the structural numbering, `uₙ` in the state's: `udofs[k]` is the state dof of
    # structural dof `k`. The estimate covers the displacement, which is what has an acceleration.
    @inbounds for k in eachindex(aₙ)
        i = udofs[k]
        eᵢ = Δt^2 * (β - 1 / 6) * (aₙ[k] - aₙ₋₁[k])
        tolᵢ = abstol + reltol * max(abs(uₙ[i]), abs(uₙ₋₁[i]))
        err += (eᵢ / tolᵢ)^2
    end
    set_error_estimate!(controller_cache, sqrt(err / length(aₙ)))
    return nothing
end

# Only the acceleration: the velocity is part of the solution vector, so the integrator's own
# `uprev` bookkeeping carries it.
function _newmark_store_previous!(cache::NewmarkSolverCache)
    cache.aₙ₋₁ .= cache.aₙ
    cache.âₙ₋₁ .= cache.âₙ
    return nothing
end

function accept_step!(integrator::ThunderboltTimeIntegrator, cache::NewmarkSolverCache, controller)
    _newmark_store_previous!(cache)
    return store_previous_info!(integrator)
end

"""
Step size control for [`NewmarkSolver`](@ref) uses Thunderbolt's own [`PIDController`](@ref).

The only thing the scheme owes it is the scaled error estimate, reported with
[`set_error_estimate!`](@ref) at the end of a step. Everything derived from it -- the proposed step
size, whether the step is accepted, the error history -- lives on the controller cache.
"""
adaptive_order(::NewmarkSolver) = 2

# Söderlind's coefficients. `PIDController` scales them by the order, so they are stated once here
# rather than per scheme.
OrdinaryDiffEqCore.default_controller(QT, ::NewmarkSolver) =
    PIDController(QT(3 // 5), QT(-1 // 5), QT(0))
OrdinaryDiffEqCore.default_controller(QT, ::GeneralizedAlphaSolver) = error(
    "GeneralizedAlphaSolver has no step size control, its second order needs a fixed step size. " *
    "Drop `adaptive = true`.",
)

# The velocity is state and rides along in the solution vector, so the generic rollback restores it.
# The acceleration is not state -- it is determined by `(u, v)` -- and is kept only as workspace, so it
# is the one quantity that still needs a buffer of its own.
function rollback_state!(integrator::ThunderboltTimeIntegrator, cache::NewmarkSolverCache)
    @invoke rollback_state!(integrator, cache::Any)
    cache.aₙ .= cache.aₙ₋₁
    cache.âₙ .= cache.âₙ₋₁
    return nothing
end

restore_state!(u::AbstractVector, uprev::AbstractVector, cache::NewmarkSolverCache) =
    rollback_stage!(u, uprev, cache.stage.stage_function)
