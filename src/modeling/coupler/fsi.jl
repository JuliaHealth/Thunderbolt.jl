"""
    ChamberVolumeCoupling(chamber_surface_setname, lumped_volume_symbol, lumped_pressure_symbol, pressure_symbol_3D)

Descriptor for which volume to couple with which variable for the constraint.

`chamber_surface_setname` has to name a *closed* surface, e.g. the `"LVChamberSurface"` of
[`generate_ideal_lv_mesh`](@ref): the chamber volume is the divergence-theorem integral over it, and
that is the enclosed volume only where the surface closes.
"""
struct ChamberVolumeCoupling
    chamber_surface_setname::String
    # Untyped on purpose. These hold either a plain `Symbol` (hand-written lumped models) or a
    # `ModelingToolkit.Num` (MTK-backed ones), and naming the MTK type here would make this struct
    # undefinable without ModelingToolkit — which it must not be, since the `Symbol` flavour is used
    # without MTK. They are read during `semidiscretize` only, so leaving them untyped costs no
    # runtime.
    lumped_volume_symbol::Any
    lumped_pressure_symbol::Any
    pressure_symbol_3D::Symbol
end

"""
Enforce the constraints that
  chamber volume 3D (solid model) = chamber volume 0D (lumped circuit)
via Lagrange multipliers, where a surface pressure integral is introduced over each chamber surface.
The 3D volume is [`Thunderbolt.volume_integral`](@ref) over the closed chamber surface each
[`ChamberVolumeCoupling`](@ref) names.

This approach has been proposed by [RegSalAfrFedDedQar:2022:cem](@citet).
"""
struct LumpedFluidSolidCoupler <: AbstractCoupler
    chamber_couplings::Vector{ChamberVolumeCoupling}
    displacement_symbol::Any # see the note on `ChamberVolumeCoupling`
end

@doc raw"""
    volume_integral(x, d, F, N)

One quadrature point of the chamber volume `V³ᴰ(u)`, in the reference configuration.

```math
V = -\frac{1}{3} \oint_{\partial \Omega} (\bm{x} + \bm{d}) \cdot \bm{n} \, \mathrm{d}a
  = -\frac{1}{3} \oint_{\partial \Omega_0} (\bm{x} + \bm{d}) \cdot \mathrm{det}(\bm{F}) \bm{F}^{-T} \bm{N} \, \mathrm{d}A
```

the divergence theorem on the deformed chamber surface, pulled back with Nanson's formula. The sign
is the traversal's: a chamber surface is swept from the cells bounding the chamber, so `n` points
into it and the enclosed volume comes out positive.

This is a volume only where the surface is closed -- an endocardium open at the valvular orifice
gives a number that depends on the origin and is not the cavity. Closing it is the mesh's job, see
the `with_valvular_plane` keyword of [`generate_ideal_lv_mesh`](@ref).
"""
volume_integral(x::Vec, d::Vec, F::Tensor, N::Vec) = -det(F) * (x + d) ⋅ (transpose(inv(F)) ⋅ N) / 3

"""
    volume_rate_integral(x, d, F, N, v, ∇v)

The time derivative of [`volume_integral`](@ref) for the velocity `v` with gradient `∇v`.
"""
function volume_rate_integral(x::Vec, d::Vec, F::Tensor, N::Vec, v::Vec, ∇v::Tensor)
    J = det(F)
    invF = inv(F)
    cofF = transpose(invF)
    dₜJcofF = J * tr(∇v ⋅ invF) * cofF - J * transpose(invF ⋅ ∇v ⋅ invF)
    return -(J * (cofF ⋅ N) ⋅ v + (dₜJcofF ⋅ N) ⋅ (x + d)) / 3
end

"""
    flow_multiplier_symbol(pressure_symbol)

The name of the second multiplier of the chamber with the pressure `pressure_symbol`, see
[`RSAFDQ2022FlowConstrained`](@ref).
"""
flow_multiplier_symbol(pressure_symbol::Symbol) = Symbol(:μ_, pressure_symbol)

"""
    Pressure3D0DVolumeCoupler(chamber_surface_name, displacement_symbol, pressure_symbol, flow_symbol = nothing)

The 3D side of one chamber's 3D-0D tying, as a facet term of the structural model.

It contributes the chamber volume constraint
    ∫ V³ᴰ(u) ∂Ω - V⁰ᴰ(c)
where u are the unknowns in the 3D problem and c the unknowns in the 0D problem, and the pressure
contribution (i.e. variation w.r.t. p) for the term
    ∫ p n(u) δu ∂Ω
 [= ∫ p J(u) F(u)^-T n₀ δu ∂Ω₀]
where p is the unknown chamber pressure and u contains the unknown deformation field.

It declares the pressure as an algebraic variable, the endocardial facets as facet items and the
pressure dof as the facet items' global-dof tail. The `- V⁰ᴰ(c)` half of the chamber row is the
algebraic term's which closes the model, e.g. [`PrescribedChamberVolumes`](@ref). The chamber surface
is named rather than resolved, so the term is constructible where the model is written down and the
facetset is looked up at setup. `semidiscretize` refuses a structural model which carries the term
without such an algebraic term, see [`RSAFDQ2022Model`](@ref).

With a `flow_symbol` it declares a second algebraic variable and contributes the time derivative of
the chamber volume, `∂V³ᴰ/∂u ⋅ v`, to its row.
"""
struct Pressure3D0DVolumeCoupler
    chamber_surface_name::String
    displacement_symbol::Symbol
    pressure_symbol::Symbol
    flow_symbol::Union{Symbol, Nothing}
end

Pressure3D0DVolumeCoupler(chamber_surface_name, displacement_symbol, pressure_symbol) =
    Pressure3D0DVolumeCoupler(chamber_surface_name, displacement_symbol, pressure_symbol, nothing)

algebraic_variables(model::Pressure3D0DVolumeCoupler) =
    model.flow_symbol === nothing ? (model.pressure_symbol,) :
    (model.pressure_symbol, model.flow_symbol)

# The algebraic variables are the facet items' own tail, so the only local systems they enter are the
# tying facets': the displacement dofs of the cells carrying one, and nothing beyond them.
algebraic_couplings(model::Pressure3D0DVolumeCoupler, dh) = (
    FacetCoupling(
        getfacetset(get_grid(dh), model.chamber_surface_name);
        algebraic_coupling = Tuple(
            (model.displacement_symbol, name) for name in algebraic_variables(model)
        ),
    ),
)

@concrete struct Pressure3D0DVolumeCouplerCache <: AbstractSurfaceElementCache
    fv
    displacement_range
    pressure_index
    # `nothing` unless the term carries the row of the flow.
    flow_index
    # Which chamber this cache serves. `pressure_index` cannot say so: it is a position in the
    # subdomain's augmented tail, and the subdomains differ in `ndofs_per_cell`.
    pressure_symbol
end

duplicate_for_device(device, cache::Pressure3D0DVolumeCouplerCache) =
    Pressure3D0DVolumeCouplerCache(
        duplicate_for_device(device, cache.fv),
        cache.displacement_range,
        cache.pressure_index,
        cache.flow_index,
        cache.pressure_symbol,
    )

# The chamber pressure belongs to no cell, so it enters the facet items' local system as their
# global-dof tail; the endocardial facets carrying the term are their own traversal rather than a
# per-facet membership test on the cell sweep. The declared set spans whatever subdomains the chamber
# surface touches, and each subdomain declares the part it owns. The declaration is the facet items'
# alone, so the subdomain's volumetric kernels keep the pure displacement system and the pressure's
# sparsity is the tying surface, not the mesh.
FerriteOperators.facet_item_global_dofs(model::Pressure3D0DVolumeCoupler, sdh::SubDofHandler) =
    Int[only(algebraic_dofs(sdh.dh, name)) for name in algebraic_variables(model)]

FerriteOperators.facet_items(model::Pressure3D0DVolumeCoupler, sdh::SubDofHandler) = filter(
    facet -> facet[1] ∈ sdh.cellset,
    getfacetset(get_grid(sdh.dh), model.chamber_surface_name),
)

"""
    setup_facet_item_cache(model::Pressure3D0DVolumeCoupler, qr, sdh, global_dof_range)

The coupling cache for one chamber on one subdomain, with `global_dof_range` naming where that
chamber's algebraic variables sit in the augmented local system `[celldofs(cell); global dofs]`.

The range is a parameter because several chambers may share a subdomain's tail, and only the
integrator holding all of them knows their order.
"""
function FerriteOperators.setup_facet_item_cache(
    model::Pressure3D0DVolumeCoupler,
    qr::FacetQuadratureRule,
    sdh::SubDofHandler,
    global_dof_range,
)
    ip     = Ferrite.getfieldinterpolation(sdh, model.displacement_symbol)
    ip_geo = geometric_subdomain_interpolation(sdh)
    return Pressure3D0DVolumeCouplerCache(
        FacetValues(qr, ip, ip_geo),
        dof_range(sdh, model.displacement_symbol),
        first(global_dof_range),
        model.flow_symbol === nothing ? nothing : last(global_dof_range),
        model.pressure_symbol,
    )
end

"""
    _chamber_volume_facet(fv, coords, dₑ) -> V

One facet's contribution to `∫_Γ V³ᴰ(u) dΓ`, over a `FacetValues` already reinitialized on it.

The single spelling of the volume integral's quadrature loop. Three consumers integrate through it:
the tying kernel's chamber row, the [`ChamberVolumeFunctional`](@ref) reduction, and the reference
volume [`compute_chamber_volume`](@ref) evaluates before any operator exists — so none of the three
can drift from the others.
"""
function _chamber_volume_facet(fv, coords, dₑ)
    V = zero(eltype(dₑ))
    for qp = 1:getnquadpoints(fv)
        ∇d = function_gradient(fv, qp, dₑ)
        F  = one(∇d) + ∇d
        d  = function_value(fv, qp, dₑ)
        x  = spatial_coordinate(fv, qp, coords)
        V  += volume_integral(x, d, F, getnormal(fv, qp)) * getdetJdV(fv, qp)
    end
    return V
end

"""
    PrescribedChamberVolumes(pressure_symbols, volumes)

Algebraic term closing the chamber rows of the [`Pressure3D0DVolumeCoupler`](@ref)s named by
`pressure_symbols` with given volumes, `r[pₖ] -= volumes[k]`.

`volumes` may be overwritten at any time, e.g. by a [`ParameterSynchronizer`](@ref).
"""
struct PrescribedChamberVolumes{V <: AbstractVector}
    pressure_symbols::Vector{Symbol}
    volumes::V
end

struct PrescribedChamberVolumesCache{V}
    volumes::V
end

duplicate_for_device(device, cache::PrescribedChamberVolumesCache) = cache

closed_variables(term::PrescribedChamberVolumes) = term.pressure_symbols

FerriteOperators.algebraic_items(term::PrescribedChamberVolumes, dh::DofHandler) =
    [[only(algebraic_dofs(dh, symbol))] for symbol in term.pressure_symbols]

FerriteOperators.setup_algebraic_cache(term::PrescribedChamberVolumes, ::DofHandler) =
    PrescribedChamberVolumesCache(term.volumes)

# The row is constant in every slot, so the tangent kernels have nothing to add.
FerriteOperators.provides_analytic(
    ::Type{<:PrescribedChamberVolumesCache},
    ::Union{
        FerriteOperators.JacobianKind{:u},
        FerriteOperators.JacobianResidualKind,
        FerriteOperators.WeightedJacobianKind,
    },
) = true

FerriteOperators.assemble_algebraic!(
    req::Union{FerriteOperators.ResidualRequest, FerriteOperators.JacobianResidualRequest},
    cache::PrescribedChamberVolumesCache,
    args::FerriteOperators.AlgebraicArgs,
) = (req.r[1] -= cache.volumes[args.item.index]; nothing)

FerriteOperators.assemble_algebraic!(
    ::Union{FerriteOperators.JacobianRequest{:u}, FerriteOperators.WeightedJacobianRequest},
    ::PrescribedChamberVolumesCache,
    ::FerriteOperators.AlgebraicArgs,
) = nothing

"""
    LumpedCirculationTerm(circuit_model, coupler)

Algebraic term of the monolithic 3D-0D problem. The states `c` of the circuit are algebraic variables
next to the chamber pressures `p` of the [`Pressure3D0DVolumeCoupler`](@ref)s. The term closes the
chamber rows with the chamber volumes of the circuit, `r[pₖ] -= c[Vₖ]`, and contributes the circuit
itself, `r[c] = dₜc - f(c, p, t)`, reading the rate from the `v` slot.

With `constrain_flow` it also closes the rows of the second multipliers `μ` of the couplers with the
rates of these volumes, `r[μₖ] -= dₜc[Vₖ]`.
"""
struct LumpedCirculationTerm{M <: AbstractLumpedCirculatoryModel}
    model::M
    # The 3D chamber pressures, in coupler order.
    pressure_symbols::Vector{Symbol}
    # The second multipliers of the chambers, in coupler order. Empty unless the flow is constrained.
    flow_symbols::Vector{Symbol}
    # Per chamber, the circuit state holding its volume and the slot of its pressure in the external
    # input of the circuit.
    volume_states::Vector{Int}
    pressure_slots::Vector{Int}
    # The default initial state of the circuit.
    state_defaults::Vector{Float64}
end

function LumpedCirculationTerm(
    model::AbstractLumpedCirculatoryModel,
    coupler::LumpedFluidSolidCoupler;
    constrain_flow = false,
)
    couplings = coupler.chamber_couplings
    state_defaults = zeros(num_states(model))
    default_initial_state!(state_defaults, model)
    pressure_symbols = [coupling.pressure_symbol_3D for coupling in couplings]
    return LumpedCirculationTerm(
        model,
        pressure_symbols,
        constrain_flow ? flow_multiplier_symbol.(pressure_symbols) : Symbol[],
        [get_variable_symbol_index(model, coupling.lumped_volume_symbol) for coupling in couplings],
        [
            get_parameter_symbol_index(model, coupling.lumped_pressure_symbol) for
            coupling in couplings
        ],
        state_defaults,
    )
end

LumpedCirculationTerm(model::MTKLumpedCicuitModel, ::LumpedFluidSolidCoupler; kwargs...) = error(
    "A monolithic 3D-0D problem evaluates the right-hand side of the circuit with the chamber " *
    "pressures as unknowns, which an `MTKLumpedCicuitModel` does not offer. Use `RSAFDQ2022Split`.",
)

algebraic_variables(term::LumpedCirculationTerm) = state_symbols(term.model)

function algebraic_default(term::LumpedCirculationTerm, name::Symbol)
    i = findfirst(==(name), state_symbols(term.model))
    return i === nothing ? 0.0 : term.state_defaults[i]
end

"""
    check_initial_condition(algebraic_model, op, u)

Reject an initial condition `u` which violates a constraint of the algebraic term of the stage
operator `op`. Defaults to accepting.
"""
check_initial_condition(algebraic_model, op, u) = nothing

# The first step enforces the chamber rows `V³ᴰ(d) - c[V] = 0`, so an initial violation would be
# removed by a jump of the displacement.
function check_initial_condition(term::LumpedCirculationTerm, op, u)
    dh = get_dof_handler(op)
    symbols = state_symbols(term.model)
    for (pressure_symbol, volume_state) in zip(term.pressure_symbols, term.volume_states)
        V³ᴰ = chamber_volume(op, pressure_symbol, u)
        V⁰ᴰ = u[only(algebraic_dofs(dh, symbols[volume_state]))]
        isapprox(V³ᴰ, V⁰ᴰ; rtol = 1e-8) || error(
            "The initial volume $(V⁰ᴰ) of the circuit state $(repr(symbols[volume_state])) " *
            "differs from the volume $(V³ᴰ) which the mesh encloses in the chamber of " *
            "$(repr(pressure_symbol)). Set the circuit state to the mesh volume, e.g. through " *
            "`create_initial_condition`.",
        )
    end
    return nothing
end

# The local system of the one item is [p; μ; c], with entries between all of its unknowns.
closed_variables(term::LumpedCirculationTerm) = (term.pressure_symbols..., term.flow_symbols...)

_item_symbols(term::LumpedCirculationTerm) =
    (closed_variables(term)..., state_symbols(term.model)...)

FerriteOperators.algebraic_items(term::LumpedCirculationTerm, dh::DofHandler) =
    [Int[only(algebraic_dofs(dh, name)) for name in _item_symbols(term)]]

function algebraic_couplings(term::LumpedCirculationTerm, dh)
    names = _item_symbols(term)
    return (
        AlgebraicCoupling(; algebraic_coupling = [a => b for a in names, b in names if a != b]),
    )
end

function algebraic_rate!(rate, term::LumpedCirculationTerm, dh, u, t)
    (; model, pressure_symbols, pressure_slots) = term
    cdofs = Int[only(algebraic_dofs(dh, name)) for name in state_symbols(model)]
    external_input = zeros(length(pressure_symbols))
    for (slot, name) in zip(pressure_slots, pressure_symbols)
        external_input[slot] = u[only(algebraic_dofs(dh, name))]
    end
    lumped_driver!(view(rate, cdofs), view(u, cdofs), t, external_input, model)
    return rate
end

constraint_dofs(term::Union{PrescribedChamberVolumes, LumpedCirculationTerm}, dh) =
    Int[only(algebraic_dofs(dh, symbol)) for symbol in term.pressure_symbols]

constraint_rate_dofs(term::LumpedCirculationTerm, dh) =
    Int[only(algebraic_dofs(dh, symbol)) for symbol in term.flow_symbols]

struct LumpedCirculationCache{M}
    model::M
    volume_states::Vector{Int}
    pressure_slots::Vector{Int}
    # The number of second multipliers, which sit between the pressures and the circuit states.
    nflow::Int
end

# The position before the first circuit state in the item.
_state_offset(cache::LumpedCirculationCache) = length(cache.volume_states) + cache.nflow

duplicate_for_device(device, cache::LumpedCirculationCache) = cache

FerriteOperators.setup_algebraic_cache(term::LumpedCirculationTerm, ::DofHandler) =
    LumpedCirculationCache(
        term.model,
        term.volume_states,
        term.pressure_slots,
        length(term.flow_symbols),
    )

# The rows of the item without the rate, `[-c[V]; 0; -f(c, p, t)]`.
function _circulation_rows(cache::LumpedCirculationCache, u::AbstractVector{T}, t) where {T}
    (; model, volume_states, pressure_slots) = cache
    np = length(volume_states)
    offset = _state_offset(cache)
    c = @view u[(offset+1):end]
    external_input = Vector{T}(undef, np)
    external_input[pressure_slots] = @view u[1:np]
    rows = zeros(T, length(u))
    lumped_driver!(@view(rows[(offset+1):end]), c, t, external_input, model)
    for i = (offset+1):length(u)
        rows[i] = -rows[i]
    end
    for k = 1:np
        rows[k] = -c[volume_states[k]]
    end
    return rows
end

function _add_circulation_residual!(r, cache::LumpedCirculationCache, args)
    np = length(cache.volume_states)
    offset = _state_offset(cache)
    v = args.states.v
    r .+= _circulation_rows(cache, args.states.u, FerriteOperators.evaluation_time(args.ctx))
    for i = (offset+1):length(r)
        r[i] += v[i]
    end
    for k = 1:cache.nflow
        r[np+k] -= v[offset+cache.volume_states[k]]
    end
    return nothing
end

# `w` weighs the sensitivity with respect to the unknowns and `wv` the one with respect to the rate.
function _add_circulation_tangent!(K, cache::LumpedCirculationCache, args, w, wv)
    np = length(cache.volume_states)
    t = FerriteOperators.evaluation_time(args.ctx)
    ∂rows = ForwardDiff.jacobian(u -> _circulation_rows(cache, u, t), args.states.u)
    @. K += w * ∂rows
    offset = _state_offset(cache)
    for i = (offset+1):size(K, 1)
        K[i, i] += wv
    end
    for k = 1:cache.nflow
        K[np+k, offset+cache.volume_states[k]] -= wv
    end
    return nothing
end

FerriteOperators.provides_analytic(
    ::Type{<:LumpedCirculationCache},
    ::Union{
        FerriteOperators.JacobianKind{:u},
        FerriteOperators.JacobianResidualKind,
        FerriteOperators.WeightedJacobianKind,
    },
) = true

FerriteOperators.assemble_algebraic!(
    req::FerriteOperators.ResidualRequest,
    cache::LumpedCirculationCache,
    args::FerriteOperators.AlgebraicArgs,
) = _add_circulation_residual!(req.r, cache, args)

# The rate slot is frozen under `∂F/∂u`.
FerriteOperators.assemble_algebraic!(
    req::FerriteOperators.JacobianRequest{:u},
    cache::LumpedCirculationCache,
    args::FerriteOperators.AlgebraicArgs,
) = _add_circulation_tangent!(req.K, cache, args, true, false)

function FerriteOperators.assemble_algebraic!(
    req::FerriteOperators.JacobianResidualRequest,
    cache::LumpedCirculationCache,
    args::FerriteOperators.AlgebraicArgs,
)
    _add_circulation_residual!(req.r, cache, args)
    _add_circulation_tangent!(req.K, cache, args, true, false)
    return nothing
end

function FerriteOperators.assemble_algebraic!(
    req::FerriteOperators.WeightedJacobianRequest,
    cache::LumpedCirculationCache,
    args::FerriteOperators.AlgebraicArgs,
)
    haskey(req.weights, :v) || throw(
        ArgumentError(
            "A weighted Jacobian over a circulation term must weigh the `v` slot; got slots " *
            "$(keys(req.weights)). The rate of the circuit states enters through it.",
        ),
    )
    _add_circulation_tangent!(req.K, cache, args, _u_weight(req.weights), req.weights.v)
    return nothing
end

# The term reads the displacement and the pressure alone, so of a weighted Jacobian only the `:u`
# weight acts here.
FerriteOperators.provides_analytic(
    ::Type{<:Pressure3D0DVolumeCouplerCache},
    ::Union{
        FerriteOperators.JacobianKind{:u},
        FerriteOperators.JacobianResidualKind,
        FerriteOperators.WeightedJacobianKind,
    },
) = true

@inline _tangent_weight(req) = true
@inline _tangent_weight(req::FerriteOperators.WeightedJacobianRequest) = _u_weight(req.weights)
# The rate slot is frozen under `∂F/∂u`.
@inline _rate_weight(req) = false
@inline _rate_weight(req::FerriteOperators.WeightedJacobianRequest) = get(req.weights, :v, false)

FerriteOperators.assemble_facet!(
    req::FerriteOperators.ResidualRequest,
    cache::Pressure3D0DVolumeCouplerCache,
    args::FerriteOperators.FacetArgs,
    local_facet_index::Int,
) = _assemble_3D0D_coupling_facet!(req, cache, args, local_facet_index)

FerriteOperators.assemble_facet!(
    req::FerriteOperators.JacobianRequest{:u},
    cache::Pressure3D0DVolumeCouplerCache,
    args::FerriteOperators.FacetArgs,
    local_facet_index::Int,
) = _assemble_3D0D_coupling_facet!(req, cache, args, local_facet_index)

FerriteOperators.assemble_facet!(
    req::FerriteOperators.JacobianResidualRequest,
    cache::Pressure3D0DVolumeCouplerCache,
    args::FerriteOperators.FacetArgs,
    local_facet_index::Int,
) = _assemble_3D0D_coupling_facet!(req, cache, args, local_facet_index)

FerriteOperators.assemble_facet!(
    req::FerriteOperators.WeightedJacobianRequest,
    cache::Pressure3D0DVolumeCouplerCache,
    args::FerriteOperators.FacetArgs,
    local_facet_index::Int,
) = _assemble_3D0D_coupling_facet!(req, cache, args, local_facet_index)

# One body for the four requests: which buffers it fills is decided on the request type, so the
# branches fold away per kernel.
function _assemble_3D0D_coupling_facet!(
    req,
    element_cache::Pressure3D0DVolumeCouplerCache,
    args::FerriteOperators.FacetArgs,
    local_facet_index::Int,
)
    (; fv, displacement_range, pressure_index, flow_index) = element_cache
    geometry_cache = args.cell

    reinit!(fv, geometry_cache, local_facet_index)

    # The chamber pressure is the tail of the augmented local system, `[celldofs(cell); pressure]`.
    uₑ = args.states.u
    pdof = pressure_index
    dₑ = @view uₑ[displacement_range]
    p = uₑ[pdof]
    coords = getcoordinates(geometry_cache)

    residual =
        req isa Union{FerriteOperators.ResidualRequest, FerriteOperators.JacobianResidualRequest}
    jacobian =
        req isa Union{
            FerriteOperators.JacobianRequest{:u},
            FerriteOperators.JacobianResidualRequest,
            FerriteOperators.WeightedJacobianRequest,
        }
    w = _tangent_weight(req)
    wv = _rate_weight(req)

    for qp in QuadratureIterator(fv)
        # Part 1: Surface pressure part
        ∂Ω₀ = getdetJdV(fv, qp)

        ∇d = function_gradient(fv, qp, dₑ)
        F = one(∇d) + ∇d
        J = det(F)
        invF = inv(F)
        cofF = transpose(invF)

        n₀ = getnormal(fv, qp)
        n = cofF ⋅ n₀

        for i ∈ 1:getnbasefunctions(fv)
            δuᵢ = shape_value(fv, qp, i)
            residual && (req.r[displacement_range[i]] += p * J * n ⋅ δuᵢ * ∂Ω₀)
            if jacobian
                for j ∈ 1:getnbasefunctions(fv)
                    ∇δuⱼ = shape_gradient(fv, qp, j)
                    # Add contribution to the tangent
                    #   δF^-1 = -F^-1 δF F^-1
                    #   δJ = J tr(δF F^-1)
                    # Product rule
                    δcofF = -transpose(invF ⋅ ∇δuⱼ ⋅ invF)
                    δJ = J * tr(∇δuⱼ ⋅ invF)
                    δJcofF = δJ * cofF + J * δcofF
                    req.K[displacement_range[i], displacement_range[j]] +=
                        w * p * (δJcofF ⋅ n₀) ⋅ δuᵢ * ∂Ω₀
                end
                req.K[displacement_range[i], pdof] += w * J * n ⋅ δuᵢ * ∂Ω₀
            end
        end

        # Part 2: Chamber volume constraint part. Its residual is the whole facet integral, taken
        # once below through `_chamber_volume_facet`; what is left here is the tangent.
        d = function_value(fv, qp, dₑ)
        x = spatial_coordinate(fv, qp, coords)
        if jacobian
            # Via chain rule we obtain:
            #   δV(u,F(u)) = δu ⋅ dVdu + δF : dVdF
            ∂V∂u = Tensors.gradient(u_ -> volume_integral(x, u_, F, n₀), d)
            ∂V∂F = Tensors.gradient(u_ -> volume_integral(x, d, u_, n₀), F)
            for j ∈ 1:getnbasefunctions(fv)
                δuⱼ = shape_value(fv, qp, j)
                ∇δuⱼ = shape_gradient(fv, qp, j)
                req.K[pdof, displacement_range[j]] += w * (∂V∂u ⋅ δuⱼ + ∂V∂F ⊡ ∇δuⱼ) * ∂Ω₀
            end
            # req.K[pdof, pdof] += 0
        end

        # Part 3: The time derivative of the chamber volume, in the row of the second multiplier.
        flow_index === nothing && continue
        vₑ = @view args.states.v[displacement_range]
        v = function_value(fv, qp, vₑ)
        ∇v = function_gradient(fv, qp, vₑ)
        residual && (req.r[flow_index] += volume_rate_integral(x, d, F, n₀, v, ∇v) * ∂Ω₀)
        if jacobian
            ∂V̇∂u = Tensors.gradient(u_ -> volume_rate_integral(x, u_, F, n₀, v, ∇v), d)
            ∂V̇∂F = Tensors.gradient(u_ -> volume_rate_integral(x, d, u_, n₀, v, ∇v), F)
            # The rate enters linearly, so its sensitivity is the one of the volume above.
            for j ∈ 1:getnbasefunctions(fv)
                δuⱼ = shape_value(fv, qp, j)
                ∇δuⱼ = shape_gradient(fv, qp, j)
                req.K[flow_index, displacement_range[j]] +=
                    (w * (∂V̇∂u ⋅ δuⱼ + ∂V̇∂F ⊡ ∇δuⱼ) + wv * (∂V∂u ⋅ δuⱼ + ∂V∂F ⊡ ∇δuⱼ)) * ∂Ω₀
            end
        end
    end

    residual && (req.r[pdof] += _chamber_volume_facet(fv, coords, dₑ))

    return nothing
end

"""
    ChamberVolumeFunctional(pressure_symbol)

The reduction `V³ᴰ = ∫_Γ V³ᴰ(u) dΓ` over one chamber's tying facets.

`pressure_symbol` names the chamber, matching the [`Pressure3D0DVolumeCoupler`](@ref) that declared
it. One sweep evaluates one chamber: a facet belonging to a different chamber contributes nothing,
so an operator carrying several couplers is swept once per chamber. Only the facet-item family can
carry a surface integral, so the kind is declared over that family alone — an operator without the
coupler's facet items fails the reduction's precondition instead of answering a silent zero.

Evaluate through [`chamber_volume`](@ref).
"""
struct ChamberVolumeFunctional
    pressure_symbol::Symbol
end

FerriteOperators.reduction_families(::Type{ChamberVolumeFunctional}) = (:facets,)
functional_value_type(::ChamberVolumeFunctional) = Float64

function FerriteOperators.evaluate_facet_functional(
    kind::ChamberVolumeFunctional,
    cache::Pressure3D0DVolumeCouplerCache,
    args::FerriteOperators.FacetArgs,
    local_facet_index::Int,
)
    kind.pressure_symbol === cache.pressure_symbol || return nothing
    reinit!(cache.fv, args.cell, local_facet_index)
    dₑ = @view args.states.u[cache.displacement_range]
    return _chamber_volume_facet(cache.fv, getcoordinates(args.cell), dₑ)
end

# The chambers an operator's tying facets serve. A reduction for a symbol none of them names would
# come back as a silent zero -- every facet declining is a legitimate empty sum to the engine -- so
# `chamber_volume` rejects it here instead.
_chamber_symbols(cache) = ()
_chamber_symbols(cache::Pressure3D0DVolumeCouplerCache) = (cache.pressure_symbol,)
_chamber_symbols(cache::FerriteOperators.CompositeFacetItemCache) =
    Tuple(sym for inner in cache.inner_caches for sym in _chamber_symbols(inner))
_tied_chamber_symbols(op) = unique!(
    Symbol[
        sym for sc in get_subdomain_caches(op) if sc.domain isa FacetItemDomain for
        sym in _chamber_symbols(sc.domain.element)
    ],
)

"""
    chamber_volume(op, pressure_symbol, states, p = nothing, ctx = nothing) -> V³ᴰ

The 3D chamber volume `∫_Γ V³ᴰ(u) dΓ` of the chamber named by `pressure_symbol`, reduced over the
tying facets `op` assembles.

`states` carries the operator's slots (`(u = u,)` for a stationary evaluation). Nothing is written
into `op`, and the integrand is the chamber row's own, so this reports the volume the coupled
residual balances against `V⁰ᴰ`. A symbol naming no chamber of `op` is an `ArgumentError`.
"""
function chamber_volume(op, pressure_symbol::Symbol, states::NamedTuple, p = nothing, ctx = nothing)
    served = _tied_chamber_symbols(op)
    pressure_symbol ∈ served || throw(
        ArgumentError(
            "The operator carries no tying facets for a chamber named `$pressure_symbol`; it serves " *
            "$(served). A chamber volume is the integral over that chamber's own declared facets.",
        ),
    )
    return FerriteOperators.evaluate_functional(
        op,
        ChamberVolumeFunctional(pressure_symbol),
        states,
        p,
        ctx,
    )
end
chamber_volume(op, pressure_symbol::Symbol, u::AbstractVector, p = nothing, ctx = nothing) =
    chamber_volume(op, pressure_symbol, (u = u,), p, ctx)
