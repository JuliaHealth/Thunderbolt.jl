@doc raw"""
    FiberStretch(displacement_symbol, microstructure)

The fiber stretch $\lambda = ||\bm{F} \cdot \bm{f}_0||$ of the displacement field `displacement_symbol`
as source of an exchange in an [`ElectromechanicsModel`](@ref).
"""
struct FiberStretch{M}
    displacement_symbol::Symbol
    microstructure::M
end

"""
    ElectromechanicsModel(electrophysiology, mechanics, exchanges)

An electrophysiology model and a solid mechanics model, which exchange data through `exchanges`.

Each exchange is a pair `target => source`. The `target` is a [`DofFieldCoefficient`](@ref) which one
of the two models reads. Its values are overwritten with the `source` of the other model right before
the reading model is advanced in time. A source is either

  * `(name, state)` for the state `state` of the cell models behind the solution variable `name`, or
  * a [`FiberStretch`](@ref) of the mechanical model.

The two models may live on different meshes:

    semidiscretize(model, (ep_discretization, mechanics_discretization), (ep_mesh, mechanics_mesh))

The result is a split function with the electrophysiology as first and the mechanics as second
subproblem.
"""
struct ElectromechanicsModel{EP, M, EX}
    electrophysiology::EP
    mechanics::M
    exchanges::EX
end

struct FiberStretchSubdomainCache{SDH, CV, CVS, FC}
    sdh::SDH
    dofrange::UnitRange{Int}
    cv::CV
    cvs::CVS
    fiber_cache::FC
end

@doc raw"""
    FiberStretchTransfer(dh_from, displacement_symbol, microstructure, dh_to, field_name_to; qrc = QuadratureRuleCollection(2))

Transfer operator from the displacement field `displacement_symbol` on `dh_from` to the fiber stretch
$\lambda = ||\bm{F} \cdot \bm{f}_0||$ at the dof locations of the scalar field `field_name_to` on
`dh_to`, which may live on a different mesh. `microstructure` is a coefficient on the mesh of
`dh_from` whose values carry the fiber direction $\bm{f}_0$ as `f`.

The stretch is evaluated at the quadrature points of `qrc`, projected onto the nodes of the
displacement interpolation by a lumped $L^2$ projection and interpolated from there, which restricts
the displacement to first order interpolations.
"""
struct FiberStretchTransfer{SC, DH, IO <: NodalIntergridInterpolation} <: AbstractTransferOperator
    subdomain_caches::SC
    dh_stretch::DH
    stretch::Vector{Float64}
    weights::Vector{Float64}
    intergrid::IO
end

function FiberStretchTransfer(
    dh_from::DofHandler,
    displacement_symbol::Symbol,
    microstructure,
    dh_to::DofHandler,
    field_name_to::Symbol;
    qrc = QuadratureRuleCollection(2),
)
    dh_stretch = DofHandler(get_grid(dh_from))
    subdomain_caches = []
    for sdh in dh_from.subdofhandlers
        displacement_symbol ∈ sdh.field_names || continue
        ip = Ferrite.getfieldinterpolation(sdh, displacement_symbol)
        @assert Ferrite.getorder(ip) == 1 "FiberStretchTransfer requires a first order displacement interpolation."
        ip_geo = geometric_subdomain_interpolation(sdh)
        qr = getquadraturerule(qrc, sdh)
        add!(SubDofHandler(dh_stretch, sdh.cellset), :λ, ip.ip)
        push!(
            subdomain_caches,
            FiberStretchSubdomainCache(
                sdh,
                Ferrite.dof_range(sdh, displacement_symbol),
                CellValues(qr, ip, ip_geo),
                CellValues(qr, ip.ip, ip_geo),
                setup_coefficient_cache(microstructure, qr, sdh),
            ),
        )
    end
    close!(dh_stretch)
    return FiberStretchTransfer(
        Tuple(subdomain_caches),
        dh_stretch,
        zeros(ndofs(dh_stretch)),
        zeros(ndofs(dh_stretch)),
        NodalIntergridInterpolation(dh_stretch, dh_to, :λ, field_name_to),
    )
end

function _project_fiber_stretch!(stretch, weights, dh_stretch, u, cache::FiberStretchSubdomainCache)
    (; sdh, dofrange, cv, cvs, fiber_cache) = cache
    for cell in CellIterator(sdh)
        reinit!(cv, cell)
        reinit!(cvs, cell)
        uₑ = @view u[@view celldofs(cell)[dofrange]]
        dofs = celldofsview(dh_stretch, cellid(cell))
        for qp in QuadratureIterator(cv)
            ∇u = function_gradient(cv, qp, uₑ)
            f₀ = evaluate_coefficient(fiber_cache, cell, qp, NaN).f
            λ = norm((one(∇u) + ∇u) ⋅ f₀)
            dΩ = getdetJdV(cv, qp)
            for i = 1:getnbasefunctions(cvs)
                w = shape_value(cvs, qp, i) * dΩ
                stretch[dofs[i]] += w * λ
                weights[dofs[i]] += w
            end
        end
    end
    return nothing
end

function transfer!(λ_to::AbstractArray, operator::FiberStretchTransfer, u_from::AbstractArray)
    (; subdomain_caches, dh_stretch, stretch, weights, intergrid) = operator
    fill!(stretch, 0.0)
    fill!(weights, 0.0)
    for cache in subdomain_caches
        _project_fiber_stretch!(stretch, weights, dh_stretch, u_from, cache)
    end
    stretch ./= weights
    transfer!(λ_to, intergrid, stretch)
    return λ_to
end
