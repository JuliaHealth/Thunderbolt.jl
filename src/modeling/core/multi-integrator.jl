"""
    _subintegrator_for_subdomain(subintegrators, sdh)

The subintegrator whose *volumetric* cellset contains the first cell of `sdh`, or `nothing` if no
declared name claims the subdomain. Every routing hook resolves its subdomain through this lookup,
so the element cache, the facet item cache and the declaration hooks always reach the same verdict.
"""
function _subintegrator_for_subdomain(subintegrators::Dict{<: String}, sdh::SubDofHandler)
    grid = get_grid(sdh.dh)
    for (name, subintegrator) in subintegrators
        cellset = getcellset(grid, name)
        if first(sdh.cellset) ∈ cellset
            return subintegrator
        end
    end
    return nothing
end

struct NonlinearMultiDomainIntegrator2{AM} <: AbstractCondensedNonlinearIntegrator
    subintegrators::Dict{<: String, <: AbstractNonlinearIntegrator}
    # An algebraic term spans the whole `DofHandler`, so the router owns it and no subdomain does.
    algebraic_model::AM
    function NonlinearMultiDomainIntegrator2(subintegrators, algebraic_model)
        for (name, subintegrator) in subintegrators
            subintegrator.algebraic_model === nothing || error(
                "The integrator of subdomain \"$name\" carries an algebraic term. Hand it to the " *
                "multi-domain integrator instead.",
            )
        end
        return new{typeof(algebraic_model)}(subintegrators, algebraic_model)
    end
end

NonlinearMultiDomainIntegrator2(subintegrators) =
    NonlinearMultiDomainIntegrator2(subintegrators, nothing)

function FerriteOperators.setup_element_cache(
    integrator::NonlinearMultiDomainIntegrator2,
    sdh::SubDofHandler,
)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return EmptyVolumetricElementCache()
    return setup_element_cache(subintegrator, sdh)
end

# The declaration hooks route on the same claim as the caches: a subdomain's global dofs -- one
# declaration per item family -- and its facet items are the ones its subintegrator declares. Without
# these forwards a routed operator silently falls back to the framework defaults and drops the
# declarations.
function FerriteOperators.global_dofs(
    integrator::NonlinearMultiDomainIntegrator2,
    sdh::SubDofHandler,
)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return ()
    return FerriteOperators.global_dofs(subintegrator, sdh)
end

function FerriteOperators.facet_item_global_dofs(
    integrator::NonlinearMultiDomainIntegrator2,
    sdh::SubDofHandler,
)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return ()
    return FerriteOperators.facet_item_global_dofs(subintegrator, sdh)
end

function FerriteOperators.facet_items(
    integrator::NonlinearMultiDomainIntegrator2,
    sdh::SubDofHandler,
)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return ()
    return FerriteOperators.facet_items(subintegrator, sdh)
end

function FerriteOperators.setup_facet_item_cache(
    integrator::NonlinearMultiDomainIntegrator2,
    sdh::SubDofHandler,
)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return EmptySurfaceElementCache()
    return FerriteOperators.setup_facet_item_cache(subintegrator, sdh)
end

_facet_quadrature_rule(integrator::NonlinearMultiDomainIntegrator2, sdh::SubDofHandler) =
    _facet_quadrature_rule(_subintegrator_for_subdomain(integrator.subintegrators, sdh), sdh)

# Subdomains sharing a surface carry the same facet term, which declares its couplings once.
_coupling_terms(integrator::NonlinearMultiDomainIntegrator2) = unique(
    Any[
        (term for subintegrator in values(integrator.subintegrators) for
         term in _coupling_terms(subintegrator))...,
        integrator.algebraic_model,
    ],
)

FerriteOperators.algebraic_items(integrator::NonlinearMultiDomainIntegrator2, dh::DofHandler) =
    _algebraic_items(integrator.algebraic_model, dh)

FerriteOperators.setup_algebraic_cache(
    integrator::NonlinearMultiDomainIntegrator2,
    dh::DofHandler,
) = FerriteOperators.setup_algebraic_cache(integrator.algebraic_model, dh)

struct BilinearMultiIntegrator <: AbstractBilinearIntegrator
    subintegrators::Dict{<: String, <: AbstractBilinearIntegrator}
end

function FerriteOperators.setup_element_cache(
    integrator::BilinearMultiIntegrator,
    sdh::SubDofHandler,
)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return EmptyVolumetricElementCache()
    return setup_element_cache(subintegrator, sdh)
end

struct LinearMultiIntegrator <: AbstractLinearIntegrator
    subintegrators::Dict{<: String, <: AbstractLinearIntegrator}
end

function FerriteOperators.setup_element_cache(integrator::LinearMultiIntegrator, sdh::SubDofHandler)
    subintegrator = _subintegrator_for_subdomain(integrator.subintegrators, sdh)
    subintegrator === nothing && return EmptyVolumetricElementCache()
    return setup_element_cache(subintegrator, sdh)
end
