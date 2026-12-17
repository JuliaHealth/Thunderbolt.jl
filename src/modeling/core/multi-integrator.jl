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
