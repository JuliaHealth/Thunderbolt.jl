"""
    EmptyBilinearIntegrator()
    EmptyLinearIntegrator()

The term of a subdomain on which a form has none, e.g. the mass on an interface. A multi-domain
integrator has a term for every subdomain of the `DofHandler`.
"""
struct EmptyBilinearIntegrator <: AbstractBilinearIntegrator end

@doc (@doc EmptyBilinearIntegrator)
struct EmptyLinearIntegrator <: AbstractLinearIntegrator end

setup_element_cache(::Union{EmptyBilinearIntegrator, EmptyLinearIntegrator}, ::SubDofHandler) =
    EmptyVolumetricElementCache()
