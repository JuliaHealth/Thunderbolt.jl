"""
    NonlinearIntegrator(volume_model, syms, qrc)

The cell term of a nonlinear form: `volume_model` over the unknowns `syms`, integrated with the
rules `qrc`.
"""
struct NonlinearIntegrator{
    VM,
    SYMS <: Base.AbstractVecOrTuple{Symbol},
    QRC <: QuadratureRuleCollection,
} <: AbstractCondensedNonlinearIntegrator
    volume_model::VM
    syms::SYMS
    qrc::QRC
end

setup_element_cache(i::NonlinearIntegrator, sdh::SubDofHandler) =
    setup_element_cache(i.volume_model, getquadraturerule(i.qrc, sdh), sdh)

"""
    FacetIntegrator(facet_model, fqrc)

One facet term of a nonlinear form, e.g. a weak boundary condition, integrated with the rules
`fqrc`. The facets it acts on and the dofs outside their cells it couples to are the ones
`facet_model` declares.
"""
struct FacetIntegrator{FM, FQRC <: FacetQuadratureRuleCollection} <: AbstractNonlinearIntegrator
    facet_model::FM
    fqrc::FQRC
end

setup_element_cache(::FacetIntegrator, ::SubDofHandler) = EmptyVolumetricElementCache()

FerriteOperators.facet_items(i::FacetIntegrator, sdh::SubDofHandler) =
    FerriteOperators.facet_items(i.facet_model, sdh)

FerriteOperators.facet_item_global_dofs(i::FacetIntegrator, sdh::SubDofHandler) =
    FerriteOperators.facet_item_global_dofs(i.facet_model, sdh)

FerriteOperators.setup_facet_item_cache(i::FacetIntegrator, sdh::SubDofHandler) =
    FerriteOperators.setup_facet_item_cache(i.facet_model, getquadraturerule(i.fqrc, sdh), sdh)

"""
    AbstractAlgebraicTerm

A term of a nonlinear form over the dofs which belong to no mesh entity. It declares its
`FerriteOperators.algebraic_items`.
"""
abstract type AbstractAlgebraicTerm <: AbstractNonlinearIntegrator end

setup_element_cache(::AbstractAlgebraicTerm, ::SubDofHandler) = EmptyVolumetricElementCache()

# The cell term of `model` with one facet term per facet model it carries.
_model_integrator(model, syms, qrc, fqrc) = NonlinearCompositeIntegrator(
    NonlinearIntegrator(model, syms, qrc),
    map(
        facet_model -> FacetIntegrator(facet_model, fqrc),
        _facet_model_tuple(model.facet_models),
    )...,
)

# `integrator` with the algebraic term beside it, which may be `nothing`.
_with_algebraic_term(integrator, ::Nothing) = integrator
_with_algebraic_term(integrator, term::AbstractAlgebraicTerm) =
    NonlinearCompositeIntegrator(integrator, term)

"""
    _terms(integrator)

The terms `integrator` is composed of, each paired with the name of the subdomain it is restricted
to, or with `nothing` if it acts on the whole grid.
"""
_terms(term::Union{NonlinearIntegrator, FacetIntegrator, AbstractAlgebraicTerm}, name = nothing) =
    Any[name=>term]
_terms(integrator::NonlinearCompositeIntegrator, name = nothing) =
    reduce(vcat, [_terms(sub, name) for sub in integrator.subintegrators])
_terms(integrator::NonlinearMultiDomainIntegrator, _ = nothing) =
    reduce(vcat, [_terms(sub, name) for (name, sub) in integrator.subintegrators])

# The terms of `integrator` which act on `sdh`.
_terms_on(
    term::Union{NonlinearIntegrator, FacetIntegrator, AbstractAlgebraicTerm},
    ::SubDofHandler,
) = Any[term]
_terms_on(integrator::NonlinearCompositeIntegrator, sdh::SubDofHandler) =
    reduce(vcat, [_terms_on(sub, sdh) for sub in integrator.subintegrators])
_terms_on(integrator::NonlinearMultiDomainIntegrator, sdh::SubDofHandler) =
    _terms_on(FerriteOperators.subintegrator_for_subdomain(integrator.subintegrators, sdh), sdh)

_cell_terms(integrator) =
    [name => term for (name, term) in _terms(integrator) if term isa NonlinearIntegrator]

_facet_terms(integrator) = [term for (_, term) in _terms(integrator) if term isa FacetIntegrator]

# `integrator` rebuilt with every cell term replaced by `f(term, name)`, `name` as in `_terms`.
_map_cell_terms(f, term::Union{FacetIntegrator, AbstractAlgebraicTerm}, name = nothing) = term
_map_cell_terms(f, term::NonlinearIntegrator, name = nothing) = f(term, name)
_map_cell_terms(f, integrator::NonlinearCompositeIntegrator, name = nothing) =
    NonlinearCompositeIntegrator(
        map(sub -> _map_cell_terms(f, sub, name), integrator.subintegrators),
    )
_map_cell_terms(f, integrator::NonlinearMultiDomainIntegrator, _ = nothing) =
    NonlinearMultiDomainIntegrator(
        Dict(name => _map_cell_terms(f, sub, name) for (name, sub) in integrator.subintegrators),
    )

# The term of `integrator` over the dofs which belong to no mesh entity, or `nothing`.
function _algebraic_term(integrator, dh)
    terms = FerriteOperators.algebraic_terms(integrator, dh)
    return isempty(terms) ? nothing : only(terms)
end
