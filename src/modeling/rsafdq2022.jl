##########################################################################

"""
    compute_chamber_volume(f, u, setname, displacement_symbol) -> V³ᴰ

`∫_Γ V³ᴰ(u) dΓ` over a chamber surface of the quasi-static function `f`, evaluated without an operator.

This is the setup-time route: the lowering needs the reference volume while the model is being
semidiscretized, before any operator over the structural problem exists.
[`Thunderbolt.chamber_volume`](@ref) is the route for everything that has one — same integrand
([`Thunderbolt._chamber_volume_facet`](@ref)) and same facet quadrature rule, reduced over the
operator's own tying facets.
"""
function compute_chamber_volume(f::QuasiStaticFunction, u, setname, displacement_symbol::Symbol)
    (; dh, integrator) = f
    volume = 0.0
    for (sdhi, facets) in _chamber_facets_per_subdofhandler(dh, setname)
        sdh = dh.subdofhandlers[sdhi]
        qr = getquadraturerule(_chamber_facet_term(integrator, sdh, setname).fqrc, sdh)
        volume += _chamber_volume_contribution(sdh, qr, u, facets, displacement_symbol)
    end
    return volume
end

# The tying term of the chamber surface `setname` which acts on `sdh`.
function _chamber_facet_term(integrator, sdh, setname)
    for term in _terms_on(integrator, sdh)
        term isa FacetIntegrator{<:Pressure3D0DVolumeCoupler} || continue
        term.facet_model.chamber_surface_name == setname && return term
    end
    error(
        "The surface \"$setname\" has facets on the subdomain of cell $(first(sdh.cellset)), whose " *
        "model carries no `Pressure3D0DVolumeCoupler` for it.",
    )
end

_reference_chamber_volume(f::QuasiStaticFunction, setname, displacement_symbol) =
    compute_chamber_volume(f, zeros(ndofs(f.dh)), setname, displacement_symbol)

# A chamber surface is bounded by whatever subdomains touch it -- the ventricular wall and the
# valvular plate, hexahedra and wedges -- so the facets are grouped by the subdofhandler owning
# their cell. Resolving the owner is what keeps the interpolation the one that cell actually
# carries; the surface's own partition is by cell type, which does not determine the subdomain.
function _chamber_facets_per_subdofhandler(dh, setname)
    grouped = OrderedDict{Int, Vector{FacetIndex}}()
    for facetset in values(get_grid(dh).surface_subdomains[setname].data), facet in facetset
        sdhi = dh.cell_to_subdofhandler[facet[1]]
        sdhi == 0 && continue
        push!(get!(Vector{FacetIndex}, grouped, sdhi), facet)
    end
    return grouped
end

function _chamber_volume_contribution(sdh, qr, u, facets, displacement_symbol::Symbol)
    ip     = Ferrite.getfieldinterpolation(sdh, displacement_symbol)
    drange = dof_range(sdh, displacement_symbol)
    fv     = FacetValues(qr, ip, geometric_subdomain_interpolation(sdh))

    volume = 0.0
    for facet ∈ FacetIterator(sdh, facets)
        Ferrite.reinit!(fv, facet)
        ddofs = @view celldofs(facet)[drange]
        dₑ = @view u[ddofs]
        volume += _chamber_volume_facet(fv, getcoordinates(facet), dₑ)
    end
    return volume
end


##########################################################################

"""
    RSAFDQ2022Model(structural_model, circuit_model, coupler)

The 3D-0D model described by [RegSalAfrFedDedQar:2022:cem](@citet): a structural model and a lumped
circulatory model, tied through the chamber volumes and pressures `coupler` names.

`semidiscretize` lowers the model to one monolithic problem in which the chamber pressures and the
states of the circuit are algebraic variables of the structural problem, which may be quasi-static
or elastodynamic. Annotate it with [`RSAFDQ2022Split`](@ref) for the operator split of the
reference, or with [`RSAFDQ2022FlowConstrained`](@ref) to hold the rate of the chamber volumes as
well.
"""
struct RSAFDQ2022Model{
    SM#=<: QuasiStaticModel =#,
    CM <: AbstractLumpedCirculatoryModel,
    CT <: LumpedFluidSolidCoupler,
}
    structural_model::SM
    circuit_model::CM
    coupler::CT
end

"""
Annotation for the split described by [RegSalAfrFedDedQar:2022:cem](@citet).
"""
struct RSAFDQ2022Split{MODEL <: RSAFDQ2022Model}
    model::MODEL
end

"""
    RSAFDQ2022FlowConstrained(model)

Annotation for the monolithic problem which also holds the time derivative of the chamber volume
constraints: a second multiplier per chamber, named by [`Thunderbolt.flow_multiplier_symbol`](@ref),
whose row equates the rate of the 3D chamber volume with the one of the circuit. The multiplier
corrects the displacement of a step against its velocity and vanishes with the step size. This
needs an elastodynamic structural model.
"""
struct RSAFDQ2022FlowConstrained{MODEL <: RSAFDQ2022Model}
    model::MODEL
end

#################################################################################

"""
    _chamber_coupler_models(coupler, constrain_flow)

One [`Pressure3D0DVolumeCoupler`](@ref) per chamber, in `coupler.chamber_couplings` order, with a
flow multiplier each if `constrain_flow`.
"""
_chamber_coupler_models(coupler::LumpedFluidSolidCoupler, constrain_flow) = Tuple(
    Pressure3D0DVolumeCoupler(
        coupling.chamber_surface_setname,
        coupler.displacement_symbol,
        coupling.pressure_symbol_3D,
        constrain_flow ? flow_multiplier_symbol(coupling.pressure_symbol_3D) : nothing,
    ) for coupling in coupler.chamber_couplings
)

"""
    _with_chamber_couplers(structural_model, coupler)

The structural model with the chamber tying terms appended to its facet terms.

That is what makes the chamber pressures unknowns of the *model*: the terms reading them declare
them, and the discretization only has to put what the model declares into the `DofHandler`. They go
at the end, so the pressures are numbered in `coupler.chamber_couplings` order. Every subdomain model
carries the same terms -- the pressures are unknowns of the whole 3D system, not of one subdomain --
which is also what lets the domain split agree on one declaration.
"""
_with_chamber_couplers(model::QuasiStaticModel, coupler, constrain_flow = false) = QuasiStaticModel(
    model.displacement_symbol,
    model.material_model,
    (
        _facet_model_tuple(model.facet_models)...,
        _chamber_coupler_models(coupler, constrain_flow)...,
    ),
)

_with_chamber_couplers(model::ElastodynamicsModel, coupler, constrain_flow = false) =
    ElastodynamicsModel(
        model.displacement_symbol,
        model.velocity_symbol,
        model.material_model,
        (
            _facet_model_tuple(model.facet_models)...,
            _chamber_coupler_models(coupler, constrain_flow)...,
        ),
        model.ρ,
    )

_with_chamber_couplers(models::Dict{String}, coupler, constrain_flow = false) =
    Dict(name => _with_chamber_couplers(model, coupler, constrain_flow) for (name, model) in models)

semidiscretize(
    model::RSAFDQ2022Model,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
) = _semidiscretize_monolithic(model, discretization, mesh, false)

semidiscretize(
    annotated::RSAFDQ2022FlowConstrained,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
) = _semidiscretize_monolithic(annotated.model, discretization, mesh, true)

function _semidiscretize_monolithic(model::RSAFDQ2022Model, discretization, mesh, constrain_flow)
    (; structural_model, circuit_model, coupler) = model
    couplings = coupler.chamber_couplings
    @assert length(couplings) ≥ 1 "Provide at least one coupling for the semi-discretization of an RSAFDQ2022 model"
    @assert coupler.displacement_symbol == structural_displacement_symbol(structural_model) "Coupler is not compatible with structural model"
    @assert num_unknown_pressures(circuit_model) == length(couplings) "Number of chambers in structural model ($(length(couplings))) and circuit model ($(num_unknown_pressures(circuit_model))) differs."

    circulation = LumpedCirculationTerm(circuit_model, coupler; constrain_flow)
    f = _semidiscretize(
        _with_chamber_couplers(structural_model, coupler, constrain_flow),
        discretization,
        mesh,
        circulation,
    )
    constrain_flow &&
        !(f isa ElastodynamicsFunction) &&
        error(
            "`RSAFDQ2022FlowConstrained` corrects the displacement of a step against its velocity, " *
            "which a structural model without inertia does not have. Use an `ElastodynamicsModel`.",
        )
    # The circuit starts from the volume the undeformed mesh encloses.
    for (i, coupling) in enumerate(couplings)
        circulation.state_defaults[circulation.volume_states[i]] = _reference_chamber_volume(
            _quasistatic_function(f),
            coupling.chamber_surface_setname,
            coupler.displacement_symbol,
        )
    end
    return f
end

# The pressures of the 3D problem go into the circuit's own buffer, ordered by its input slots.
function _pressure_synchronizer(circuit_model, circuit_fun, couplings, pressure_indices)
    slots = [
        get_parameter_symbol_index(circuit_model, coupling.lumped_pressure_symbol) for
        coupling in couplings
    ]
    return ParameterSynchronizer(
        external_pressures(circuit_fun),
        pressure_indices[invperm(slots)],
        CopyTransfer(),
    )
end

# A ModelingToolkit circuit keeps its pressures in the parameter object of its integrator.
_pressure_synchronizer(
    circuit_model::MTKLumpedCicuitModel,
    circuit_fun,
    couplings,
    pressure_indices,
) = ParameterSynchronizer(
    ChildParameters([
        get_parameter_symbol_index(circuit_model, coupling.lumped_pressure_symbol) for
        coupling in couplings
    ]),
    pressure_indices,
    CopyTransfer(),
)

function semidiscretize(
    split::RSAFDQ2022Split,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    (; structural_model, circuit_model, coupler) = split.model
    couplings = coupler.chamber_couplings
    @assert length(couplings) ≥ 1 "Provide at least one coupling for the semi-discretization of an RSAFDQ2022 model"
    @assert coupler.displacement_symbol == structural_displacement_symbol(structural_model) "Coupler is not compatible with structural model"
    @assert num_unknown_pressures(circuit_model) == length(couplings) "Number of chambers in structural model ($(length(couplings))) and circuit model ($(num_unknown_pressures(circuit_model))) differs."

    # The chamber pressures are unknowns of the 3D problem, so they enter its `DofHandler` as
    # algebraic variables. Within the split the 0D chamber volumes are data of the 3D problem.
    volumes = zeros(length(couplings))
    structural_fun = _semidiscretize(
        _with_chamber_couplers(structural_model, coupler),
        discretization,
        mesh,
        PrescribedChamberVolumes([coupling.pressure_symbol_3D for coupling in couplings], volumes),
    )
    # The error estimate of the split is the one of the circuit's solver, which does not see an
    # internal variable evolving in the 3D problem.
    check_internal_variables_are_rate_free(_quasistatic_function(structural_fun))

    # The 3D problem and a hand-written circuit start from the volume the undeformed mesh encloses.
    # A ModelingToolkit circuit is not handed this volume.
    (; dh) = structural_fun
    for (i, coupling) in enumerate(couplings)
        volumes[i] = _reference_chamber_volume(
            _quasistatic_function(structural_fun),
            coupling.chamber_surface_setname,
            coupler.displacement_symbol,
        )
    end
    volume_states = [
        get_variable_symbol_index(circuit_model, coupling.lumped_volume_symbol) for
        coupling in couplings
    ]
    circuit_fun =
        _circuit_child(circuit_model, state_symbols(circuit_model)[volume_states] .=> volumes)

    n3D = solution_size(structural_fun)
    blocks = (1:n3D, n3D .+ (1:solution_size(circuit_model)))
    volume_indices = blocks[2][volume_states]
    pressure_indices =
        [blocks[1][only(algebraic_dofs(dh, coupling.pressure_symbol_3D))] for coupling in couplings]

    return GenericSplitFunction(
        (structural_fun, circuit_fun),
        blocks,
        (
            ParameterSynchronizer(volumes, volume_indices, CopyTransfer()),
            _pressure_synchronizer(circuit_model, circuit_fun, couplings, pressure_indices),
        ),
    )
end
