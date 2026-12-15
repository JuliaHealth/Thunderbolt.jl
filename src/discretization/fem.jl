# The general FEM semidiscretize algorithm should be like this
#
# for each subdomain+model pair
#     for each weak form
#         for each field in the weak form
#             register field in dof handler
#         query quadrature rule from discretization or compute from weak form order
#         for each internal variable
#             register internal variables at the quadrature points
#         register integrator
# return function type matching the integrator list

# How a `FiniteElementDiscretization` builds every mass term it hands to a semidiscretization.
abstract type AbstractMassTreatment end

"""
    ConsistentMass()

Assemble `∫ρ u v` through the field's quadrature rule, or through `qrcs[:mass]` where given. The
implicit solvers combine the mass with the stiffness on one sparsity pattern and take this only.
"""
struct ConsistentMass <: AbstractMassTreatment end

"""
    LumpedMass()

Row-sum lump the consistent element mass (`FerriteOperators.RowSumLumped`), so the assembled mass
is a `Diagonal`: what an explicit integrator ([`EMRKC`](@ref)) needs on a continuous space.
"""
struct LumpedMass <: AbstractMassTreatment end

"""
    CollocatedMass()

The spectral-element mass ([`CollocatedMassIntegrator`](@ref)): diagonal by construction over the
interpolation's own nodes, so it fixes the rule itself and refuses a `qrcs[:mass]` entry. Serves
an explicit integrator like [`LumpedMass`](@ref).
"""
struct CollocatedMass <: AbstractMassTreatment end

"""
Descriptor for a finite element discretization of a part of a PDE over some subdomain.

!!! note
    The current implementation is restricted to Bubnov-Galerkin methods. Petrov-Galerkin support will come in the future.
"""
struct FiniteElementDiscretization
    """
    """
    interpolations::Dict{Symbol}
    """
    """
    dbcs::Vector{Dirichlet} # TODO descriptor instead of Dirichlet. This allows us to distinguish different cases.
    """
    Each model comes with a set of symbols identifying the weak forms.
    These fields map user-provided quadrature rules.
    """
    qrcs::Dict{Symbol}
    fqrcs::Dict{Symbol}
    """
    This field might be removed in future updates.
    """
    assembly_strategy::AbstractAssemblyStrategy
    """
    How every mass term is built: [`ConsistentMass`](@ref) (the default), [`LumpedMass`](@ref) or
    [`CollocatedMass`](@ref).
    """
    mass_treatment::AbstractMassTreatment
    function FiniteElementDiscretization(
        ips::Dict{Symbol};
        dbcs::Vector{Dirichlet} = Dirichlet[],
        qrcs::Dict{Symbol} = Dict{Symbol, Any}(),
        fqrcs::Dict{Symbol} = Dict{Symbol, Any}(),
        assembly_strategy = default_strategy(),
        mass::AbstractMassTreatment = ConsistentMass(),
    )
        new(ips, dbcs, qrcs, fqrcs, assembly_strategy, mass)
    end
end

_mass_quadrature(disc::FiniteElementDiscretization, sym::Symbol) =
    haskey(disc.qrcs, :mass) ? disc.qrcs[:mass] : _get_quadrature_from_discretization(disc, sym)

# The mass term of the field `sym` with density `ρ`, in the treatment the discretization elects.
_mass_integrator(disc::FiniteElementDiscretization, ρ, sym::Symbol) =
    _mass_integrator(disc.mass_treatment, disc, ρ, sym)
_mass_integrator(::ConsistentMass, disc, ρ, sym) =
    BilinearMassIntegrator(ρ, _mass_quadrature(disc, sym), sym)
_mass_integrator(::LumpedMass, disc, ρ, sym) =
    FerriteOperators.RowSumLumped(BilinearMassIntegrator(ρ, _mass_quadrature(disc, sym), sym))
function _mass_integrator(::CollocatedMass, disc, ρ, sym)
    haskey(disc.qrcs, :mass) && error(
        "`CollocatedMass()` integrates the mass over the interpolation's own nodes and admits no " *
        "`:mass` quadrature rule. Remove `qrcs[:mass]`, or elect `ConsistentMass()`/`LumpedMass()`.",
    )
    return CollocatedMassIntegrator(ρ, _get_interpolation_from_discretization(disc, sym), sym)
end

_extract_ipc(ipc::InterpolationCollection) = ipc
_extract_ipc(p::Pair{<:InterpolationCollection, <:QuadratureRuleCollection}) = first(p)

function _extract_qrc(ipc::InterpolationCollection)
    ansatzorder = getorder(ipc)
    return QuadratureRuleCollection(max(2ansatzorder-1, 2))
end
_extract_qrc(p::Pair{<:InterpolationCollection, <:QuadratureRuleCollection}) = last(p)

# Internal utility with proper error message
function _get_interpolation_from_discretization(disc::FiniteElementDiscretization, sym::Symbol)
    if !haskey(disc.interpolations, sym)
        error(
            "Finite element discretization does not have an interpolation for $sym. Available symbols: $(collect(keys(disc.interpolations))).",
        )
    end
    return _extract_ipc(disc.interpolations[sym])
end
function _get_quadrature_from_discretization(disc::FiniteElementDiscretization, sym::Symbol)
    # Step 1: Try to query from qrcs discretization table
    if haskey(disc.qrcs, sym)
        return disc.qrcs[sym]
    end
    # Step 2: Deduce from interpolation order
    if haskey(disc.interpolations, sym)
        return _extract_qrc(disc.interpolations[sym])
    end
    error(
        "Finite element discretization does not have an interpolation or quadrature rule for $sym. Available symbols: $(collect(keys(disc.interpolations))) and $(collect(keys(disc.qrcs))).",
    )
end
function _get_facet_quadrature_from_discretization(disc::FiniteElementDiscretization, sym::Symbol)
    # Step 1: Try to query from qrcs discretization table
    if haskey(disc.fqrcs, sym)
        return disc.fqrcs[sym]
    end
    # Step 2: Deduce from interpolation order. A facet rule at the interpolation order
    # under-integrates boundary functionals (e.g. a closed-surface chamber volume was off
    # by 0.7-2.1% at order 1, exact at order 2), so mirror the volumetric `_extract_qrc` formula.
    if haskey(disc.interpolations, sym)
        intorder = getorder(_extract_ipc(disc.interpolations[sym]))
        return FacetQuadratureRuleCollection(max(2intorder - 1, 2))
    end
    error(
        "Finite element discretization does not have an interpolation or facet quadrature rule for $sym. Available symbols: $(collect(keys(disc.interpolations))) and $(collect(keys(disc.fqrcs))).",
    )
end

"""
    _approximation_descriptors(disc::FiniteElementDiscretization, model)

Gather the [`ApproximationDescriptor`](@ref)s for all field variables of `model`.

All fields of one model on one subdomain must be registered in a *single* `add_subdomain!` call,
because every call constructs a fresh `SubDofHandler`. Registering them one by one would yield one
single-field `SubDofHandler` per field over the same cellset instead of one handler carrying all
fields.
"""
function _approximation_descriptors(disc::FiniteElementDiscretization, model)
    return [
        ApproximationDescriptor(sym, _get_interpolation_from_discretization(disc, sym)) for
        sym in get_field_variable_names(model)
    ]
end

"""
    _subdomain_cellids(mesh, name)

All cell ids of the volumetric subdomain `name`, flattened over the per-celltype split.
"""
function _subdomain_cellids(mesh, name)
    haskey(mesh.volumetric_subdomains, name) || error(
        "Volumetric subdomain $name not found on mesh. Available subdomains: $(collect(keys(mesh.volumetric_subdomains))).",
    )
    return Set(idx.idx for (_, cellset) in mesh.volumetric_subdomains[name].data for idx in cellset)
end

"""
    _add_dirichlet_conditions!(ch, dbcs)

Add all Dirichlet conditions to `ch`, re-raising Ferrite's binding failure with the information
needed to diagnose it: which fields and how much of the mesh the dof handler actually covers. The
usual cause is a condition whose set reaches into cells that carry no model, and hence no dofs.
"""
function _add_dirichlet_conditions!(ch::ConstraintHandler, dbcs)
    dh = ch.dh
    for (i, dbc) ∈ enumerate(dbcs)
        try
            Ferrite.add!(ch, dbc)
        catch e
            e isa ErrorException || rethrow()
            ncovered = sum(length(sdh.cellset) for sdh in dh.subdofhandlers; init = 0)
            error(
                "Failed to add Dirichlet condition $i on field :$(dbc.field_name) - $(e.msg)\n" *
                "The dof handler carries fields $(dh.field_names) on $ncovered of " *
                "$(getncells(get_grid(dh))) cells. If the condition reaches cells outside the " *
                "subdomains carrying a model, those cells have no dofs to constrain.",
            )
        end
    end
    return ch
end

"""
    _check_model_subdomains_disjoint(mesh, names)

Ferrite associates each cell with at most one `SubDofHandler`, so the subdomains carrying models
must not overlap. Overlapping *cellsets* on the mesh are fine - only the subset used by the models
is constrained. Errors with the offending pair and the size of the overlap.
"""
function _check_model_subdomains_disjoint(mesh, names)
    cellids = Dict(name => _subdomain_cellids(mesh, name) for name in names)
    for (i, name1) in enumerate(names), name2 in Iterators.drop(names, i)
        overlap = intersect(cellids[name1], cellids[name2])
        isempty(overlap) || error(
            "Subdomains \"$name1\" and \"$name2\" both carry a model but share $(length(overlap)) cells " *
            "(e.g. cell $(first(sort(collect(overlap))))). Ferrite associates every cell with at most one " *
            "SubDofHandler, so subdomains carrying models must be pairwise disjoint.",
        )
    end
    return nothing
end

function semidiscretize(
    model::TransientDiffusionModel,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    @assert length(discretization.dbcs) == 0 "Dirichlet conditions not supported yet for TransientDiffusionProblem"

    sym = model.solution_variable_symbol
    ipc = _get_interpolation_from_discretization(discretization, sym)
    qrc = _get_quadrature_from_discretization(discretization, sym)
    dh = DofHandler(mesh)
    add_subdomain!(dh, single_subdomain_or_error(mesh), [ApproximationDescriptor(sym, ipc)])
    close!(dh)

    T = get_coordinate_eltype(get_grid(dh))
    return AffineODEFunction(
        _mass_integrator(discretization, ConstantCoefficient(T(1.0)), sym),
        BilinearDiffusionIntegrator(model.κ, qrc, sym),
        LinearIntegrator(model.source, qrc),
        dh,
        discretization.assembly_strategy,
    )
end

function register_affine_ode_integrators!(
    mass_integrators,
    rhs_integrators,
    linear_integrators,
    dh,
    name,
    discretization::FiniteElementDiscretization,
    model::TransientDiffusionModel,
)
    sym = model.solution_variable_symbol
    ipc = _get_interpolation_from_discretization(discretization, sym)
    add_subdomain!(dh, name, [ApproximationDescriptor(sym, ipc)])

    T = get_coordinate_eltype(get_grid(dh))

    qrc = _get_quadrature_from_discretization(discretization, sym)
    mass_integrators[name] = _mass_integrator(discretization, ConstantCoefficient(T(1.0)), sym)
    rhs_integrators[name] = BilinearDiffusionIntegrator(model.κ, qrc, sym)
    linear_integrators[name] = LinearIntegrator(model.source, qrc)
end

function register_affine_ode_integrators!(
    mass_integrators,
    rhs_integrators,
    linear_integrators,
    dh,
    name,
    discretization::FiniteElementDiscretization,
    model::InterfaceDiffusionModel,
)
    sym = model.solution_variable_symbol
    ipc =
        _get_interpolation_from_discretization(discretization, model.interface_interpolation_symbol)
    add_subdomain!(dh, name, [ApproximationDescriptor(sym, ipc)])

    T = get_coordinate_eltype(get_grid(dh))

    qrc = _get_quadrature_from_discretization(discretization, sym)
    rhs_integrators[name] =
        BilinearInterfaceDiffusionIntegrator(model.G, qrc, sym, model.solution_variable_symbol)
end

function semidiscretize(
    models::Dict{String, <:Union{<:TransientDiffusionModel, <:InterfaceDiffusionModel}},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    @assert length(discretization.dbcs) == 0 "Dirichlet conditions not supported yet for transient diffusion models"

    _check_model_subdomains_disjoint(mesh, collect(keys(models)))

    dh = DofHandler(mesh)

    # 3 weak forms
    rhs_integrators    = Dict{String, AbstractBilinearIntegrator}()
    mass_integrators   = Dict{String, AbstractBilinearIntegrator}()
    linear_integrators = Dict{String, AbstractLinearIntegrator}()

    for (name, model) in models
        if typeof(model) <: TransientDiffusionModel
            register_affine_ode_integrators!(
                mass_integrators,
                rhs_integrators,
                linear_integrators,
                dh,
                name,
                discretization,
                model,
            )
        end
    end
    # We register the interfaces in a separate step, so they do not interfere with the dof distribution
    for (name, model) in models
        if typeof(model) <: InterfaceDiffusionModel
            register_affine_ode_integrators!(
                mass_integrators,
                rhs_integrators,
                linear_integrators,
                dh,
                name,
                discretization,
                model,
            )
        end
    end

    close!(dh)

    return AffineODEFunction(
        BilinearMultiIntegrator(mass_integrators),
        BilinearMultiIntegrator(rhs_integrators),
        LinearMultiIntegrator(linear_integrators),
        dh,
        discretization.assembly_strategy,
    )
end

function semidiscretize(
    model::SteadyDiffusionModel,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    sym = model.solution_variable_symbol
    ipc = _get_interpolation_from_discretization(discretization, sym)
    qrc = _get_quadrature_from_discretization(discretization, sym)
    dh = DofHandler(mesh)
    add_subdomain!(dh, single_subdomain_or_error(mesh), [ApproximationDescriptor(sym, ipc)])
    close!(dh)

    ch = ConstraintHandler(dh)
    _add_dirichlet_conditions!(ch, discretization.dbcs)
    close!(ch)

    return AffineSteadyStateFunction(
        BilinearDiffusionIntegrator(model.κ, qrc, sym),
        LinearIntegrator(model.source, qrc),
        dh,
        ch,
        discretization.assembly_strategy,
    )
end

function semidiscretize(
    models::Dict{String, <:SteadyDiffusionModel},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    _check_model_subdomains_disjoint(mesh, collect(keys(models)))

    dh = DofHandler(mesh)

    rhs_integrators    = Dict{String, AbstractBilinearIntegrator}()
    linear_integrators = Dict{String, AbstractLinearIntegrator}()

    for (name, model) in models
        sym = model.solution_variable_symbol
        ipc = _get_interpolation_from_discretization(discretization, sym)
        add_subdomain!(dh, name, [ApproximationDescriptor(sym, ipc)])

        qrc                      = _get_quadrature_from_discretization(discretization, sym)
        rhs_integrators[name]    = BilinearDiffusionIntegrator(model.κ, qrc, sym)
        linear_integrators[name] = LinearIntegrator(model.source, qrc)
    end

    close!(dh)

    ch = ConstraintHandler(dh)
    _add_dirichlet_conditions!(ch, discretization.dbcs)
    close!(ch)

    return AffineSteadyStateFunction(
        BilinearMultiIntegrator(rhs_integrators),
        LinearMultiIntegrator(linear_integrators),
        dh,
        ch,
        discretization.assembly_strategy,
    )
end

# The cell model's `x`, one value per state point. The state points are the dof locations of the
# transmembrane potential field, so this is `evaluate_coefficient_at_dof_locations` restricted to the
# subdomain -- which also keeps it off any interface `SubDofHandler`, whose interpolation has no
# reference coordinates to evaluate at. `dofs` selects the state points of the subdomain.
function _cell_coordinates(model, dh, φsym; cellset = nothing, dofs = nothing)
    cs = reaction_coordinate_system(model)
    return cs === nothing ? nothing : _cell_input(cs, dh, φsym, cellset, dofs)
end

function _cell_input(coefficient, dh, φsym, cellset, dofs)
    values = evaluate_coefficient_at_dof_locations(coefficient, dh, φsym; cellset)
    return dofs === nothing ? values : view(values, dofs)
end

_cell_input(coefficients::NamedTuple, dh, φsym, cellset, dofs) =
    PointData(map(c -> _cell_input(c, dh, φsym, cellset, dofs), coefficients))

# Not evaluated but aliased, so that the cell sees the current values of the coefficient.
function _cell_input(coefficient::DofFieldCoefficient, dh, φsym, cellset, dofs)
    get_grid(coefficient.dh) === get_grid(dh) ||
        error("A DofFieldCoefficient handed to a cell model has to live on the mesh of the model.")
    field_name = only(Ferrite.getfieldnames(coefficient.dh))
    coefficient_dofs = zeros(Int, ndofs(dh))
    for sdh in dh.subdofhandlers
        φsym ∈ sdh.field_names || continue
        cellset === nothing || first(sdh.cellset) ∈ cellset || continue
        coefficient_sdh =
            coefficient.dh.subdofhandlers[coefficient.dh.cell_to_subdofhandler[first(sdh.cellset)]]
        Ferrite.getfieldinterpolation(sdh, φsym) ==
        Ferrite.getfieldinterpolation(coefficient_sdh, field_name) || error(
            "A DofFieldCoefficient handed to a cell model needs the interpolation of $(repr(φsym)).",
        )
        dofrange = Ferrite.dof_range(sdh, φsym)
        for cell in CellIterator(sdh)
            coefficient_dofs[@view celldofs(cell)[dofrange]] .=
                celldofsview(coefficient.dh, cellid(cell))
        end
    end
    dofs === nothing || (coefficient_dofs = coefficient_dofs[dofs])
    return view(coefficient.values, _contiguous_if_possible(coefficient_dofs))
end

"""
    _contiguous_if_possible(dofs)

The same index set, as a `UnitRange` where the values allow it.

A split's index sets are what `OrdinaryDiffEqOperatorSplitting` addresses the outer solution vector
with, once per child per step. Over a `UnitRange` that is a contiguous view; over a `Vector{Int}` it
is a gather, which on an accelerator additionally uploads the index vector on every access. Which
one a set is, is a property of its values -- typically contiguous for a single domain state block,
typically strided for the multi-domain sets built further below, in general neither guaranteed --
so it is read off, applied at both sites, rather than assumed.
"""
function _contiguous_if_possible(dofs::Vector{Int})
    isempty(dofs) && return dofs
    contiguous = first(dofs):last(dofs)
    return dofs == contiguous ? contiguous : dofs
end

function semidiscretize(
    split::ReactionDiffusionSplit{<:MonodomainModel},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    epmodel = split.model
    φsym = reaction_solution_symbol(epmodel)

    heatfun = semidiscretize(semidiscretize_map_diffusion_part(epmodel), discretization, mesh)

    dh = heatfun.dh
    ndofsφ = ndofs(dh)
    # TODO we need some information about the discretization of this one, e.g. dofs a nodes vs dofs at quadrature points
    # TODO we should call semidiscretize here too - This is a placeholder for the nodal discretization
    ion = reaction_model(epmodel)
    nstates_per_point = num_states(ion)
    odefun = PointwiseODEFunction(
        # TODO epmodel.Cₘ(x)
        ion,
        _cell_coordinates(epmodel, dh, φsym),
        1:(nstates_per_point*ndofsφ),
        reaction_state_symbol(epmodel),
        StateBlockedLayout(),
    )
    # The transmembrane potential occupies one stretch of the state block, but which one depends on where
    # the cell model keeps it -- not on an assumption that it comes first. Asking the point set the
    # descriptor layer publishes is what keeps this index set and `solution_indices(f, φsym)` identical by
    # construction rather than by a test noticing afterwards.
    φpoints = solution_variable(odefun, reaction_state_symbol(epmodel)).points
    φidx = transmembranepotential_index(ion)
    heat_dofrange = _contiguous_if_possible([state_range(φpoints, j)[φidx] for j = 1:ndofsφ])
    ode_dofrange = 1:(nstates_per_point*ndofsφ)
    #
    semidiscrete_ode = GenericSplitFunction(
        (heatfun, odefun),
        (heat_dofrange, ode_dofrange),
        # No transfer operators needed, because the the solutions variables overlap with the subproblems perfectly
    )

    return semidiscrete_ode
end

function semidiscretize_map_diffusion_part(epmodel::MonodomainModel)
    return TransientDiffusionModel(
        ConductivityToDiffusivityCoefficient(epmodel.κ, epmodel.Cₘ, epmodel.χ),
        epmodel.stim,
        epmodel.transmembrane_solution_symbol,
    )
end

function semidiscretize_map_diffusion_part(model::InterfaceDiffusionModel)
    return model
end

function semidiscretize(
    split::ReactionDiffusionSplit{Dict{String, Any}},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    models = narrow_dict_types(split.model)
    semidiscretize(ReactionDiffusionSplit(models), discretization, mesh)
end

function semidiscretize(
    split::ReactionDiffusionSplit{
        <:Dict{String, <: Union{<:AbstractEPModel, <:InterfaceDiffusionModel}},
    },
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
)
    epmodels = split.model

    heat_models =
        Dict(name => semidiscretize_map_diffusion_part(epmodel) for (name, epmodel) in epmodels)

    heatfun = semidiscretize(heat_models, discretization, mesh)

    dh = heatfun.dh
    ndofsφ = ndofs(dh)

    # TODO we need some information about the discretization of this one, e.g. dofs a nodes vs dofs at quadrature points
    # TODO we should call semidiscretize here too - This is a placeholder for the nodal discretization
    inner_functions = PointwiseODEFunction[]
    offset = 0
    # Only bulk models own a block of the solution vector; coupling models attach to fields that
    # bulk models introduced and are handled entirely by the heat function.
    bulk_models = filter(nm -> !is_coupling_model(last(nm)), epmodels)
    for (name, model) in epmodels
        if is_coupling_model(model) && has_pointwise_reaction_part(model)
            error(
                "Coupling model on \"$name\" ($(typeof(model))) carries a pointwise reaction part, " *
                "which is not supported yet: a coupling model does not own a block of the solution " *
                "vector, so its reaction state has nowhere to live.",
            )
        end
    end

    epmodel_symbols = Set(
        reaction_solution_symbol(model) for
        model in values(bulk_models) if has_pointwise_reaction_part(model)
    )
    @assert length(epmodel_symbols) == 1 "All EP models in a domain split must share the same transmembrane potential symbol, got $(epmodel_symbols)."
    φsym = first(epmodel_symbols)
    # `heat_dofrange` is indexed by *dof of the heat problem*, because `view(u, heat_dofrange)` is what the
    # heat sub-integrator solves on: entry `j` has to be dof `j` of `dh`. Scattering into a preallocated
    # map rather than appending per subdomain is what guarantees that, independently of the order the
    # subdomain dictionary happens to iterate in.
    heat_dofrange = zeros(Int, ndofs(dh))
    for (name, model) in bulk_models
        # Bulk models without a reaction part need no ODE block
        has_pointwise_reaction_part(model) || continue
        ion = reaction_model(model)
        # Extract dofs associated with subdomain
        subdofs = collect_dofs_on_subdomain(dh, mesh, name)
        # Compute range for states
        mindof, maxdof = extrema(subdofs)
        @assert length(mindof:maxdof) == length(subdofs) "$(mindof:maxdof) does not match length(subdofs)=$(length(subdofs)) => Subdomain is not isolated. "
        nstates = num_states(ion)
        npoints = length(subdofs)
        # The state vector is packed subdomain by subdomain in iteration order, *not* by
        # global dof index, because the number of states per point varies between subdomains.
        # Hence the range is derived from the running offset.
        substates = (offset+1):(offset+nstates*npoints)
        @debug "Mapping state range on $name to $substates from $(mindof:maxdof)"

        xsub = _cell_coordinates(
            model,
            dh,
            φsym;
            cellset = getcellset(mesh, name),
            dofs = mindof:maxdof,
        )

        # Create ode function for subdomain. Children of a `PointwiseMultiODEFunction` are point
        # blocked, and now say so themselves rather than leaving the parent to assume it.
        push!(
            inner_functions,
            PointwiseODEFunction(
                ion,
                xsub,
                substates,
                reaction_state_symbol(model),
                PointBlockedLayout(),
            ),
        )

        # Map heat dofs by indexing the very block the descriptor layer publishes, so the split's
        # index set and `solution_indices(f, φsym)` cannot drift apart.
        block = StateBlock(offset, npoints, nstates, PointBlockedLayout())
        φidx = transmembranepotential_index(ion)
        for (k, dof) in enumerate(subdofs)
            heat_dofrange[dof] = state_range(block, k)[φidx]
        end

        # Update total number of dofs in split
        offset += npoints*nstates
    end
    any(iszero, heat_dofrange) && error(
        "The transmembrane potential field carries dofs that no bulk model claims, so the heat problem " *
        "would read uninitialised state. Every dof of $(repr(φsym)) has to lie on a subdomain with a " *
        "pointwise reaction part.",
    )
    # Coordinates live on the individual children, which is where the solver caches read them.
    ionicfun = PointwiseMultiODEFunction(inner_functions, nothing)
    ionic_dofrange = 1:offset

    # NOTE: these two index sets deliberately *overlap* - `heat_dofrange` picks the transmembrane
    # potential entries out of the ionic state vector. Operator splitting splits the operator, not
    # the unknowns, so this is not a partition of the solution vector.
    semidiscrete_ode = GenericSplitFunction(
        (heatfun, ionicfun),
        (_contiguous_if_possible(heat_dofrange), ionic_dofrange),
        # No transfer operators needed, because the the solutions variables overlap with the subproblems perfectly
    )

    return semidiscrete_ode
end

function semidiscretize(
    model::ElectromechanicsModel{<:ReactionDiffusionSplit{<:MonodomainModel}},
    discretizations::NTuple{2, FiniteElementDiscretization},
    meshes::NTuple{2, AbstractGrid},
)
    epfun = semidiscretize(model.electrophysiology, discretizations[1], meshes[1])
    mechfun = semidiscretize(model.mechanics, discretizations[2], meshes[2])
    functions = (epfun, mechfun)
    ep_block = 1:solution_size(epfun)
    blocks = (ep_block, last(ep_block) .+ (1:solution_size(mechfun)))
    φsym = reaction_solution_symbol(model.electrophysiology.model)

    exchanges = [
        _exchange_synchronizer(target, source, functions, blocks, φsym) for
        (target, source) in model.exchanges
    ]
    synchronizers = ntuple(2) do subproblem
        syncs = Tuple(sync for (reader, sync) in exchanges if reader == subproblem)
        isempty(syncs) ? OS.NoExternalSynchronization() : syncs
    end
    return GenericSplitFunction(functions, blocks, synchronizers)
end

# The subproblem reading `target`, paired with the synchronizer filling it. The cell models live at
# the dofs of the transmembrane potential, which is why this field is the source of a cell state.
function _exchange_synchronizer(
    target::DofFieldCoefficient,
    (name, state)::Tuple{Symbol, Symbol},
    (epfun, mechfun),
    (ep_block, mech_block),
    φsym,
)
    operator = NodalIntergridInterpolation(
        solution_variable(epfun, φsym).dh,
        target.dh,
        φsym,
        only(Ferrite.getfieldnames(target.dh)),
    )
    indices = ep_block[solution_indices(epfun, name, state)]
    return 2 => ParameterSynchronizer(target.values, indices, operator)
end

function _exchange_synchronizer(
    target::DofFieldCoefficient,
    source::FiberStretch,
    (epfun, mechfun),
    (ep_block, mech_block),
    φsym,
)
    operator = FiberStretchTransfer(
        mechfun.dh,
        source.displacement_symbol,
        source.microstructure,
        target.dh,
        only(Ferrite.getfieldnames(target.dh)),
    )
    indices = mech_block[fe_dof_range(mechfun)]
    return 1 => ParameterSynchronizer(target.values, indices, operator)
end

"""
    _setup_internal_variable_handler(integrator, dh)

Build the [`InternalVariableHandler`](@ref) for `integrator` using `FerriteOperators`, rather than
laying the condensed unknowns out by hand.

`FerriteOperators` normally does this inside `setup_subdomain_caches`, i.e. at operator setup - but
`solution_size` has to be known already at `semidiscretize` time in order to size the initial
solution vector, so it is built eagerly here. The element caches are constructed once more later
during operator setup; that is setup-only cost.
"""
function _setup_internal_variable_handler(integrator, dh)
    element_caches = [setup_element_cache(integrator, sdh) for sdh in dh.subdofhandlers]
    return setup_internal_variable_handler(integrator, element_caches, nothing, dh)
end

"""
    _rebase_internal_variable_handler(lvh, from_dh, to_dh)

The same condensed layout, re-expressed against a solution vector whose finite element block is
`to_dh`'s rather than `from_dh`'s.

How many unknowns a cell condenses is a property of its material, so it does not change when a second
field is added next to the displacement -- only where the block starts does. Rebuilding the handler
from the element caches instead would require setting them up against a multi-field `SubDofHandler`,
which the element layer does not support and does not need to.
"""
function _rebase_internal_variable_handler(
    lvh::InternalVariableHandler,
    from_dh::Ferrite.AbstractDofHandler,
    to_dh::Ferrite.AbstractDofHandler,
)
    offsets = lvh.internal_variable_offsets
    offsets === nothing && return lvh # nothing is condensed, so there is nothing to rebase
    @assert lvh.base_offset == ndofs(from_dh) "The handler was not built for `from_dh`."
    return InternalVariableHandler(offsets, nothing, ndofs(to_dh), ndofs(lvh))
end

"""
    _add_algebraic_variables!(dh, names)

Declare scalar unknowns that live in the `DofHandler` without a mesh domain, before it is closed.

A coupled model whose extra unknowns are genuine columns of the system - a chamber pressure acting as
a Lagrange multiplier - says so here, so that the dofs are Ferrite's rather than index arithmetic on
top of `solution_size`. Ferrite numbers them after every spatial dof.
"""
function _add_algebraic_variables!(dh::DofHandler, names)
    for name in names
        add!(dh, name, AlgebraicVariable())
    end
    return dh
end

# Solid mechanics semidiscretize interface
semidiscretize(
    model::QuasiStaticModel,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
) = _semidiscretize(model, discretization, mesh, nothing)

semidiscretize(
    model::ElastodynamicsModel,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
) = _semidiscretize(model, discretization, mesh, nothing)

semidiscretize(
    models::Dict{String, <: QuasiStaticModel},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
) = _semidiscretize(models, discretization, mesh, nothing)

# The rows of the algebraic variables which the facet terms declare are completed by an algebraic
# term, and by nothing else. A chamber row without it would enforce a vanishing chamber volume.
function _check_algebraic_rows(declared, algebraic_model)
    closed = closed_variables(algebraic_model)
    unclosed = setdiff(declared, closed)
    isempty(unclosed) || error(
        "The facet terms of the model declare the algebraic variables $(unclosed), as a " *
        "`Pressure3D0DVolumeCoupler` declares a chamber pressure, but no algebraic term closes " *
        "their rows. Lower the coupled model, e.g. an `RSAFDQ2022Model`, and not its structural " *
        "part.",
    )
    undeclared = setdiff(closed, declared)
    isempty(undeclared) || error(
        "The algebraic term closes the rows of $(undeclared), but the model has no tying facet term " *
        "(`Pressure3D0DVolumeCoupler`) which declares them.",
    )
    return nothing
end

# `algebraic_model` is the term over the dofs which belong to no mesh entity. Its own algebraic
# variables are numbered after the ones the facet terms declare.
function _semidiscretize(
    model::QuasiStaticModel,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
    algebraic_model,
)
    _check_algebraic_rows(algebraic_variables(model), algebraic_model)
    sym = model.displacement_symbol
    qrc = _get_quadrature_from_discretization(discretization, sym)
    fqrc = _get_facet_quadrature_from_discretization(discretization, sym)
    dh = DofHandler(mesh)
    name = single_subdomain_or_error(get_grid(dh))
    add_subdomain!(dh, name, _approximation_descriptors(discretization, model))
    _add_algebraic_variables!(dh, algebraic_variables(model))
    _add_algebraic_variables!(dh, algebraic_variables(algebraic_model))
    close!(dh)

    integrator = NonlinearIntegrator(
        model,
        model.facet_models,
        algebraic_model,
        get_field_variable_names(model),
        qrc,
        fqrc,
    )
    lvh = _setup_internal_variable_handler(integrator, dh)

    ch = ConstraintHandler(dh)
    _add_dirichlet_conditions!(ch, discretization.dbcs)
    close!(ch)

    semidiscrete_problem =
        QuasiStaticFunction(dh, ch, lvh, integrator, discretization.assembly_strategy)

    return semidiscrete_problem
end

function _semidiscretize(
    model::ElastodynamicsModel,
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
    algebraic_model,
)
    sym = model.displacement_symbol
    _reject_velocity_constraints(discretization, model.velocity_symbol)

    # The internal force contribution of an elastodynamics model *is* the quasi-static one, so the
    # model is lowered rather than the path reimplemented: element caches, material routines and the
    # condensation of quadrature point local internal variables are reused unchanged. What is
    # genuinely new is the mass term next to it.
    quasistaticform = _semidiscretize(
        QuasiStaticModel(sym, model.material_model, model.facet_models),
        discretization,
        mesh,
        algebraic_model,
    )

    # The mass integrand `ρ Nᵢ⋅Nⱼ` is of degree `2p` per direction, where the stiffness terms carrying
    # gradients are `2(p-1)`, so the mass matrix is the one that decides whether a rule is rich
    # enough. The displacement rule covers it: `_extract_qrc` gives `max(2p-1, 2)` points, exact
    # through degree `3` for `p = 1` and `4p-3` for `p ≥ 2`. A `qrcs[:mass]` entry overrides it, as
    # for every mass term.
    mass_term = _mass_integrator(discretization, model.ρ, sym)

    return _elastodynamics_function(
        quasistaticform,
        mass_term,
        discretization,
        mesh,
        sym,
        model.velocity_symbol,
        [single_subdomain_or_error(mesh)],
    )
end

"""
    _reject_velocity_constraints(discretization, vsym)

Refuse a Dirichlet condition on the velocity field.

The velocity is a field of the state, but a scheme that reconstructs it -- [`NewmarkSolver`](@ref)
solves for the displacement and writes the velocity from it -- has no way to honour a prescribed
value: whatever the constraint wrote would be overwritten by the reconstruction. Left unchecked, the
condition reaches the structural sub-problem, which carries no velocity field, and reports that the
handler knows only the displacement -- an internal decomposition surfacing as a user-facing error.
"""
function _reject_velocity_constraints(discretization::FiniteElementDiscretization, vsym::Symbol)
    for dbc in discretization.dbcs
        dbc.field_name === vsym && error(
            "Dirichlet conditions on the velocity field $(vsym) are not supported. A time scheme " *
            "that reconstructs the velocity from the displacement would overwrite them. Constrain " *
            "the displacement instead, or set the initial velocity through the problem's `u0`.",
        )
    end
    return nothing
end

"""
    _elastodynamics_function(quasistaticform, mass_term, discretization, mesh, sym, vsym, names)

Wrap a structural problem and a mass term into an [`ElastodynamicsFunction`](@ref).

The velocity is a genuine field of the *state*, so that it is interpolated with the displacement and
can be written out by name. It is deliberately not a field of the structural problem: the internal
forces have no velocity equation, and a scheme that reconstructs the velocity would otherwise
assemble empty rows for it. The two numberings are wired rather than assumed to coincide.

Prescribing the velocity is refused rather than supported -- see
`_reject_velocity_constraints`.
"""
function _elastodynamics_function(
    quasistaticform,
    mass_term,
    discretization,
    mesh,
    sym,
    vsym,
    names,
)
    ipc = _get_interpolation_from_discretization(discretization, sym)
    _assert_shared_interpolation(discretization, sym, vsym, ipc)

    # The state carries the algebraic variables of the structural problem next to the two fields.
    # They have no velocity.
    structural_dh = quasistaticform.dh
    algebraic_names = _has_algebraic_variables(structural_dh) ? structural_dh.algebraic_names : ()

    dh = DofHandler(mesh)
    for name in names
        add_subdomain!(
            dh,
            name,
            [ApproximationDescriptor(sym, ipc), ApproximationDescriptor(vsym, ipc)],
        )
    end
    _add_algebraic_variables!(dh, algebraic_names)
    close!(dh)

    ch = ConstraintHandler(dh)
    _add_dirichlet_conditions!(ch, discretization.dbcs)
    close!(ch)

    lvh = _rebase_internal_variable_handler(quasistaticform.lvh, quasistaticform.dh, dh)

    algebraic_mapping = Int[dof for name in algebraic_names for dof in algebraic_dofs(dh, name)]
    state_mapping = SolutionVectorMapping(
        vcat(field_dof_mapping(structural_dh, sym, dh, sym), algebraic_mapping),
        internal_variable_mapping(structural_dh, quasistaticform.lvh, dh, lvh),
    )
    velocity_dofs = field_dof_mapping(structural_dh, sym, dh, vsym)

    _assert_constraints_transfer(quasistaticform.ch, ch, state_mapping)

    return ElastodynamicsFunction(
        dh,
        ch,
        lvh,
        quasistaticform,
        mass_term,
        state_mapping,
        velocity_dofs,
        quasistaticform.assembly_strategy,
    )
end

"""
    _assert_constraints_transfer(structural_ch, state_ch, mapping)

The stage solves against the structural constraint handler while the state carries its own, both
built from the same `Dirichlet` conditions. This checks that they agree: every displacement dof
prescribed on one side must be prescribed on the other.

Without it, a condition that bound on one handler and silently failed to bind on the other -- a
misspelled field, a set that reaches cells outside a subdomain -- would leave the two solving
different problems.
"""
function _assert_constraints_transfer(structural_ch, state_ch, mapping)
    structural = Set(structural_ch.prescribed_dofs)
    state = Set(state_ch.prescribed_dofs)
    image = Set(mapping.dofs[d] for d in structural)
    image ⊆ state || error(
        "$(length(setdiff(image, state))) displacement dofs are constrained on the structural " *
        "problem but not on the state.",
    )
    extra = setdiff(intersect(state, Set(mapping.dofs)), image)
    isempty(extra) || error(
        "$(length(extra)) displacement dofs are constrained on the state but not on the structural " *
        "problem, which is what the stage solves.",
    )
    return nothing
end

"""
    _assert_shared_interpolation(discretization, sym, vsym, ipc)

The velocity shares the displacement's interpolation.

This is assumed throughout: the element evaluates the reconstructed velocity with the *displacement*
`CellValues` (`compute_kinematic_quantities`), and the schemes size velocity vectors by the
displacement dof count. A mismatch is silent nonsense rather than an error, which is what the
assertion is for.
"""
function _assert_shared_interpolation(discretization, sym, vsym, ipc)
    haskey(discretization.interpolations, vsym) || return nothing
    discretization.interpolations[vsym] === ipc || error(
        "The velocity field $(vsym) must share the interpolation of the displacement field $(sym), " *
        "got $(discretization.interpolations[vsym]) and $(ipc).",
    )
    return nothing
end

"""
    semidiscretize(models::Dict{String, <:ElastodynamicsModel}, discretization, mesh)

Elastodynamics over several subdomains, each with its own material and density.

The structural sub-problem is the multi-subdomain quasi-static one, so materials with different
internal variable models sit side by side exactly as they do without inertia. The mass term becomes a
[`BilinearMultiIntegrator`](@ref) so that each subdomain contributes its own `ρ`.
"""
semidiscretize(
    models::Dict{String, <: ElastodynamicsModel},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
) = _semidiscretize(models, discretization, mesh, nothing)

function _semidiscretize(
    models::Dict{String, <: ElastodynamicsModel},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
    algebraic_model,
)
    sym = structural_displacement_symbol(models)
    vsym = _shared_symbol_or_error(models, model -> model.velocity_symbol, "velocity")
    _reject_velocity_constraints(discretization, vsym)

    quasistaticform = _semidiscretize(
        Dict{String, QuasiStaticModel}(
            name => QuasiStaticModel(
                model.displacement_symbol,
                model.material_model,
                model.facet_models,
            ) for (name, model) in models
        ),
        discretization,
        mesh,
        algebraic_model,
    )

    mass_term = BilinearMultiIntegrator(
        Dict{String, AbstractBilinearIntegrator}(
            name => _mass_integrator(discretization, model.ρ, sym) for (name, model) in models
        ),
    )

    return _elastodynamics_function(
        quasistaticform,
        mass_term,
        discretization,
        mesh,
        sym,
        vsym,
        collect(keys(models)),
    )
end

"""
    _shared_symbol_or_error(models, accessor, what)

The symbol every model in a domain split agrees on. Distinct symbols would mean distinct fields, and
the state carries one field per role.
"""
function _shared_symbol_or_error(models::Dict{String}, accessor, what::AbstractString)
    symbols = Set(accessor(model) for model in values(models))
    length(symbols) == 1 ||
        error("All models in a domain split must share the same $what symbol, got $(symbols).")
    return first(symbols)
end

"""
    _shared_algebraic_variables_or_error(models)

The algebraic variables every model in a domain split agrees on, in their declaration order.

The same rule as for the displacement symbol, and for a sharper reason: the variables enter one
`DofHandler`, so their number *and* their order fix the dof numbering of the whole split. Deriving
them from one subdomain model would make that numbering depend on which subdomain the dictionary
iterates first.
"""
function _shared_algebraic_variables_or_error(models::Dict{String})
    declarations = Set(algebraic_variables(model) for model in values(models))
    length(declarations) == 1 || error(
        "All models in a domain split must declare the same algebraic variables in the same " *
        "order, got $(collect(declarations)).",
    )
    return first(declarations)
end

function _semidiscretize(
    models::Dict{String, <: QuasiStaticModel},
    discretization::FiniteElementDiscretization,
    mesh::AbstractGrid,
    algebraic_model,
)
    _check_model_subdomains_disjoint(mesh, collect(keys(models)))
    shared_algebraic_variables = _shared_algebraic_variables_or_error(models)
    _check_algebraic_rows(shared_algebraic_variables, algebraic_model)

    dh = DofHandler(mesh)
    integrators = Dict{String, NonlinearIntegrator}()
    for (name, model) in models
        add_subdomain!(dh, name, _approximation_descriptors(discretization, model))

        form_names = get_volumetric_weak_form_names(model)
        # The quadrature is picked per weak form, and this path picks exactly one. A genuinely
        # multi-form model -- a three-field mixed formulation, say -- needs a quadrature per form
        # rather than a single choice, so it has to be handled here rather than silently mis-served.
        length(form_names) == 1 || error(
            "The model on subdomain \"$name\" ($(typeof(model))) contributes $(length(form_names)) " *
            "volumetric weak forms ($(join(repr.(form_names), ", "))), but this discretization picks " *
            "one quadrature rule per subdomain. Multi-form models are not supported here yet.",
        )
        form_name = first(form_names)
        qrc = _get_quadrature_from_discretization(discretization, form_name) # FIXME we want a more intrusive approach which also takes the model into account here

        fqrc = _get_facet_quadrature_from_discretization(discretization, form_name)

        integrators[name] = NonlinearIntegrator(
            model,
            model.facet_models,
            get_field_variable_names(model),
            qrc,
            fqrc,
        )
    end
    _add_algebraic_variables!(dh, shared_algebraic_variables)
    _add_algebraic_variables!(dh, algebraic_variables(algebraic_model))
    close!(dh)

    integrator = NonlinearMultiDomainIntegrator2(integrators, algebraic_model)
    lvh = _setup_internal_variable_handler(integrator, dh)

    ch = ConstraintHandler(dh)
    _add_dirichlet_conditions!(ch, discretization.dbcs)
    # FIXME add affine constraints due to AMR
    close!(ch)

    semidiscrete_problem =
        QuasiStaticFunction(dh, ch, lvh, integrator, discretization.assembly_strategy)

    return semidiscrete_problem
end
