"""
    viscous_stress(model, F, Ḟ, coefficients)

First Piola-Kirchhoff stress of the viscous stress model `model` at the deformation gradient `F` and
its rate `Ḟ`. This is the method to implement for a new viscous stress model.
"""
function viscous_stress end

@doc raw"""
    LinearViscousStress(; η)

A viscous stress which is linear in the rate of the Green-Lagrange strain
$\dot{E} = \operatorname{sym}(F^{\rm{T}} \dot{F})$:

$S^{\rm{v}} = \eta \dot{E}, \qquad P^{\rm{v}} = F \cdot S^{\rm{v}}$

A rigid motion is not resisted.
"""
Base.@kwdef struct LinearViscousStress{T}
    η::T = 1.0
end

viscous_stress(model::LinearViscousStress, F::Tensor{2}, Ḟ::Tensor{2}, coefficients) =
    model.η * F ⋅ symmetric(transpose(F) ⋅ Ḟ)

@doc raw"""
    KelvinVoigtModel(material_model, viscous_stress_model)

A dashpot in parallel to `material_model`:

$\mathbf{P} = \mathbf{P}^{\rm{e}}(\mathbf{F}, Q) + \mathbf{P}^{\rm{v}}(\mathbf{F}, \dot{\mathbf{F}})$

Internal variables and coefficients are the ones of `material_model`, which has to implement
`stress_and_tangent` and `stress_function`. The time integrator forms the rate $\dot{\mathbf{F}}$,
so a solver without a time step, e.g. [`HomotopyPathSolver`](@ref), refuses the model.

See [`LinearViscousStress`](@ref) for a viscous stress model.
"""
struct KelvinVoigtModel{MM, VM} <: AbstractMaterialModel
    material_model::MM
    viscous_stress_model::VM
end

rate_dependence(::KelvinVoigtModel) = RateDependent()

# Capture the viscous stress model, not the material model -- see the note above `_pk1_stress`.
@inline _viscous_stress_and_tangent(viscous_stress_model, F, Ḟ, coefficients) = (
    Tensors.gradient(
        F_ad -> viscous_stress(viscous_stress_model, F_ad, Ḟ, coefficients),
        F,
        :all,
    )...,
    Tensors.gradient(Ḟ_ad -> viscous_stress(viscous_stress_model, F, Ḟ_ad, coefficients), Ḟ),
)

function stress_function(model::KelvinVoigtModel, F::Tensor{2}, Ḟ::Tensor{2}, coefficients, state)
    Pᵉ = stress_function(model.material_model, F, Ḟ, coefficients, state)
    Pᵛ = viscous_stress(model.viscous_stress_model, F, Ḟ, coefficients)
    return Pᵉ + Pᵛ
end

function stress_and_tangent(
    model::KelvinVoigtModel,
    F::Tensor{2},
    Ḟ::Tensor{2},
    coefficients,
    state,
)
    Pᵉ, ∂Pᵉ∂F, ∂Pᵉ∂Ḟ = stress_and_tangent(model.material_model, F, Ḟ, coefficients, state)
    ∂Pᵛ∂F, Pᵛ, ∂Pᵛ∂Ḟ = _viscous_stress_and_tangent(model.viscous_stress_model, F, Ḟ, coefficients)
    return Pᵉ + Pᵛ, ∂Pᵉ∂F + ∂Pᵛ∂F, ∂Pᵉ∂Ḟ + ∂Pᵛ∂Ḟ
end

# The dashpot stores no energy.
strain_energy_density(model::KelvinVoigtModel, F, coefficients, Q) =
    strain_energy_density(model.material_model, F, coefficients, Q)

setup_coefficient_cache(model::KelvinVoigtModel, qr::QuadratureRule, sdh::SubDofHandler) =
    setup_coefficient_cache(model.material_model, qr, sdh)

# The dashpot has no state, so the internal variables and their local problem are the ones of the
# material in parallel.
setup_internal_cache(model::KelvinVoigtModel, qr::QuadratureRule, sdh::SubDofHandler) =
    setup_internal_cache(model.material_model, qr, sdh)
internal_variable_evolution(model::KelvinVoigtModel) =
    internal_variable_evolution(model.material_model)
gather_internal_variable_infos(model::KelvinVoigtModel) =
    gather_internal_variable_infos(model.material_model)
default_initial_state!(uq, model::KelvinVoigtModel) =
    default_initial_state!(uq, model.material_model)
condensed_state(model::KelvinVoigtModel, Qflat) = condensed_state(model.material_model, Qflat)
local_correction_type(model::KelvinVoigtModel, sdim::Val) =
    local_correction_type(model.material_model, sdim)

solve_local_constraint(
    F::Tensor{2},
    coefficients,
    model::KelvinVoigtModel,
    state_cache::AnyCondensationMaterialStateCache,
    args...,
) = solve_local_constraint(F, coefficients, model.material_model, state_cache, args...)
solve_local_constraint(
    F::Tensor{2},
    Ḟ::Tensor{2},
    coefficients,
    model::KelvinVoigtModel,
    state_cache::RateDependentCondensationMaterialStateCache,
    args...,
) = solve_local_constraint(F, Ḟ, coefficients, model.material_model, state_cache, args...)
solve_local_state!(
    F::Tensor{2},
    coefficients,
    model::KelvinVoigtModel,
    state_cache::AnyCondensationMaterialStateCache,
    args...,
) = solve_local_state!(F, coefficients, model.material_model, state_cache, args...)
solve_local_state!(
    F::Tensor{2},
    Ḟ::Tensor{2},
    coefficients,
    model::KelvinVoigtModel,
    state_cache::RateDependentCondensationMaterialStateCache,
    args...,
) = solve_local_state!(F, Ḟ, coefficients, model.material_model, state_cache, args...)
