Base.@kwdef struct ParametrizedAlievPanfilovModel{T} <: AbstractIonicModel
    cₜ::T = T(1.0/12.9)
    k::T = T(8.0)
    a::T = T(0.05)
    ϵ₀::T = T(0.002)
    μ₁::T = T(0.2)
    μ₂::T = T(0.3)
end

const AlievPanfilovModel = ParametrizedAlievPanfilovModel{Float64};

num_states(::Type{<:ParametrizedAlievPanfilovModel}) = 2
# The recovery variable comes first here, so the transmembrane potential sits at index 2.
state_symbols(::Type{<:ParametrizedAlievPanfilovModel}) = (:s, :φₘ)
default_initial_state(::ParametrizedAlievPanfilovModel) = [0.0, 0.0]

function cell_rhs!(
    du::TD,
    u::TU,
    x::TX,
    t::TT,
    cell_parameters::TP,
) where {TD, TU, TX, TT, TP <: ParametrizedAlievPanfilovModel}
    (; cₜ, k, a, ϵ₀, μ₁, μ₂) = cell_parameters
    φₘ = u[2]
    s = u[1]
    ε = ϵ₀ + s * μ₁ / (φₘ + μ₂)
    du[2] = cₜ * (k * φₘ * (φₘ - a) * (1 - φₘ) - φₘ * s)
    du[1] = cₜ * ε * (-s - k * φₘ * (φₘ - a - 1.0))
    return nothing
end

@inline function reaction_rhs!(
    dφₘ::TD,
    φₘ::TV,
    s::TS,
    x::TX,
    t::TT,
    cell_parameters::ParametrizedAlievPanfilovModel,
) where {TD <: SubArray, TV, TS, TX, TT}
    (; cₜ, k, a) = cell_parameters
    dφₘ .= cₜ * (k*φₘ*(φₘ-a)*(1-φₘ) - φₘ*s)
    return nothing
end

@inline function state_rhs!(
    ds::TD,
    φₘ::TV,
    s::TS,
    x::TX,
    t::TT,
    cell_parameters::ParametrizedAlievPanfilovModel,
) where {TD <: SubArray, TV, TS, TX, TT}
    (; cₜ, k, a, ϵ₀, μ₁, μ₂) = cell_parameters
    ε = ϵ₀ + s * μ₁ / (φₘ + μ₂)
    ds .= cₜ * ε * (-s - k*φₘ*(φₘ-a-1))
    return nothing
end

@doc raw"""
    ParametrizedStretchActivatedAlievPanfilovModel(; ap, Gₛ, Eₛ, ϵ_Ca)

The Aliev-Panfilov model `ap` with a stretch activated current and a normalized calcium transient,
```math
\begin{aligned}
    I_{\mathrm{s}} &= G_{\mathrm{s}} \max(\lambda - 1, 0) (\varphi_{\mathrm{m}} - E_{\mathrm{s}}) \, , \\
    \partial_t \mathrm{Ca} &= c_t \epsilon_{\mathrm{Ca}} (\varphi_{\mathrm{m}} - \mathrm{Ca}) \, ,
\end{aligned}
```
in the spirit of [NasPan:2004:eme](@citet) and [PanKelNas:2005:sop](@citet). The current enters the
rate of the transmembrane potential as ``-c_t I_{\mathrm{s}}``.

The fiber stretch ``\lambda`` is read from the `x` the model is handed, as `x.λ`. A cell which is
handed `nothing` is unstretched.
"""
Base.@kwdef struct ParametrizedStretchActivatedAlievPanfilovModel{T} <: AbstractIonicModel
    ap::ParametrizedAlievPanfilovModel{T} = ParametrizedAlievPanfilovModel{T}()
    Gₛ::T = T(0.1)
    Eₛ::T = T(1.0)
    ϵ_Ca::T = T(0.5)
end

const StretchActivatedAlievPanfilovModel = ParametrizedStretchActivatedAlievPanfilovModel{Float64};

num_states(::Type{<:ParametrizedStretchActivatedAlievPanfilovModel}) = 3
state_symbols(::Type{<:ParametrizedStretchActivatedAlievPanfilovModel}) = (:s, :φₘ, :Ca)
default_initial_state(::ParametrizedStretchActivatedAlievPanfilovModel) = [0.0, 0.0, 0.0]

@inline stretch_activated_current(
    p::ParametrizedStretchActivatedAlievPanfilovModel,
    φₘ,
    ::Nothing,
) = zero(φₘ)
@inline stretch_activated_current(p::ParametrizedStretchActivatedAlievPanfilovModel, φₘ, x) =
    p.Gₛ * max(x.λ - 1, 0) * (φₘ - p.Eₛ)

function cell_rhs!(
    du::TD,
    u::TU,
    x::TX,
    t::TT,
    cell_parameters::TP,
) where {TD, TU, TX, TT, TP <: ParametrizedStretchActivatedAlievPanfilovModel}
    (; ap, ϵ_Ca) = cell_parameters
    φₘ = u[2]
    Ca = u[3]
    cell_rhs!(du, u, x, t, ap)
    du[2] -= ap.cₜ * stretch_activated_current(cell_parameters, φₘ, x)
    du[3] = ap.cₜ * ϵ_Ca * (φₘ - Ca)
    return nothing
end
