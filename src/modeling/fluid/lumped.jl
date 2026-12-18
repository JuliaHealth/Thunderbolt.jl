abstract type AbstractLumpedCirculatoryModel end

function solution_size(model::AbstractLumpedCirculatoryModel)
    return num_states(model)
end

"""
    state_symbols(model::AbstractLumpedCirculatoryModel) -> Tuple{Vararg{Symbol}}

Names of the circuit's state variables, in the order the driver writes them. This is the single table the
symbol lookups below are derived from.
"""
function state_symbols end

"""
    get_variable_symbol_index(model, symbol) -> Int

Position of `symbol` in the circuit's state vector.
"""
function get_variable_symbol_index(model::AbstractLumpedCirculatoryModel, symbol::Symbol)
    symbols = state_symbols(model)
    idx = findfirst(==(symbol), symbols)
    idx === nothing && error(
        "Variable named '$symbol' not found in a $(nameof(typeof(model))). Available: $(join(repr.(symbols), ", ")).",
    )
    return idx
end

# The right-hand side of a circuit. `pressures` holds the chamber pressures the model takes as
# external input, which a synchronizer may overwrite at any time.
struct LumpedCircuitRHS{M, V <: AbstractVector}
    model::M
    pressures::V
end

(rhs::LumpedCircuitRHS)(du, u, p, t) = lumped_driver!(du, u, t, rhs.pressures, rhs.model)

"""
    ODEFunction(model::AbstractLumpedCirculatoryModel; defaults = ())

The circuit as an ODE function with named states. The chamber pressures which the circuit takes as
external input are a buffer of the function, see [`external_pressures`](@ref).

`defaults` holds pairs `state_symbol => value` replacing entries of the default state of `model`.
"""
function SciMLBase.ODEFunction(model::AbstractLumpedCirculatoryModel; defaults = ())
    u₀ = zeros(num_states(model))
    default_initial_state!(u₀, model)
    symbols = collect(state_symbols(model))
    return SciMLBase.ODEFunction{true, SciMLBase.FullSpecialize}(
        LumpedCircuitRHS(model, zeros(num_unknown_pressures(model)));
        sys = SymbolicIndexingInterface.SymbolCache(
            symbols,
            nothing,
            :t;
            defaults = merge(Dict(symbols .=> u₀), Dict(defaults)),
        ),
    )
end

"""
    external_pressures(f)

The buffer of chamber pressures which the circuit function `f` reads as external input.
"""
external_pressures(f::SciMLBase.ODEFunction{true, <:Any, <:LumpedCircuitRHS}) = f.f.pressures

# What a split steps for the circuit. `defaults` replaces entries of the default state.
_circuit_child(model::AbstractLumpedCirculatoryModel, defaults) =
    SciMLBase.ODEFunction(model; defaults)

# A SciML function names its states through its symbolic container.
function solution_variables(f::SciMLBase.AbstractODEFunction)
    defaults = SymbolicIndexingInterface.default_values(f)
    return SolutionVariable[
        GlobalVariable(symbol, i, get(defaults, symbol, 0.0)) for
        (i, symbol) in enumerate(SymbolicIndexingInterface.variable_symbols(f))
    ]
end

"""
    DummyLumpedCircuitModel(volume_fun)

Prescribe the volume of a chamber as a function of time. Coupled to a 3D model through an
[`RSAFDQ2022Model`](@ref), the chamber pressure is then what the 3D problem answers with.

The one state integrates the rate of `volume_fun` rather than relaxing towards its value, which
would make it lag by a whole relaxation time. On its own it starts from `volume_fun(0)`. In a coupled
problem it starts from the volume which the undeformed mesh encloses, so only the rate of
`volume_fun` enters there. `volume_fun` must be differentiable with `ForwardDiff`, and a kink in it
costs an integration error of the jump of the rate times the step straddling the kink, which stays
in the state. A prescribed ramp should start and end with zero rate.
"""
struct DummyLumpedCircuitModel{F} <: AbstractLumpedCirculatoryModel
    volume_fun::F
end

# Deliberately permissive: the single state *is* the chamber volume and the single parameter its
# pressure, whatever the coupling calls them.
get_variable_symbol_index(model::DummyLumpedCircuitModel, symbol::Symbol) = 1
get_parameter_symbol_index(model::DummyLumpedCircuitModel, symbol::Symbol) = 1

state_symbols(::DummyLumpedCircuitModel) = (:V,)
num_states(::DummyLumpedCircuitModel) = 1
num_unknown_pressures(::DummyLumpedCircuitModel) = 1

function default_initial_state!(u, model::DummyLumpedCircuitModel)
    u[1] = model.volume_fun(0.0)
end

# The pressure in `external_input` is an output here, a prescribed volume does not read it.
function lumped_driver!(du, u, t, external_input::AbstractVector, model::DummyLumpedCircuitModel)
    du[1] = ForwardDiff.derivative(model.volume_fun, t)
end

"""
    ΦRSAFDQ2022(t,tC,tR,TC,TR,THB)

Activation transient from the paper [RegSalAfrFedDedQar:2022:cem](@citet).

     t  = time
   THB  = time for a full heart beat
[tC,TC] = contraction period
[tR,TR] = relaxation period
"""
function Φ_RSAFDQ2022(t, tC, tR, TC, TR, THB)
    tnow = mod(t - tC, THB)
    if 0 ≤ tnow < TC
        return 1/2 * (1-cos(π/TC * tnow))
    end
    tnow = mod(t - tR, THB)
    if 0 ≤ tnow < TR
        return 1/2 * (1+cos(π/TR * tnow))
    end
    return 0.0
end

elastance_RSAFDQ2022(t, Epass, Emax, tC, tR, TC, TR, THB) =
    Epass + Emax*Φ_RSAFDQ2022(t, tC, tR, TC, TR, THB)


"""
    RSAFDQ2022LumpedCicuitModel

A lumped (0D) circulatory model for LV simulations as presented in [RegSalAfrFedDedQar:2022:cem](@citet).

The keywords `lv_pressure_given`, `rv_pressure_given`, `la_pressure_given` and `ra_pressure_given`
say where the pressure of a chamber comes from. `true` (the default): from the time-varying
elastance of the chamber in the circuit. `false`: from outside, e.g. from a 3D model of the chamber
through a [`LumpedFluidSolidCoupler`](@ref). The pressures from outside are passed in the order LV,
RV, LA, RA.
"""
Base.@kwdef struct RSAFDQ2022LumpedCicuitModel{
    T1, # kPa ms mL^-1
    T2, # mL kPa^-1
    T3, # mL
    T4, # ms
    T5, # kPa ms^2 mL^-1
    T6, # kPa mL^-1
    T7, # kPa
} <: AbstractLumpedCirculatoryModel
    lv_pressure_given::Bool = true
    rv_pressure_given::Bool = true
    la_pressure_given::Bool = true
    ra_pressure_given::Bool = true
    ## Systemic Circuit
    Rsysₐᵣ::T1 = 106.6578947368421 #ustrip(0.800u"mmHg*s/mL" |> us"kPa*ms/mL")
    Csysₐᵣ::T2 = 9.000740192450037 #ustrip(1.2u"mL/mmHg" |> us"mL/kPa")
    Lsysₐᵣ::T5 = 666.6118421052632 #ustrip(5e-3u"mmHg*s^2/mL" |> us"kPa*ms^2/mL")
    Rsysᵥₑₙ::T1 = 34.66381578947368 #ustrip(0.260u"mmHg*s/mL" |> us"kPa*ms/mL")
    Csysᵥₑₙ::T2 = 1200.098692326671 #ustrip(160.0u"mL/mmHg" |> us"mL/kPa")
    Lsysᵥₑₙ::T5 = 66.66118421052632 #ustrip(5e-4u"mmHg*s^2/mL" |> us"kPa*ms^2/mL")
    ## Pulmonary Circuit
    Rpulₐᵣ::T1 = 21.66488486842105 #ustrip(0.1625u"mmHg*s/mL" |> us"kPa*ms/mL")
    Cpulₐᵣ::T2 = 75.00616827041698 #ustrip(10.00u"mL/mmHg" |> us"mL/kPa")
    Lpulₐᵣ::T5 = 66.66118421052632 #ustrip(5e-4u"mmHg*s^2/mL" |> us"kPa*ms^2/mL")
    Rpulᵥₑₙ::T1 = 21.66488486842105 #ustrip(0.1625u"mmHg*s/mL" |> us"kPa*ms/mL")
    Cpulᵥₑₙ::T2 = 120.0098692326671 #ustrip(16.00u"mL/mmHg" |> us"mL/kPa")
    Lpulᵥₑₙ::T5 = 66.66118421052632 #ustrip(5e-4u"mmHg*s^2/mL" |> us"kPa*ms^2/mL")
    ## Valves
    Rₘᵢₙ::T1 = 1.0     #ustrip(0.0075u"mmHg*s/mL" |> us"kPa*ms/mL")
    Rₘₐₓ::T1 = 9.999e6 #ustrip(75000.0u"mmHg*s/mL" |> us"kPa*ms/mL")
    ## Left Atrium
    Epassₗₐ::T6   = 0.011999013157894737#ustrip(0.09u"mmHg/mL" |> us"kPa/mL")
    Eactmaxₗₐ::T6 = 0.009332565789473684#ustrip(0.07u"mmHg/mL" |> us"kPa/mL")
    V0ₗₐ::T3      = 4.0#ustrip(4.0u"mL" |> us"mL")
    tCₗₐ::T4      = 600.0#ustrip(0.6u"s" |> us"ms")
    TCₗₐ::T4      = 104.0#ustrip(0.104u"s" |> us"ms")
    TRₗₐ::T4      = 680.0#ustrip(0.68u"s" |> us"ms")
    ## Right Atrium
    Epassᵣₐ::T6   = 0.009332565789473684#ustrip(0.07u"mmHg/mL" |> us"kPa/mL")
    Eactmaxᵣₐ::T6 = 0.007999342105263157#ustrip(0.06u"mmHg/mL" |> us"kPa/mL")
    V0ᵣₐ::T3      = 4.0#ustrip(4.0u"mL" |> us"mL")
    TRᵣₐ::T4      = 560.0#ustrip(0.56u"s" |> us"ms")
    tCᵣₐ::T4      = 64.0#ustrip(0.064u"s" |> us"ms")
    TCᵣₐ::T4      = 640.0#ustrip(0.64u"s" |> us"ms")
    ## Right Ventricle
    Epassᵣᵥ::T6   = 0.0066661184210526315#ustrip(0.05u"mmHg/mL" |> us"kPa/mL")
    Eactmaxᵣᵥ::T6 = 0.07332730263157895#ustrip(0.55u"mmHg/mL" |> us"kPa/mL")
    V0ᵣᵥ::T3      = 10.0#ustrip(10.0u"mL" |> us"mL")
    tCᵣᵥ::T4      = 0.0#ustrip(0.0u"s" |> us"ms")
    TCᵣᵥ::T4      = 272.0#ustrip(0.272u"s" |> us"ms")
    TRᵣᵥ::T4      = 120.0#ustrip(0.12u"s" |> us"ms")
    ## Left Ventricle
    Epassₗᵥ::T6 = 0.01066578947368421 # ustrip(0.08u"mmHg/mL" |> us"kPa/mL")
    Eactmaxₗᵥ::T6 = 0.3666365131578947 # ustrip(2.75u"mmHg/mL" |> us"kPa/mL")
    V0ₗᵥ::T3 = 5.0#ustrip(10.0u"mL" |> us"mL")
    tCₗᵥ::T4 = 0.0#ustrip(0.0u"s" |> us"ms")
    TCₗᵥ::T4 = 340.0#ustrip(0.340u"s" |> us"ms")
    TRₗᵥ::T4 = 170.0#ustrip(0.170u"s" |> us"ms")
    ## External pressure
    pₑₓ::T7 = 0.0#ustrip(0.0u"mmHg" |> us"kPa")
    ## Global
    THB::T4 = 800.0 # 75 beats per minute
end

num_states(::RSAFDQ2022LumpedCicuitModel) = 12
# The state order `lumped_driver!` writes. One table, so the symbol lookup below cannot drift from it.
state_symbols(::RSAFDQ2022LumpedCicuitModel) = (
    :Vₗₐ,
    :Vₗᵥ,
    :Vᵣₐ,
    :Vᵣᵥ,
    :psysₐᵣ,
    :psysᵥₑₙ,
    :ppulₐᵣ,
    :ppulᵥₑₙ,
    :Qsysₐᵣ,
    :Qsysᵥₑₙ,
    :Qpulₐᵣ,
    :Qpulᵥₑₙ,
)
num_unknown_pressures(model::RSAFDQ2022LumpedCicuitModel) =
    Int(!model.lv_pressure_given) +
    Int(!model.rv_pressure_given) +
    Int(!model.la_pressure_given) +
    Int(!model.ra_pressure_given)

function get_parameter_symbol_index(model::RSAFDQ2022LumpedCicuitModel, symbol::Symbol)
    @unpack lv_pressure_given, la_pressure_given, ra_pressure_given, rv_pressure_given = model
    symbol == :pₗᵥ && !lv_pressure_given && return lumped_circuit_relative_lv_pressure_index(model)
    symbol == :pᵣᵥ && !rv_pressure_given && return lumped_circuit_relative_rv_pressure_index(model)
    symbol == :pₗₐ && !la_pressure_given && return lumped_circuit_relative_la_pressure_index(model)
    symbol == :pᵣₐ && !ra_pressure_given && return lumped_circuit_relative_ra_pressure_index(model)

    external = Symbol[]
    lv_pressure_given || push!(external, :pₗᵥ)
    rv_pressure_given || push!(external, :pᵣᵥ)
    la_pressure_given || push!(external, :pₗₐ)
    ra_pressure_given || push!(external, :pᵣₐ)
    error(
        "The pressure '$symbol' is not an external input of this $(nameof(typeof(model))). " *
        "External inputs: $(join(repr.(external), ", ")).",
    )
end

function default_initial_state!(u, model::RSAFDQ2022LumpedCicuitModel)
    # obtain via pre-pacing in isolation
    u .= [65.0, 120.0, 65.0, 145.0, 10.66, 4.0, 4.67, 3.2, 0.0, 0.0, 0.0, 0.0]
end

# The position of a chamber pressure in the external input, which holds the pressures that are not
# given in the order LV, RV, LA, RA.
lumped_circuit_relative_lv_pressure_index(model::RSAFDQ2022LumpedCicuitModel) = 1
lumped_circuit_relative_rv_pressure_index(model::RSAFDQ2022LumpedCicuitModel) =
    1 + !model.lv_pressure_given
lumped_circuit_relative_la_pressure_index(model::RSAFDQ2022LumpedCicuitModel) =
    1 + !model.lv_pressure_given + !model.rv_pressure_given
lumped_circuit_relative_ra_pressure_index(model::RSAFDQ2022LumpedCicuitModel) =
    1 + !model.lv_pressure_given + !model.rv_pressure_given + !model.la_pressure_given

function lumped_driver!(
    du,
    u,
    t,
    external_input::AbstractVector,
    model::RSAFDQ2022LumpedCicuitModel,
)
    # Evaluate the right hand side of equation system (6) in the paper
    # V = volume
    # p = pressure
    # Q = flow rates
    # E = elastance
    # [x]v = ventricle [x]
    Vₗₐ, Vₗᵥ, Vᵣₐ, Vᵣᵥ, psysₐᵣ, psysᵥₑₙ, ppulₐᵣ, ppulᵥₑₙ, Qsysₐᵣ, Qsysᵥₑₙ, Qpulₐᵣ, Qpulᵥₑₙ = u

    # Note tR = tC+TC
    @inline Eₗᵥ(p::RSAFDQ2022LumpedCicuitModel, t) = elastance_RSAFDQ2022(
        t,
        p.Epassₗᵥ,
        p.Eactmaxₗᵥ,
        p.tCₗᵥ,
        p.tCₗᵥ + p.TCₗᵥ,
        p.TCₗᵥ,
        p.TRₗᵥ,
        p.THB,
    )
    @inline Eᵣᵥ(p::RSAFDQ2022LumpedCicuitModel, t) = elastance_RSAFDQ2022(
        t,
        p.Epassᵣᵥ,
        p.Eactmaxᵣᵥ,
        p.tCᵣᵥ,
        p.tCᵣᵥ + p.TCᵣᵥ,
        p.TCᵣᵥ,
        p.TRᵣᵥ,
        p.THB,
    )
    @inline Eₗₐ(p::RSAFDQ2022LumpedCicuitModel, t) = elastance_RSAFDQ2022(
        t,
        p.Epassₗₐ,
        p.Eactmaxₗₐ,
        p.tCₗₐ,
        p.tCₗₐ + p.TCₗₐ,
        p.TCₗₐ,
        p.TRₗₐ,
        p.THB,
    )
    @inline Eᵣₐ(p::RSAFDQ2022LumpedCicuitModel, t) = elastance_RSAFDQ2022(
        t,
        p.Epassᵣₐ,
        p.Eactmaxᵣₐ,
        p.tCᵣₐ,
        p.tCᵣₐ + p.TCᵣₐ,
        p.TCᵣₐ,
        p.TRᵣₐ,
        p.THB,
    )

    (; V0ₗₐ, V0ᵣₐ, V0ᵣᵥ, V0ₗᵥ) = model
    (; Rsysₐᵣ, Rpulₐᵣ, Rsysᵥₑₙ, Rpulᵥₑₙ) = model
    (; Csysₐᵣ, Cpulₐᵣ, Csysᵥₑₙ, Cpulᵥₑₙ) = model
    (; Lsysₐᵣ, Lpulₐᵣ, Lsysᵥₑₙ, Lpulᵥₑₙ) = model

    #pₑₓ = 0.0 # External pressure created by organs
    pₗᵥ =
        model.lv_pressure_given ? Eₗᵥ(model, t)*(Vₗᵥ - V0ₗᵥ) :
        external_input[lumped_circuit_relative_lv_pressure_index(model)]
    pᵣᵥ =
        model.rv_pressure_given ? Eᵣᵥ(model, t)*(Vᵣᵥ - V0ᵣᵥ) :
        external_input[lumped_circuit_relative_rv_pressure_index(model)]
    pₗₐ =
        model.la_pressure_given ? Eₗₐ(model, t)*(Vₗₐ - V0ₗₐ) :
        external_input[lumped_circuit_relative_la_pressure_index(model)]
    pᵣₐ =
        model.ra_pressure_given ? Eᵣₐ(model, t)*(Vᵣₐ - V0ᵣₐ) :
        external_input[lumped_circuit_relative_ra_pressure_index(model)]

    @inline Rᵢ(p₁, p₂, p) = p₁ > p₂ ? p.Rₘᵢₙ : p.Rₘₐₓ # Resistance
    @inline Qᵢ(p₁, p₂, model) = (p₁ - p₂) / Rᵢ(p₁, p₂, model)
    Qₘᵥ = Qᵢ(pₗₐ, pₗᵥ, model)
    Qₐᵥ = Qᵢ(pₗᵥ, psysₐᵣ, model)
    Qₜᵥ = Qᵢ(pᵣₐ, pᵣᵥ, model)
    Qₚᵥ = Qᵢ(pᵣᵥ, ppulₐᵣ, model)

    # change in volume
    du[1] = Qpulᵥₑₙ - Qₘᵥ # LA
    du[2] = Qₘᵥ - Qₐᵥ # LV
    du[3] = Qsysᵥₑₙ - Qₜᵥ # RA
    du[4] = Qₜᵥ - Qₚᵥ # RV

    # Pressure change
    du[5] = (Qₐᵥ - Qsysₐᵣ) / Csysₐᵣ # sys ar
    du[6] = (Qsysₐᵣ - Qsysᵥₑₙ) / Csysᵥₑₙ # sys ven
    du[7] = (Qₚᵥ - Qpulₐᵣ) / Cpulₐᵣ # pul ar
    du[8] = (Qpulₐᵣ - Qpulᵥₑₙ) / Cpulᵥₑₙ # pul ven

    # Flows
    Q9     = (psysᵥₑₙ - psysₐᵣ) / Rsysₐᵣ
    du[9]  = - Rsysₐᵣ/Lsysₐᵣ * (Qsysₐᵣ + Q9) # sys ar
    Q10    = (pᵣₐ - psysᵥₑₙ) / Rsysᵥₑₙ
    du[10] = - Rsysᵥₑₙ/Lsysᵥₑₙ * (Qsysᵥₑₙ + Q10) # sys ven
    Q11    = (ppulᵥₑₙ - ppulₐᵣ) / Rpulₐᵣ
    du[11] = - Rpulₐᵣ/Lpulₐᵣ * (Qpulₐᵣ + Q11) # pul ar
    Q12    = (pₗₐ - ppulᵥₑₙ) / Rpulᵥₑₙ
    du[12] = - Rpulᵥₑₙ/Lpulᵥₑₙ * (Qpulᵥₑₙ + Q12) # sys ar
end
