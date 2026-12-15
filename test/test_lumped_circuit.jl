using Test, Thunderbolt, OrdinaryDiffEqTsit5
import SciMLBase
import SymbolicIndexingInterface as SII

@testset "Lumped circuit" begin
    @testset "External pressures have their own input slots" begin
        model = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false, rv_pressure_given = false)
        @test Thunderbolt.num_unknown_pressures(model) == 2
        ilv = Thunderbolt.get_parameter_symbol_index(model, :pₗᵥ)
        irv = Thunderbolt.get_parameter_symbol_index(model, :pᵣᵥ)
        @test sort([ilv, irv]) == [1, 2]
        @test_throws "pₗₐ" Thunderbolt.get_parameter_symbol_index(model, :pₗₐ)

        all_external = RSAFDQ2022LumpedCicuitModel(;
            lv_pressure_given = false,
            rv_pressure_given = false,
            la_pressure_given = false,
            ra_pressure_given = false,
        )
        slots = [
            Thunderbolt.get_parameter_symbol_index(all_external, symbol) for
            symbol in (:pₗᵥ, :pᵣᵥ, :pₗₐ, :pᵣₐ)
        ]
        @test sort(slots) == 1:4

        # Each slot is the pressure of its own chamber: the right ventricular pressure moves the right
        # ventricular volume balance and leaves the left one alone.
        u = zeros(Thunderbolt.num_states(model))
        Thunderbolt.default_initial_state!(u, model)
        rate(pressures) =
            (du = similar(u); Thunderbolt.lumped_driver!(du, u, 0.0, pressures, model); du)
        pressures = [10.0, 10.0]
        perturbed = copy(pressures)
        perturbed[irv] += 5.0
        @test rate(perturbed)[2] == rate(pressures)[2]
        @test rate(perturbed)[4] != rate(pressures)[4]
    end

    @testset "An external pressure replaces the elastance of its chamber" begin
        # Handing the pressure of the elastance law in from outside gives the rates of the model
        # which evaluates the law itself.
        closed = RSAFDQ2022LumpedCicuitModel()
        t = 100.0
        u = zeros(Thunderbolt.num_states(closed))
        Thunderbolt.default_initial_state!(u, closed)
        (; THB) = closed
        E(Epass, Emax, tC, TC, TR) =
            Thunderbolt.elastance_RSAFDQ2022(t, Epass, Emax, tC, tC + TC, TC, TR, THB)
        (; Epassₗᵥ, Eactmaxₗᵥ, tCₗᵥ, TCₗᵥ, TRₗᵥ, V0ₗᵥ) = closed
        (; Epassᵣᵥ, Eactmaxᵣᵥ, tCᵣᵥ, TCᵣᵥ, TRᵣᵥ, V0ᵣᵥ) = closed
        (; Epassₗₐ, Eactmaxₗₐ, tCₗₐ, TCₗₐ, TRₗₐ, V0ₗₐ) = closed
        (; Epassᵣₐ, Eactmaxᵣₐ, tCᵣₐ, TCᵣₐ, TRᵣₐ, V0ᵣₐ) = closed
        # In the order of the external input: LV, RV, LA, RA, with the states [Vₗₐ, Vₗᵥ, Vᵣₐ, Vᵣᵥ, …].
        p = [
            E(Epassₗᵥ, Eactmaxₗᵥ, tCₗᵥ, TCₗᵥ, TRₗᵥ) * (u[2] - V0ₗᵥ),
            E(Epassᵣᵥ, Eactmaxᵣᵥ, tCᵣᵥ, TCᵣᵥ, TRᵣᵥ) * (u[4] - V0ᵣᵥ),
            E(Epassₗₐ, Eactmaxₗₐ, tCₗₐ, TCₗₐ, TRₗₐ) * (u[1] - V0ₗₐ),
            E(Epassᵣₐ, Eactmaxᵣₐ, tCᵣₐ, TCᵣₐ, TRᵣₐ) * (u[3] - V0ᵣₐ),
        ]
        @test allunique(p)
        rates(model, input) = (du = zero(u); Thunderbolt.lumped_driver!(du, u, t, input, model); du)
        expected = rates(closed, Float64[])
        flags = (:lv_pressure_given, :rv_pressure_given, :la_pressure_given, :ra_pressure_given)
        for external in ([1], [2], [3], [4], [2, 4], [1, 3], [1, 2, 3, 4])
            model = RSAFDQ2022LumpedCicuitModel(; (flags[i] => false for i in external)...)
            @test Thunderbolt.num_unknown_pressures(model) == length(external)
            @test rates(model, p[external]) == expected
        end
    end

    @testset "The circuit is an ODE function with named states" begin
        model = RSAFDQ2022LumpedCicuitModel()
        f = SciMLBase.ODEFunction(model)
        @test f isa SciMLBase.ODEFunction
        @test SII.variable_index(f, :Vₗᵥ) == 2

        u0 = zeros(Thunderbolt.num_states(model))
        Thunderbolt.default_initial_state!(u0, model)
        variables = Thunderbolt.solution_variables(f)
        @test [Thunderbolt.variable_name(v) for v in variables] == collect(Thunderbolt.state_symbols(model))
        @test [v.default for v in variables] == u0

        tspan = (0.0, 100.0)
        reference = solve(
            SciMLBase.ODEProblem(
                (du, u, p, t) -> Thunderbolt.lumped_driver!(du, u, t, Float64[], p),
                u0,
                tspan,
                model,
            ),
            Tsit5(),
        )
        sol = solve(SciMLBase.ODEProblem(f, u0, tspan), Tsit5())
        @test sol.u[end] == reference.u[end]
    end

    @testset "The external pressures of the function are a buffer" begin
        model = RSAFDQ2022LumpedCicuitModel(; lv_pressure_given = false)
        f = SciMLBase.ODEFunction(model)
        u = zeros(Thunderbolt.num_states(model))
        Thunderbolt.default_initial_state!(u, model)
        du = similar(u)
        expected = similar(u)

        Thunderbolt.external_pressures(f) .= 7.0
        f(du, u, SciMLBase.NullParameters(), 0.0)
        Thunderbolt.lumped_driver!(expected, u, 0.0, [7.0], model)
        @test du == expected
    end
end
