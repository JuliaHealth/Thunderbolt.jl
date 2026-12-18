using Test
using Thunderbolt
using OrdinaryDiffEqOperatorSplitting
using LinearAlgebra
using LinearSolve
using OrderedCollections
using StaticArrays
using FerriteInterfaceElements

const T = Thunderbolt

# Locations of the transmembrane potential's dofs, for checking analytical initialisation.
function dof_coordinates(form, φsym)
    dh = form.functions[1].dh
    return T.evaluate_coefficient_at_dof_locations(CartesianCoordinateSystem(dh.grid), dh, φsym)
end

# A 2D box with a monodomain model on it. `ion` and `coords` are what the individual tests vary.
function ep_form(;
    ion = T.FHNModel(),
    n = 4,
    mesh = generate_mesh(Quadrilateral, (n, n), Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0))),
    coords = :cartesian,
    φsym = :φₘ,
    ssym = :s,
)
    cs = coords === :cartesian ? CartesianCoordinateSystem(mesh) : coords
    model = MonodomainModel(
        ConstantCoefficient(1.0),
        ConstantCoefficient(1.0),
        ConstantCoefficient(SymmetricTensor{2, 2, Float64}((1.0e-4, 0.0, 1.0e-4))),
        T.NoStimulationProtocol(),
        ion,
        cs,
        φsym,
        ssym,
    )
    form = semidiscretize(
        ReactionDiffusionSplit(model),
        FiniteElementDiscretization(Dict(φsym => LagrangeCollection{1}())),
        mesh,
    )
    return mesh, form
end

@testset "Solution variables" begin
    @testset "Publishing and lookup" begin
        mesh, form = ep_form()
        @test Set(solution_variable_names(form)) == Set([:φₘ, :s])
        @test T.validate_solution_variables(form)

        ndofsφ = ndofs(form.functions[1].dh)
        @test length(solution_indices(form, :φₘ)) == ndofsφ
        # FitzHugh-Nagumo has one recovery state, so `:s` covers one value per point.
        @test length(solution_indices(form, :s)) == ndofsφ

        # An unknown name has to say what *is* available rather than fail obscurely.
        err = try
            solution_variable(form, :nope)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("φₘ", err.msg) && occursin("nope", err.msg)
    end

    @testset "Round trip through the three kinds" begin
        mesh, form = ep_form()
        u = create_initial_condition(form)

        setvariable!(u, form, :φₘ, x -> x[1])
        setvariable!(u, form, :s, 0.25)
        @test getvariable(u, form, :φₘ) ≈ [x[1] for x in dof_coordinates(form, :φₘ)]
        @test all(==(0.25), getvariable(u, form, :s))

        # The do-block form is the same call.
        setvariable!(u, form, :s) do x
            x[2]
        end
        @test getvariable(u, form, :s) ≈ [x[2] for x in dof_coordinates(form, :φₘ)]
    end

    @testset "The transmembrane potential may sit at any state index" begin
        # `ParametrizedAlievPanfilovModel` keeps the potential at index 2 of 2, so a heat problem wired
        # to `1:ndofs` would silently solve on the recovery variable instead.
        mesh, form = ep_form(ion = T.AlievPanfilovModel())
        ndofsφ = ndofs(form.functions[1].dh)
        @test T.transmembranepotential_index(T.AlievPanfilovModel()) == 2
        @test solution_indices(form, :φₘ) == collect((ndofsφ+1):(2*ndofsφ))
        # ... and the split's own heat index set has to agree with the descriptor.
        @test collect(form.solution_indices[1]) == solution_indices(form, :φₘ)

        _, form1 = ep_form(ion = T.FHNModel())
        @test solution_indices(form1, :φₘ) == collect(1:ndofs(form1.functions[1].dh))
    end

    @testset "Custom transmembrane potential name" begin
        mesh, form = ep_form(φsym = :V, ssym = :w)
        @test Set(solution_variable_names(form)) == Set([:V, :w])
        # The cell model's own vocabulary is untouched: it still calls its states (:φₘ, :s).
        @test T.state_symbols(T.FHNModel()) == (:φₘ, :s)
        u = create_initial_condition(form)
        setvariable!(u, form, :V, 1.5)
        @test all(==(1.5), getvariable(u, form, :V))
    end

    @testset "Defaults come from the cell model" begin
        # `default_initial_state` had no consumer before; now it is what seeds a solution vector.
        mesh, form = ep_form(ion = T.ParametrizedPCG2019Model{Float64}())
        u = create_initial_condition(form)
        expected = T.default_initial_state(T.ParametrizedPCG2019Model{Float64}())
        @test all(≈(expected[1]), getvariable(u, form, :φₘ))
        # `variable_indices` is point major, so the flat view reshapes to (ncomponents, npoints).
        s = reshape(getvariable(u, form, :s), 6, :)
        for j = 1:6
            @test all(≈(expected[j+1]), @view s[j, :])
        end
    end

    @testset "A global variable carries its default" begin
        v = Thunderbolt.GlobalVariable(:V, 2, 1.5)
        u = zeros(3)
        Thunderbolt.default_initial_condition!(u, v)
        @test u == [0.0, 1.5, 0.0]

        w = Thunderbolt.translate(v, 4:6)
        @test Thunderbolt.variable_indices(w) == 5:5
        @test w.default == 1.5
        @test Thunderbolt.GlobalVariable(:p, 1).default == 0.0
    end

    @testset "Single state of a local state variable" begin
        ion = T.ParametrizedPCG2019Model{Float64}()
        mesh, form = ep_form(; ion)
        u = create_initial_condition(form)
        expected = T.default_initial_state(ion)
        f = solution_indices(form, :s, :f)
        @test length(f) == ndofs(form.functions[1].dh)
        @test all(≈(expected[4]), u[f])
        # One entry per point, in point order -- which is the dof order of the potential.
        @test solution_indices(form, :s, :φₘ) == solution_indices(form, :φₘ)
        @test_throws ErrorException solution_indices(form, :s, :nope)
        @test_throws ErrorException solution_indices(form, :φₘ, :f)

        outer = GenericSplitFunction((T.NullFunction(3), form), (1:3, 4:(3+solution_size(form))))
        @test solution_indices(outer, :s, :f) == f .+ 3
    end

    @testset "Layout agrees with the solver cache" begin
        # The descriptor derives the state layout independently of `setup_solver_cache`; if the two ever
        # disagree, a solution vector written by name would be read back scrambled by the solver.
        mesh, form = ep_form(ion = T.ParametrizedPCG2019Model{Float64}())
        odefun = form.functions[2]
        cache = T.setup_solver_cache(odefun, ForwardEulerCellSolver(), 0.0)
        points = T.solution_variable(form, :s).points
        u = zeros(solution_size(form))
        uₙmat = reshape(view(u, odefun.associated_states), size(cache.uₙmat))
        for (k, j) in ((1, 1), (3, 4), (T.npoints(points), 7))
            fill!(u, 0.0)
            uₙmat[k, j] = 1.0
            @test u[T.state_range(points, k)[j]] == 1.0
        end
    end

    @testset "Nested splits and tree-wide uniqueness" begin
        mesh, form = ep_form()
        n = solution_size(form)
        outer = GenericSplitFunction((form, T.NullFunction(3)), (1:n, (n+1):(n+3)))

        # Every symbol resolves to the same place whether asked at the root or at the inner node.
        @test Set(solution_variable_names(outer)) == Set([:φₘ, :s])
        @test solution_indices(outer, :φₘ) == solution_indices(form, :φₘ)
        @test solution_indices(outer, :s) == solution_indices(form, :s)
        @test T.validate_solution_variables(outer)

        # Initialisation composes through the nesting without clobbering the sibling block.
        u = create_initial_condition(outer)
        setvariable!(u, outer, :s, 0.75)
        @test all(==(0.75), getvariable(u, outer, :s))
        @test all(iszero, u[(n+1):(n+3)])

        # Two unrelated problems publishing the same field symbol is a modelling error, not something to
        # resolve silently by precedence.
        _, other = ep_form()
        clash = GenericSplitFunction((form, other), (1:n, 1:n))
        @test_throws ErrorException solution_variables(clash)
    end

    @testset "Subdomains with different cell models" begin
        grid = generate_grid(Quadrilateral, (8, 8), Vec{2}((-1.0, -1.0)), Vec{2}((1.0, 1.0)))
        addcellset!(grid, "Fast", x -> norm(x, Inf) ≤ 0.5)
        addcellset!(grid, "Slow", setdiff(OrderedSet(1:getncells(grid)), getcellset(grid, "Fast")))
        mesh = to_mesh(insert_interfaces(grid, ["Fast", "Slow"]))
        coeff = ConstantCoefficient(SymmetricTensor{2, 2, Float64}((1.0e-4, 0, 1.0e-4)))

        # Different state counts (2 vs 7), different transmembrane potential indices (1 vs 1), and
        # different coordinate systems per subdomain -- none of which a single stride could describe.
        models = Dict(
            "Fast" => MonodomainModel(
                ConstantCoefficient(1.0),
                ConstantCoefficient(1.0),
                coeff,
                T.NoStimulationProtocol(),
                T.FHNModel(),
                CellIndexCoordinateSystem(),
                :φₘ,
                :sfast,
            ),
            "Slow" => MonodomainModel(
                ConstantCoefficient(1.0),
                ConstantCoefficient(1.0),
                coeff,
                T.NoStimulationProtocol(),
                T.ParametrizedPCG2019Model{Float64}(),
                CartesianCoordinateSystem(mesh),
                :φₘ,
                :sslow,
            ),
            "interfaces" => InterfaceDiffusionModel(ConstantCoefficient(1.0), :φₘ, :φₘi),
        )
        form = semidiscretize(
            ReactionDiffusionSplit(models),
            FiniteElementDiscretization(
                Dict(
                    :φₘ => LagrangeCollection{1}(),
                    :φₘi => T.InterfaceCollection(LagrangeCollection{1}()),
                ),
            ),
            mesh,
        )

        @test Set(solution_variable_names(form)) == Set([:φₘ, :sfast, :sslow])
        @test T.validate_solution_variables(form)

        # Each subdomain sees its own coordinate type.
        @test eltype(T.solution_variable(form, :sfast).coordinates) === Int
        @test eltype(T.solution_variable(form, :sslow).coordinates) <: Vec

        # The heat index set is exactly the transmembrane potential slots, and it is ordered by dof of the
        # heat problem rather than by the order the subdomain dictionary happens to iterate in.
        dh = form.functions[1].dh
        @test length(solution_indices(form, :φₘ)) == ndofs(dh)
        @test collect(form.solution_indices[1]) == solution_indices(form, :φₘ)

        # Writing one subdomain's state must not touch the other's.
        u = create_initial_condition(form)
        before = copy(getvariable(u, form, :sslow))
        setvariable!(u, form, :sfast, -1.0)
        @test all(==(-1.0), getvariable(u, form, :sfast))
        @test getvariable(u, form, :sslow) == before
    end
end

@testset "Named cell inputs" begin
    cartesian(mesh) = CartesianCoordinateSystem(mesh)

    @testset "One subdomain" begin
        mesh = generate_mesh(Quadrilateral, (4, 4), Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0)))
        stretch = DofFieldCoefficient(mesh, :λ => LagrangeCollection{1}())
        fill!(stretch.values, 1.0)
        inputs = (; x = cartesian(mesh), λ = stretch, a = ConstantCoefficient(2))
        _, form = ep_form(; mesh, coords = inputs)
        x = form.functions[2].x
        coords = dof_coordinates(form, :φₘ)

        @test length(x) == length(coords)
        @test x[3] === (x = coords[3], λ = 1.0, a = 2)
        @test isbitstype(eltype(x))

        # The cell reads the current values of a `DofFieldCoefficient`.
        stretch.values[3] = 1.2
        @test x[3].λ == 1.2
        @test x[4].λ == 1.0

        # A spatial initializer is handed what the cell is handed.
        u = create_initial_condition(form)
        setvariable!(u, form, :s, p -> p.λ + p.x[1])
        @test getvariable(u, form, :s) ≈ [p.λ + p.x[1] for p in x]
    end

    @testset "A dof field needs the interpolation of the transmembrane potential" begin
        mesh = generate_mesh(Quadrilateral, (4, 4), Vec{2}((0.0, 0.0)), Vec{2}((1.0, 1.0)))
        stretch = DofFieldCoefficient(mesh, :λ => LagrangeCollection{2}())
        @test_throws ErrorException ep_form(; mesh, coords = (; λ = stretch))
    end

    @testset "Subdomains with different inputs" begin
        grid = generate_grid(Quadrilateral, (8, 8), Vec{2}((-1.0, -1.0)), Vec{2}((1.0, 1.0)))
        addcellset!(grid, "Fast", x -> norm(x, Inf) ≤ 0.5)
        addcellset!(grid, "Slow", setdiff(OrderedSet(1:getncells(grid)), getcellset(grid, "Fast")))
        mesh = to_mesh(insert_interfaces(grid, ["Fast", "Slow"]))
        stretch = DofFieldCoefficient(mesh, :λ => LagrangeCollection{1}(); subdomains = ["Fast"])
        fill!(stretch.values, 1.0)
        monodomain(ion, inputs, ssym) = MonodomainModel(
            ConstantCoefficient(1.0),
            ConstantCoefficient(1.0),
            ConstantCoefficient(SymmetricTensor{2, 2, Float64}((1.0e-4, 0, 1.0e-4))),
            T.NoStimulationProtocol(),
            ion,
            inputs,
            :φₘ,
            ssym,
        )
        models = Dict(
            "Fast" => monodomain(
                T.StretchActivatedAlievPanfilovModel(),
                (; x = cartesian(mesh), λ = stretch),
                :sfast,
            ),
            "Slow" => monodomain(T.FHNModel(), CellIndexCoordinateSystem(), :sslow),
            "interfaces" => InterfaceDiffusionModel(ConstantCoefficient(1.0), :φₘ, :φₘi),
        )
        form = semidiscretize(
            ReactionDiffusionSplit(models),
            FiniteElementDiscretization(
                Dict(
                    :φₘ => LagrangeCollection{1}(),
                    :φₘi => T.InterfaceCollection(LagrangeCollection{1}()),
                ),
            ),
            mesh,
        )
        fast = only(f for f in form.functions[2].functions if f.name === :sfast)
        slow = only(f for f in form.functions[2].functions if f.name === :sslow)
        @test eltype(slow.x) === Int
        @test all(p -> norm(p.x, Inf) ≤ 0.5 + 1e-12 && p.λ == 1.0, fast.x)

        # Stretching the fast subdomain depolarizes its cells.
        stretch.values .= 1.2
        @test all(p -> p.λ == 1.2, fast.x)
        u = create_initial_condition(form)
        integrator = init(
            OperatorSplittingProblem(form, u, (0.0, 0.1)),
            LieTrotterGodunov((
                BackwardEulerSolver(inner_solver = KrylovJL_CG()),
                ForwardEulerCellSolver(),
            ));
            dt = 0.01,
            verbose = false,
        )
        solve!(integrator)
        φ = getvariable(integrator.u, form, :φₘ)
        fastdofs = T.collect_dofs_on_subdomain(form.functions[1].dh, mesh, "Fast")
        @test all(>(0), φ[collect(fastdofs)])
    end
end
