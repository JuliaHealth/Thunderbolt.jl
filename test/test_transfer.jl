using Test, Thunderbolt, Tensors
import Thunderbolt: to_mesh
@testset "Transfer Opeartors" begin
    source_mesh = Thunderbolt.generate_simple_disc_mesh(Quadrilateral, 40)

    target_mesh = generate_mesh(Triangle, (10, 11))
    target_mesh_nonmatching = generate_mesh(Triangle, (40, 44), Vec((-2.0, -2.0)), Vec((2.0, 2.0)))
    cells_hole = Set{Int}()
    cells_remaining = Set{Int}()
    for cc in CellIterator(target_mesh.grid)
        if all(norm.(getcoordinates(cc)) .≤ 1)
            push!(cells_hole, cellid(cc))
        else
            push!(cells_remaining, cellid(cc))
        end
    end

    @testset "Nodal Intergrid Interpolation on Matching Grids" begin
        source_dh = DofHandler(source_mesh)
        add!(source_dh, :z, Lagrange{RefQuadrilateral, 1}())
        add!(source_dh, :u, Lagrange{RefQuadrilateral, 2}())
        add!(source_dh, :v, Lagrange{RefQuadrilateral, 3}())
        close!(source_dh)

        source_u = ones(ndofs(source_dh))
        apply_analytical!(source_u, source_dh, :v, x->-norm(x))
        apply_analytical!(source_u, source_dh, :z, x -> norm(x))

        target_dh = DofHandler(target_mesh)
        target_sdh_hole = SubDofHandler(target_dh, cells_hole)
        add!(target_sdh_hole, :v, Lagrange{RefTriangle, 2}())
        add!(target_sdh_hole, :w, Lagrange{RefTriangle, 1}())
        close!(target_dh)

        v_range = dof_range(target_dh.subdofhandlers[1], :v)
        w_range = dof_range(target_dh.subdofhandlers[1], :w)

        op = Thunderbolt.NodalIntergridInterpolation(source_dh, target_dh, :v)
        target_u = [NaN for i = 1:ndofs(target_dh)]
        Thunderbolt.transfer!(target_u, op, source_u)
        cvv = CellValues(QuadratureRule{RefTriangle}(1), Lagrange{RefTriangle, 2}())
        for cc in CellIterator(target_dh.subdofhandlers[1])
            Ferrite.reinit!(cvv, cc)
            dofs_v = @view celldofs(cc)[v_range]
            dofs_w = @view celldofs(cc)[w_range]
            for qp in QuadratureIterator(cvv)
                x = Thunderbolt.spatial_coordinate(
                    Lagrange{RefTriangle, 1}(),
                    qp.ξ,
                    getcoordinates(cc),
                )
                @test function_value(cvv, qp, target_u[dofs_v]) ≈ -norm(x) atol=3e-1
                @test all(isnan.(target_u[dofs_w]))
            end
        end

        op = Thunderbolt.NodalIntergridInterpolation(source_dh, target_dh, :z, :w)
        target_u = [NaN for i = 1:ndofs(target_dh)]
        Thunderbolt.transfer!(target_u, op, source_u)
        cvw = CellValues(QuadratureRule{RefTriangle}(1), Lagrange{RefTriangle, 1}())
        for cc in CellIterator(target_dh.subdofhandlers[1])
            Ferrite.reinit!(cvw, cc)
            dofs_v = @view celldofs(cc)[v_range]
            dofs_w = @view celldofs(cc)[w_range]
            for qp in QuadratureIterator(cvw)
                x = Thunderbolt.spatial_coordinate(
                    Lagrange{RefTriangle, 1}(),
                    qp.ξ,
                    getcoordinates(cc),
                )
                @test all(isnan.(target_u[dofs_v]))
                @test function_value(cvw, qp, target_u[dofs_w]) ≈ norm(x) atol=3e-1
            end
        end
    end

    target_grid_nonmatching = generate_grid(Triangle, (40, 44), Vec((-2.0, -2.0)), Vec((2.0, 2.0)))
    addcellset!(target_grid_nonmatching, "hole", x->norm(x) ≤ 1.0)
    addcellset!(target_grid_nonmatching, "remaining", x->norm(x) ≥ 1.0)
    target_mesh_nonmatching = to_mesh(target_grid_nonmatching)

    @testset "Nodal Intergrid Interpolation on Non-Matching Grids" begin
        source_dh = DofHandler(source_mesh)
        add!(source_dh, :z, Lagrange{RefQuadrilateral, 1}())
        add!(source_dh, :u, Lagrange{RefQuadrilateral, 2}())
        add!(source_dh, :v, Lagrange{RefQuadrilateral, 3}())
        close!(source_dh)

        source_u = ones(ndofs(source_dh))
        apply_analytical!(source_u, source_dh, :v, x->-norm(x))
        apply_analytical!(source_u, source_dh, :z, x -> norm(x))

        # "remaining" is registered first on purpose, so that the transferred-to subdomain is
        # `SubDofHandler` 2 and `subdomains_to` therefore differs from the source index set
        # `1:length(source_dh.subdofhandlers)`. Registering "hole" first makes the two index sets
        # coincide, and a construction that confuses them passes anyway.
        target_dh = DofHandler(target_mesh_nonmatching)
        target_sdh_remaining =
            SubDofHandler(target_dh, getcellset(target_mesh_nonmatching, "remaining"))
        add!(target_sdh_remaining, :v, Lagrange{RefTriangle, 2}())
        add!(target_sdh_remaining, :w, Lagrange{RefTriangle, 1}())
        target_sdh_hole = SubDofHandler(target_dh, getcellset(target_mesh_nonmatching, "hole"))
        add!(target_sdh_hole, :v, Lagrange{RefTriangle, 2}())
        add!(target_sdh_hole, :w, Lagrange{RefTriangle, 1}())
        close!(target_dh)

        v_range = dof_range(target_sdh_hole, :v)
        w_range = dof_range(target_sdh_hole, :w)

        target_sdhids = Thunderbolt.get_subdofhandler_indices_on_subdomains(target_dh, ["hole"])

        op = Thunderbolt.NodalIntergridInterpolation(
            source_dh,
            target_dh,
            :v,
            :v;
            subdomains_to = target_sdhids,
        )
        target_u = [NaN for i = 1:ndofs(target_dh)]
        Thunderbolt.transfer!(target_u, op, source_u)
        cvv = CellValues(QuadratureRule{RefTriangle}(1), Lagrange{RefTriangle, 2}())
        for cc in CellIterator(target_sdh_hole)
            Ferrite.reinit!(cvv, cc)
            dofs_v = @view celldofs(cc)[v_range]
            dofs_w = @view celldofs(cc)[w_range]
            for qp in QuadratureIterator(cvv)
                x = Thunderbolt.spatial_coordinate(
                    Lagrange{RefTriangle, 1}(),
                    qp.ξ,
                    getcoordinates(cc),
                )
                @test function_value(cvv, qp, target_u[dofs_v]) ≈ -norm(x) atol=3e-1
                @test all(isnan.(target_u[dofs_w]))
            end
        end

        op = Thunderbolt.NodalIntergridInterpolation(
            source_dh,
            target_dh,
            :z,
            :w;
            subdomains_to = target_sdhids,
        )
        target_u = [NaN for i = 1:ndofs(target_dh)]
        Thunderbolt.transfer!(target_u, op, source_u)
        cvw = CellValues(QuadratureRule{RefTriangle}(1), Lagrange{RefTriangle, 1}())
        for cc in CellIterator(target_sdh_hole)
            Ferrite.reinit!(cvw, cc)
            dofs_v = @view celldofs(cc)[v_range]
            dofs_w = @view celldofs(cc)[w_range]
            for qp in QuadratureIterator(cvw)
                x = Thunderbolt.spatial_coordinate(
                    Lagrange{RefTriangle, 1}(),
                    qp.ξ,
                    getcoordinates(cc),
                )
                @test all(isnan.(target_u[dofs_v]))
                @test function_value(cvw, qp, target_u[dofs_w]) ≈ norm(x) atol=3e-1
            end
        end
    end
end

@testset "Fiber stretch transfer" begin
    corners = (Vec((0.0, 0.0, 0.0)), Vec((2.0, 1.0, 1.0)))
    mesh_from = generate_mesh(Hexahedron, (4, 2, 2), corners...)
    mesh_to = generate_mesh(Tetrahedron, (5, 3, 3), corners...)

    dh_from = DofHandler(mesh_from)
    Thunderbolt.add_subdomain!(dh_from, :d => LagrangeCollection{1}()^3)
    close!(dh_from)
    dh_to = DofHandler(mesh_to)
    Thunderbolt.add_subdomain!(dh_to, :φₘ => LagrangeCollection{1}())
    close!(dh_to)

    e₁, e₂, e₃ = Vec((1.0, 0.0, 0.0)), Vec((0.0, 1.0, 0.0)), Vec((0.0, 0.0, 1.0))
    u = zeros(ndofs(dh_from))
    λ = fill(NaN, ndofs(dh_to))

    @testset "Homogeneous deformation along $f" for (f, s, n, λref) in
                                                    ((e₁, e₂, e₃, 1.1), (e₂, e₁, e₃, 0.98))
        microstructure = ConstantCoefficient(OrthotropicMicrostructure(f, s, n))
        op = FiberStretchTransfer(dh_from, :d, microstructure, dh_to, :φₘ)
        apply_analytical!(u, dh_from, :d, x -> Vec((0.1x[1], -0.02x[2], 0.0)))
        Thunderbolt.transfer!(λ, op, u)
        @test all(≈(λref), λ)
        # A rigid body translation does not stretch.
        apply_analytical!(u, dh_from, :d, x -> Vec((0.3, 0.2, 0.1)))
        Thunderbolt.transfer!(λ, op, u)
        @test all(≈(1.0), λ)
    end

    @testset "Inhomogeneous deformation" begin
        microstructure = ConstantCoefficient(OrthotropicMicrostructure(e₁, e₂, e₃))
        op = FiberStretchTransfer(dh_from, :d, microstructure, dh_to, :φₘ)
        apply_analytical!(u, dh_from, :d, x -> Vec((0.05x[1]^2, 0.0, 0.0)))
        Thunderbolt.transfer!(λ, op, u)
        λref = zeros(ndofs(dh_to))
        apply_analytical!(λref, dh_to, :φₘ, x -> 1 + 0.1x[1])
        # The projection is first order accurate at the boundary: the error there is the stretch
        # increment over half a source element.
        @test 0.01 < maximum(abs, λ .- λref) < 0.1 * 0.5 / 2 + 1e-10
    end
end

@testset "Parameter synchronizer" begin
    u = collect(10.0:10.0:60.0)

    @testset "Copy into a buffer" begin
        buffer = zeros(2)
        sync = ParameterSynchronizer(buffer, [5, 2], CopyTransfer())
        Thunderbolt._synchronize_parameters!(u, nothing, sync)
        @test buffer == [50.0, 20.0]
    end

    @testset "Copy into the parameters of the child" begin
        child = (; p = zeros(4))
        sync = ParameterSynchronizer(ChildParameters([3, 1]), [5, 2], CopyTransfer())
        Thunderbolt._synchronize_parameters!(u, child, sync)
        @test child.p == [20.0, 0.0, 50.0, 0.0]
    end

    @testset "Several synchronizers of one child" begin
        a, b = zeros(1), zeros(1)
        syncs = (
            ParameterSynchronizer(a, [1], CopyTransfer()),
            ParameterSynchronizer(b, [6], CopyTransfer()),
        )
        Thunderbolt._synchronize_parameters!(u, nothing, syncs)
        @test (a, b) == ([10.0], [60.0])
    end
end
