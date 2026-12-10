using Test
using SimpleFiniteElement

# Experimental orders of convergence of errors on meshes refined by a factor of 2
eoc(errors) = log2.(errors[1:(end - 1)] ./ errors[2:end])

@testset "SimpleFiniteElement.jl" begin
    @testset "CartesianMesh1D" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 4)
        @test nelements(mesh) == 4
        @test length(mesh.coordinates) == 5
        @test mesh.dx ≈ 0.25
    end

    @testset "LagrangeBasis" begin
        basis = LagrangeBasis(polydeg = 1)
        @test basis.mass_matrix ≈ [2 1; 1 2] ./ 6
        @test basis.stiffness_matrix ≈ [1 -1; -1 1]
        @test_throws ArgumentError LagrangeBasis(polydeg = 4)
        @test LagrangeBasis(polydeg = 1, nodes = EquidistantNodes()).nodes == [0, 1]

        basis = LagrangeBasis(polydeg = 2)
        @test basis.nodes == [0, 0.5, 1]
        @test basis.mass_matrix ≈ [4 2 -1; 2 16 2; -1 2 4] ./ 30
        @test basis.stiffness_matrix ≈ [7 -8 1; -8 16 -8; 1 -8 7] ./ 3
        # ∫₀¹ 1 dξ = 1, and ∫₀¹ ξ' ψᵢ' dξ = ψᵢ(1) - ψᵢ(0)
        @test sum(basis.mass_matrix) ≈ 1
        @test basis.stiffness_matrix * basis.nodes ≈ [-1, 0, 1]

        basis = LagrangeBasis(polydeg = 3)
        @test basis.nodes ≈ [0, 1 / 3, 2 / 3, 1]
        # ∫₀¹ ψᵢ dξ are the weights of Simpson's 3/8 rule
        @test vec(sum(basis.mass_matrix, dims = 2)) ≈ [1, 3, 3, 1] ./ 8
        @test basis.stiffness_matrix * basis.nodes ≈ [-1, 0, 0, 1]
    end

    @testset "Arrays of the wrong size are rejected" begin
        (; calc_stiffness_term!, direct_stiffness_summation!) = SimpleFiniteElement
        (; inner_product) = SimpleFiniteElement
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 4)
        basis = LagrangeBasis(polydeg = 1)
        @test_throws DimensionMismatch direct_stiffness_summation!(zeros(2, 3), mesh)
        @test_throws DimensionMismatch calc_stiffness_term!(zeros(2, 4), zeros(3, 4), 1,
                                                            mesh, basis)
        mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (2, 2))
        @test_throws DimensionMismatch inner_product(zeros(2, 2, 4), zeros(2, 2, 3), mesh)
        @test_throws DimensionMismatch calc_stiffness_term!(zeros(2, 2, 4), zeros(2, 3, 4),
                                                            1, mesh, basis)
    end

    @testset "Element layout" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 4)
        basis = LagrangeBasis(polydeg = 1)
        x = node_coordinates(mesh, basis)
        @test size(x) == (2, 4)
        @test x[:, 2] ≈ [0.25, 0.5]

        # Each copy of a shared node holds the sum of both copies after the summation
        u = ones(size(x))
        SimpleFiniteElement.direct_stiffness_summation!(u, mesh)
        @test u == [1 2 2 2; 2 2 2 1]

        # Each shared node is counted once
        @test SimpleFiniteElement.inner_product(ones(size(x)), ones(size(x)), mesh) == 5
    end

    @testset "Poisson: convergence in space" begin
        solution_exact(x) = sinpi(x) + x
        source_terms(x) = pi^2 * sinpi(x)
        errors = map((8, 16, 32, 64)) do n_elements
            mesh = CartesianMesh1D(0.0, 1.0; n_elements)
            basis = LagrangeBasis(polydeg = 1)
            u = solve_poisson(mesh, basis; source_terms,
                              boundary_conditions = (x_neg = Dirichlet(solution_exact),
                                                     x_pos = Dirichlet(solution_exact)))
            return maximum(abs, u .- solution_exact.(node_coordinates(mesh, basis)))
        end
        @test all(>(1.9), eoc(collect(errors)))
    end

    @testset "Poisson: convergence in space with polydeg = 2" begin
        solution_exact(x) = sinpi(x) + x
        source_terms(x) = pi^2 * sinpi(x)
        errors = map((4, 8, 16, 32)) do n_elements
            mesh = CartesianMesh1D(0.0, 1.0; n_elements)
            basis = LagrangeBasis(polydeg = 2)
            u = solve_poisson(mesh, basis; source_terms,
                              boundary_conditions = (x_neg = Dirichlet(solution_exact),
                                                     x_pos = Dirichlet(solution_exact)))
            return maximum(abs, u .- solution_exact.(node_coordinates(mesh, basis)))
        end
        @test all(>(3.5), eoc(collect(errors)))
    end

    @testset "Poisson: convergence in space with polydeg = 3" begin
        solution_exact(x) = sinpi(x) + x
        source_terms(x) = pi^2 * sinpi(x)
        errors = map((2, 4, 8, 16)) do n_elements
            mesh = CartesianMesh1D(0.0, 1.0; n_elements)
            basis = LagrangeBasis(polydeg = 3)
            u = solve_poisson(mesh, basis; source_terms,
                              boundary_conditions = (x_neg = Dirichlet(solution_exact),
                                                     x_pos = Dirichlet(solution_exact)))
            return maximum(abs, u .- solution_exact.(node_coordinates(mesh, basis)))
        end
        @test all(>(3.5), eoc(collect(errors)))
    end

    @testset "Poisson: the solution is continuous" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 8)
        u = solve_poisson(mesh, LagrangeBasis(polydeg = 1);
                          source_terms = x -> pi^2 * sinpi(x),
                          boundary_conditions = (x_neg = Dirichlet(x -> 0.0),
                                                 x_pos = Dirichlet(x -> 1.0)))
        @test u[end, 1:(end - 1)] == u[begin, 2:end]
    end

    @testset "Poisson: two boundary conditions are required" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 4)
        @test_throws TypeError solve_poisson(mesh, LagrangeBasis(polydeg = 1);
                                             source_terms = sinpi,
                                             boundary_conditions = Dirichlet(sinpi))
    end

    @testset "Element loop and summation are allocation-free" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 16)
        basis = LagrangeBasis(polydeg = 1)
        u = sinpi.(node_coordinates(mesh, basis))
        du = zero(u)
        SimpleFiniteElement.calc_stiffness_term!(du, u, 1, mesh, basis)
        SimpleFiniteElement.direct_stiffness_summation!(du, mesh)
        @test (@allocated SimpleFiniteElement.calc_stiffness_term!(du, u, 1, mesh,
                                                                  basis)) == 0
        @test (@allocated SimpleFiniteElement.direct_stiffness_summation!(du, mesh)) == 0
        SimpleFiniteElement.rhs!(du, u, mesh, basis, sinpi)
        @test (@allocated SimpleFiniteElement.rhs!(du, u, mesh, basis, sinpi)) == 0
    end

    @testset "CartesianMesh2D" begin
        mesh = CartesianMesh2D((0.0, 0.0), (1.0, 2.0); n_elements = (4, 2))
        @test nelements(mesh) == 8
        @test mesh.dx ≈ 0.25
        @test mesh.dy ≈ 1.0
        @test SimpleFiniteElement.element_index(2, 2, mesh) == 6
    end

    @testset "Element layout 2D" begin
        mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (2, 2))
        basis = LagrangeBasis(polydeg = 1)
        x, y = node_coordinates(mesh, basis)
        @test size(x) == (2, 2, 4)
        @test x[:, :, 4] ≈ [0.5 0.5; 1.0 1.0]
        @test y[:, :, 4] ≈ [0.5 1.0; 0.5 1.0]

        # The corner of the domain has one copy, a node on an interior edge two, and
        # the vertex in the center four
        u = ones(size(x))
        SimpleFiniteElement.direct_stiffness_summation!(u, mesh)
        @test u[1, 1, 1] == 1
        @test u[2, 1, 1] == 2
        @test u[2, 2, 1] == u[1, 2, 2] == u[2, 1, 3] == u[1, 1, 4] == 4

        # Each of the 3 × 3 nodes is counted once
        @test SimpleFiniteElement.inner_product(ones(size(x)), ones(size(x)), mesh) == 9
    end

    @testset "Poisson 2D: convergence in space" begin
        solution_exact(x, y) = sinpi(x) * sinpi(y) + x + y
        source_terms(x, y) = 2 * pi^2 * sinpi(x) * sinpi(y)
        boundary_conditions = (x_neg = Dirichlet(solution_exact),
                               x_pos = Dirichlet(solution_exact),
                               y_neg = Dirichlet(solution_exact),
                               y_pos = Dirichlet(solution_exact))
        errors = map((8, 16, 32)) do n
            mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (n, n))
            basis = LagrangeBasis(polydeg = 1)
            u = solve_poisson(mesh, basis; source_terms, boundary_conditions)
            x, y = node_coordinates(mesh, basis)
            return maximum(abs, u .- solution_exact.(x, y))
        end
        @test all(>(1.9), eoc(collect(errors)))

        errors = map((4, 8, 16)) do n
            mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (n, n))
            basis = LagrangeBasis(polydeg = 2)
            u = solve_poisson(mesh, basis; source_terms, boundary_conditions)
            x, y = node_coordinates(mesh, basis)
            return maximum(abs, u .- solution_exact.(x, y))
        end
        @test all(>(3.5), eoc(collect(errors)))

        errors = map((2, 4, 8)) do n
            mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (n, n))
            basis = LagrangeBasis(polydeg = 3)
            u = solve_poisson(mesh, basis; source_terms, boundary_conditions)
            x, y = node_coordinates(mesh, basis)
            return maximum(abs, u .- solution_exact.(x, y))
        end
        @test all(>(3.5), eoc(collect(errors)))
    end

    @testset "Poisson 2D: the solution is continuous" begin
        mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (4, 3))
        g = Dirichlet((x, y) -> x + y)
        u = solve_poisson(mesh, LagrangeBasis(polydeg = 1);
                          source_terms = (x, y) -> 1.0,
                          boundary_conditions = (x_neg = g, x_pos = g, y_neg = g,
                                                 y_pos = g))
        # Copies across the interfaces in x and in y are equal
        for ey in 1:3, ex in 1:3
            left = SimpleFiniteElement.element_index(ex, ey, mesh)
            right = SimpleFiniteElement.element_index(ex + 1, ey, mesh)
            @test u[end, :, left] == u[begin, :, right]
        end
        for ey in 1:2, ex in 1:4
            lower = SimpleFiniteElement.element_index(ex, ey, mesh)
            upper = SimpleFiniteElement.element_index(ex, ey + 1, mesh)
            @test u[:, end, lower] == u[:, begin, upper]
        end
    end

    @testset "Element loop and summation are allocation-free in 2D" begin
        mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (4, 4))
        basis = LagrangeBasis(polydeg = 1)
        x, y = node_coordinates(mesh, basis)
        u = zero(x)
        u .= sinpi.(x) .* sinpi.(y)
        du = zero(u)
        source_terms(x, y) = sinpi(x) * sinpi(y)
        SimpleFiniteElement.rhs!(du, u, mesh, basis, source_terms)
        @test (@allocated SimpleFiniteElement.rhs!(du, u, mesh, basis, source_terms)) == 0
    end
end
