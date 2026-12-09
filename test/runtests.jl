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
        @test_throws ArgumentError LagrangeBasis(polydeg = 2)
        @test LagrangeBasis(polydeg = 1, nodes = EquidistantNodes()).nodes == [0, 1]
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
end
