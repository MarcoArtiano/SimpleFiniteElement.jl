using Test
using SimpleFiniteElement

# Experimental orders of convergence of errors on meshes refined by a factor of 2
eoc(errors) = log2.(errors[1:(end - 1)] ./ errors[2:end])

@testset "SimpleFiniteElement.jl" begin
    @testset "CartesianMesh1D" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 4)
        @test nelements(mesh) == 4
        @test nnodes(mesh) == 5
        @test mesh.element_nodes[:, 2] == [2, 3]
        @test mesh.dx ≈ 0.25
    end

    @testset "LagrangeBasis" begin
        basis = LagrangeBasis(polydeg = 1)
        @test basis.mass_matrix ≈ [2 1; 1 2] ./ 6
        @test basis.stiffness_matrix ≈ [1 -1; -1 1]
        @test_throws ArgumentError LagrangeBasis(polydeg = 2)
        @test LagrangeBasis(polydeg = 1, nodes = EquidistantNodes()).nodes == [0, 1]
    end

    @testset "Poisson: convergence in space" begin
        solution_exact(x) = sinpi(x) + x
        source(x) = pi^2 * sinpi(x)
        errors = map((8, 16, 32, 64)) do n_elements
            mesh = CartesianMesh1D(0.0, 1.0; n_elements)
            u = solve_poisson(mesh, LagrangeBasis(polydeg = 1), source;
                              boundary_conditions = (x_neg = Dirichlet(solution_exact),
                                                     x_pos = Dirichlet(solution_exact)))
            return maximum(abs, u .- solution_exact.(mesh.coordinates))
        end
        @test all(>(1.9), eoc(collect(errors)))
    end

    @testset "Poisson: two boundary conditions are required" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 4)
        @test_throws TypeError solve_poisson(mesh, LagrangeBasis(polydeg = 1), sinpi;
                                             boundary_conditions = Dirichlet(sinpi))
    end

    @testset "Stiffness term is allocation-free" begin
        mesh = CartesianMesh1D(0.0, 1.0; n_elements = 16)
        basis = LagrangeBasis(polydeg = 1)
        local_cache = SimpleFiniteElement.create_local_cache(basis)
        u = sinpi.(mesh.coordinates)
        r = zero(u)
        SimpleFiniteElement.add_stiffness_term!(r, u, 1, mesh, basis, local_cache)
        @test (@allocated SimpleFiniteElement.add_stiffness_term!(r, u, 1, mesh, basis,
                                                                  local_cache)) == 0
    end
end
