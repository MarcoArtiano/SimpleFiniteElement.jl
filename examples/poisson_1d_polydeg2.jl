using SimpleFiniteElement

# Poisson equation -u'' = f on [0, 1] with the exact solution u(x) = sin(π x) + x,
# i.e., f(x) = π² sin(π x), u(0) = 0, and u(1) = 1.

solution_exact(x) = sinpi(x) + x
source_terms(x) = pi^2 * sinpi(x)

mesh = CartesianMesh1D(0.0, 1.0; n_elements = 16)

# Quadratic elements: three nodes per element, at 0, 1/2, and 1 on [0, 1]
basis = LagrangeBasis(polydeg = 2)

boundary_conditions = (x_neg = Dirichlet(solution_exact), x_pos = Dirichlet(solution_exact))

u = solve_poisson(mesh, basis; source_terms, boundary_conditions)

x = node_coordinates(mesh, basis)
error_max = maximum(abs, u .- solution_exact.(x))
println("Poisson with polydeg = 2, ", nelements(mesh),
        " elements: maximum nodal error = ", error_max)
