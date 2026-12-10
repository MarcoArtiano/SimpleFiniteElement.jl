using SimpleFiniteElement

# Poisson equation -Δu = f on [0, 1]² with the exact solution
# u(x, y) = sin(π x) sin(π y) + x + y, i.e., f(x, y) = 2π² sin(π x) sin(π y).

solution_exact(x, y) = sinpi(x) * sinpi(y) + x + y
source_terms(x, y) = 2 * pi^2 * sinpi(x) * sinpi(y)

mesh = CartesianMesh2D((0.0, 0.0), (1.0, 1.0); n_elements = (16, 16))

# Biquadratic (Q2) elements: 3 × 3 nodes per element
basis = LagrangeBasis(polydeg = 2)

boundary_conditions = (x_neg = Dirichlet(solution_exact),
                       x_pos = Dirichlet(solution_exact),
                       y_neg = Dirichlet(solution_exact),
                       y_pos = Dirichlet(solution_exact))

u = solve_poisson(mesh, basis; source_terms, boundary_conditions)

x, y = node_coordinates(mesh, basis)
error_max = maximum(abs, u .- solution_exact.(x, y))
println("Poisson 2D with polydeg = 2, ", nelements(mesh),
        " elements: maximum nodal error = ", error_max)
