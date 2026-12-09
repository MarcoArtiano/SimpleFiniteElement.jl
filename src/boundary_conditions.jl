# Abstract supertype of all boundary conditions
abstract type AbstractBoundaryCondition end

"""
    Dirichlet(boundary_value_function)

The Dirichlet boundary condition `u = boundary_value_function(x)` in 1D or
`u = boundary_value_function(x, y)` in 2D at a boundary node with the coordinates `x` or
`(x, y)`. The boundary value does not depend on time.
"""
struct Dirichlet{F} <: AbstractBoundaryCondition
    boundary_value_function::F
end

# The left boundary node is the first node of the first element, `u[begin]`, and the
# right boundary node is the last node of the last element, `u[end]`.

# Overwrite the boundary entries of `u` by the boundary values
function set_boundary_values!(u, mesh::CartesianMesh1D, basis, boundary_conditions)
    (; x_neg, x_pos) = boundary_conditions
    u[begin] = x_neg.boundary_value_function(first(mesh.coordinates))
    u[end] = x_pos.boundary_value_function(last(mesh.coordinates))
    return nothing
end

# Set the boundary entries of `v` to zero, e.g., for residuals
function set_boundary_zero!(v, mesh::CartesianMesh1D)
    v[begin] = 0
    v[end] = 0
    return nothing
end
