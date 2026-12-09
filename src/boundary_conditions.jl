# Abstract supertype of all boundary conditions
abstract type AbstractBoundaryCondition end

"""
    Dirichlet(boundary_value_function)

The Dirichlet boundary condition `u(x) = boundary_value_function(x)` on a boundary
node with the coordinate `x`. The boundary value does not depend on time.
"""
struct Dirichlet{F} <: AbstractBoundaryCondition
    boundary_value_function::F
end

# Global indices of the boundary nodes of a 1D mesh
function boundary_nodes(mesh::CartesianMesh1D)
    return (x_neg = first(eachnode(mesh)), x_pos = last(eachnode(mesh)))
end

# Overwrite the boundary entries of `u` by the boundary values
function set_boundary_values!(u, mesh::CartesianMesh1D, boundary_conditions)
    for (boundary, node) in pairs(boundary_nodes(mesh))
        (; boundary_value_function) = boundary_conditions[boundary]
        u[node] = boundary_value_function(mesh.coordinates[node])
    end
    return u
end

# Set the boundary entries of `v` to zero, e.g., for residuals
function set_boundary_zero!(v, mesh::CartesianMesh1D)
    for node in boundary_nodes(mesh)
        v[node] = zero(eltype(v))
    end
    return v
end
