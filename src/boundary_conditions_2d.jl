# The boundary nodes are the first column (`x_neg`) of the elements with `ex = 1`, the
# last column (`x_pos`) of the elements with `ex = nx`, the first row (`y_neg`) of the
# elements with `ey = 1`, and the last row (`y_pos`) of the elements with `ey = ny`.
# All copies of a boundary node lie in these columns and rows.

# Overwrite the boundary entries of `u` by the boundary values. At a corner, the boundary
# condition of the side in y is applied last.
function set_boundary_values!(u, mesh::CartesianMesh2D, basis, boundary_conditions)
    @boundscheck check_nodal_values(u, mesh, nnodes(basis))
    (; x_neg, x_pos, y_neg, y_pos) = boundary_conditions
    (; coordinates_x, coordinates_y, dx, dy) = mesh
    nx, ny = nelements_x(mesh), nelements_y(mesh)
    last_node = nnodes(basis)
    x_min, x_max = first(coordinates_x), last(coordinates_x)
    y_min, y_max = first(coordinates_y), last(coordinates_y)

    @inbounds for ey in 1:ny, j in eachnode(basis)
        y = coordinates_y[ey] + dy * basis.nodes[j]
        u[1, j, element_index(1, ey, mesh)] = x_neg.boundary_value_function(x_min, y)
        u[last_node, j, element_index(nx, ey, mesh)] = x_pos.boundary_value_function(x_max,
                                                                                     y)
    end
    @inbounds for ex in 1:nx, i in eachnode(basis)
        x = coordinates_x[ex] + dx * basis.nodes[i]
        u[i, 1, element_index(ex, 1, mesh)] = y_neg.boundary_value_function(x, y_min)
        u[i, last_node, element_index(ex, ny, mesh)] = y_pos.boundary_value_function(x,
                                                                                     y_max)
    end
    return nothing
end

# Set the boundary entries of `v` to zero, e.g., for residuals
function set_boundary_zero!(v, mesh::CartesianMesh2D)
    @boundscheck check_nodal_values(v, mesh)
    nx, ny = nelements_x(mesh), nelements_y(mesh)
    last_node = size(v, 1)
    @inbounds for ey in 1:ny, j in 1:last_node
        v[1, j, element_index(1, ey, mesh)] = 0
        v[last_node, j, element_index(nx, ey, mesh)] = 0
    end
    @inbounds for ex in 1:nx, i in 1:last_node
        v[i, 1, element_index(ex, 1, mesh)] = 0
        v[i, last_node, element_index(ex, ny, mesh)] = 0
    end
    return nothing
end
