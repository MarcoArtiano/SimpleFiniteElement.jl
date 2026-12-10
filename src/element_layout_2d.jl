# Nodal values are stored element by element: `u[i, j, element]` is the value at the local
# node `(i, j)` of the element, where `i` counts in x and `j` in y. A node on an edge
# shared by two elements has two copies, and a vertex shared by four elements has four.

function check_nodal_values(u, mesh::CartesianMesh2D, n_nodes = size(u, 1))
    if size(u) != (n_nodes, n_nodes, nelements(mesh))
        throw(DimensionMismatch("expected an array of size " *
                                "$((n_nodes, n_nodes, nelements(mesh))), got $(size(u))"))
    end
    return nothing
end

function allocate_nodal_values(mesh::CartesianMesh2D, basis)
    return FixedSizeArrayDims{eltype(mesh.coordinates_x)}(undef,
                                                         (Val(nnodes(basis)),
                                                          Val(nnodes(basis)),
                                                          nelements(mesh)))
end

"""
    node_coordinates(mesh::CartesianMesh2D, basis)

The coordinates `x[i, j, element]` and `y[i, j, element]` of the local node `(i, j)` of
every element, returned as `(x, y)`.
"""
function node_coordinates(mesh::CartesianMesh2D, basis)
    (; coordinates_x, coordinates_y, dx, dy) = mesh
    x = allocate_nodal_values(mesh, basis)
    y = allocate_nodal_values(mesh, basis)
    @inbounds for ey in 1:nelements_y(mesh), ex in 1:nelements_x(mesh)
        element = element_index(ex, ey, mesh)
        for j in eachnode(basis), i in eachnode(basis)
            x[i, j, element] = coordinates_x[ex] + dx * basis.nodes[i]
            y[i, j, element] = coordinates_y[ey] + dy * basis.nodes[j]
        end
    end
    return x, y
end

"""
    direct_stiffness_summation!(u, mesh::CartesianMesh2D)

Replace all copies of every node shared by several elements by their sum.

The summation runs first over the interfaces in x and then over the interfaces in y. At
a vertex shared by four elements, the first pass sums the copies pairwise in x and the
second pass adds the two pairwise sums in y, so that all four copies hold the total.
"""
function direct_stiffness_summation!(u, mesh::CartesianMesh2D)
    @boundscheck check_nodal_values(u, mesh)
    last_node = size(u, 1)

    # Interfaces in x: the right edge of `left_element` is the left edge of `right_element`
    @inbounds for ey in 1:nelements_y(mesh), ex in 1:(nelements_x(mesh) - 1)
        left_element = element_index(ex, ey, mesh)
        right_element = element_index(ex + 1, ey, mesh)
        for j in 1:last_node
            sum_copies = u[last_node, j, left_element] + u[1, j, right_element]
            u[last_node, j, left_element] = sum_copies
            u[1, j, right_element] = sum_copies
        end
    end

    # Interfaces in y: the upper edge of `lower_element` is the lower edge of
    # `upper_element`
    @inbounds for ey in 1:(nelements_y(mesh) - 1), ex in 1:nelements_x(mesh)
        lower_element = element_index(ex, ey, mesh)
        upper_element = element_index(ex, ey + 1, mesh)
        for i in 1:last_node
            sum_copies = u[i, last_node, lower_element] + u[i, 1, upper_element]
            u[i, last_node, lower_element] = sum_copies
            u[i, 1, upper_element] = sum_copies
        end
    end

    return nothing
end

# Inner product of the nodal values that counts each node once. All copies of a shared
# node must be equal, e.g., after `direct_stiffness_summation!`. Each element counts its
# nodes except its last column and row, which belong to its right and upper neighbors;
# the elements at the right and upper boundary also count their last column or row.
function inner_product(a, b, mesh::CartesianMesh2D)
    @boundscheck begin
        check_nodal_values(a, mesh)
        check_nodal_values(b, mesh)
    end
    last_node = size(a, 1)
    result = zero(eltype(a))
    @inbounds for ey in 1:nelements_y(mesh), ex in 1:nelements_x(mesh)
        element = element_index(ex, ey, mesh)
        i_last = ex == nelements_x(mesh) ? last_node : last_node - 1
        j_last = ey == nelements_y(mesh) ? last_node : last_node - 1
        for j in 1:j_last, i in 1:i_last
            result += a[i, j, element] * b[i, j, element]
        end
    end
    return result
end
