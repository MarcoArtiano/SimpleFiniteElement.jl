# Nodal values are stored element by element: `u[l, element]` is the value at the local
# node `l` of the element. A node shared by two elements has one copy in each of them.

"""
    node_coordinates(mesh, basis)

The coordinates `x[l, element]` of the local node `l` of every element.
"""
function node_coordinates(mesh::CartesianMesh1D, basis)
    (; coordinates, dx) = mesh
    x = FixedSizeArrayDims{eltype(coordinates)}(undef,
                                                (Val(nnodes(basis)), nelements(mesh)))
    for element in eachelement(mesh), l in eachnode(basis)
        x[l, element] = coordinates[element] + dx * basis.nodes[l]
    end
    return x
end

"""
    direct_stiffness_summation!(u, mesh)

Replace both copies of every node shared by two elements by their sum.
"""
function direct_stiffness_summation!(u, mesh::CartesianMesh1D)
    last_node = size(u, 1)
    for element in 2:nelements(mesh)
        # The last node of the left neighbor and the first node of `element` coincide
        sum_copies = u[last_node, element - 1] + u[1, element]
        u[last_node, element - 1] = sum_copies
        u[1, element] = sum_copies
    end
    return nothing
end

# Inner product of the nodal values that counts each shared node once. The two copies
# of a shared node must be equal, e.g., after `direct_stiffness_summation!`.
function inner_product(a, b, mesh::CartesianMesh1D)
    result = dot(a, b)
    for element in 2:nelements(mesh)
        result -= a[1, element] * b[1, element]
    end
    return result
end
