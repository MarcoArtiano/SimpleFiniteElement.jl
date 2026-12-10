# Nodal values are stored element by element: `u[i, element]` is the value at the local
# node `i` of the element. A node shared by two elements has one copy in each of them.

# Throw an error unless `u` has `n_nodes` values for every element, i.e., unless all
# indices of the loops over the nodes and elements are inbounds
function check_nodal_values(u, mesh::CartesianMesh1D, n_nodes = size(u, 1))
    if size(u) != (n_nodes, nelements(mesh))
        throw(DimensionMismatch("expected an array of size $((n_nodes, nelements(mesh))), " *
                                "got $(size(u))"))
    end
    return nothing
end

function allocate_nodal_values(mesh::CartesianMesh1D, basis)
    return FixedSizeArrayDims{eltype(mesh.coordinates)}(undef,
                                                       (Val(nnodes(basis)),
                                                        nelements(mesh)))
end

"""
    node_coordinates(mesh, basis)

The coordinates `x[i, element]` of the local node `i` of every element.
"""
function node_coordinates(mesh::CartesianMesh1D, basis)
    (; coordinates, dx) = mesh
    x = allocate_nodal_values(mesh, basis)
    @inbounds for element in eachelement(mesh), i in eachnode(basis)
        x[i, element] = coordinates[element] + dx * basis.nodes[i]
    end
    return x
end

"""
    direct_stiffness_summation!(u, mesh)

Replace both copies of every node shared by two elements by their sum.
"""
function direct_stiffness_summation!(u, mesh::CartesianMesh1D)
    @boundscheck check_nodal_values(u, mesh)
    last_node = size(u, 1)
    @inbounds for interface in 1:(nelements(mesh) - 1)
        left_element = interface
        right_element = interface + 1
        sum_copies = u[last_node, left_element] + u[1, right_element]
        u[last_node, left_element] = sum_copies
        u[1, right_element] = sum_copies
    end
    return nothing
end

# Inner product of the nodal values that counts each shared node once. The two copies
# of a shared node must be equal, e.g., after `direct_stiffness_summation!`.
function inner_product(a, b, mesh::CartesianMesh1D)
    @boundscheck begin
        check_nodal_values(a, mesh)
        check_nodal_values(b, mesh)
    end
    result = dot(a, b)
    @inbounds for interface in 1:(nelements(mesh) - 1)
        right_element = interface + 1
        result -= a[1, right_element] * b[1, right_element]
    end
    return result
end
