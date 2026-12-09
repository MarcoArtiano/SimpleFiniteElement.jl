"""
    CartesianMesh1D(x_min, x_max; n_elements)

A uniform mesh of the interval `[x_min, x_max]` with `n_elements` elements of length `dx`.
The nodes are `coordinates` and the elements are `[coordinates[k], coordinates[k + 1]]`.

`element_nodes[l, k]` is the global index of the local node `l` of the element `k`.
"""
struct CartesianMesh1D{RealT <: Real, Coordinates <: AbstractVector{RealT},
                       ElementNodes <: AbstractMatrix{Int}}
    coordinates::Coordinates
    element_nodes::ElementNodes
    dx::RealT
end

function CartesianMesh1D(x_min, x_max; n_elements)
    coordinates = FixedSizeVector(range(x_min, x_max; length = n_elements + 1))
    element_nodes = FixedSizeArrayDims{Int}(undef, (Val(2), n_elements))
    for element in 1:n_elements
        element_nodes[1, element] = element
        element_nodes[2, element] = element + 1
    end
    dx = (x_max - x_min) / n_elements
    return CartesianMesh1D(coordinates, element_nodes, dx)
end

nelements(mesh::CartesianMesh1D) = size(mesh.element_nodes, 2)
eachelement(mesh::CartesianMesh1D) = Base.OneTo(nelements(mesh))
nnodes(mesh::CartesianMesh1D) = length(mesh.coordinates)
eachnode(mesh::CartesianMesh1D) = Base.OneTo(nnodes(mesh))
