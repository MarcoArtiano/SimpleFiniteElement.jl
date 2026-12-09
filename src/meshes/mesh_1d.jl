"""
    Mesh1D(coordinates)
    Mesh1D(x_min, x_max; n_elements)

A mesh of the interval `[first(coordinates), last(coordinates)]` with the nodes
`coordinates` and the elements `[coordinates[k], coordinates[k + 1]]`.
The second constructor creates a uniform mesh with `n_elements` elements.

`element_nodes[l, k]` is the global index of the local node `l` of the element `k`.
"""
struct Mesh1D{RealT <: Real, Coordinates <: AbstractVector{RealT},
              ElementNodes <: AbstractMatrix{Int}}
    coordinates::Coordinates
    element_nodes::ElementNodes
end

function Mesh1D(coordinates::AbstractVector{<:Real})
    if !issorted(coordinates; lt = <=)
        throw(ArgumentError("the coordinates must be strictly increasing"))
    end
    n_elements = length(coordinates) - 1
    element_nodes = FixedSizeArrayDims{Int}(undef, (Val(2), n_elements))
    for element in 1:n_elements
        element_nodes[1, element] = element
        element_nodes[2, element] = element + 1
    end
    return Mesh1D(FixedSizeVector(coordinates), element_nodes)
end

function Mesh1D(x_min, x_max; n_elements)
    return Mesh1D(range(x_min, x_max; length = n_elements + 1))
end

nelements(mesh::Mesh1D) = size(mesh.element_nodes, 2)
eachelement(mesh::Mesh1D) = Base.OneTo(nelements(mesh))
nnodes(mesh::Mesh1D) = length(mesh.coordinates)
eachnode(mesh::Mesh1D) = Base.OneTo(nnodes(mesh))

function element_length(mesh::Mesh1D, element)
    (; coordinates, element_nodes) = mesh
    return coordinates[element_nodes[2, element]] - coordinates[element_nodes[1, element]]
end

function Base.show(io::IO, mesh::Mesh1D)
    print(io, "Mesh1D with ", nelements(mesh), " elements on [",
          first(mesh.coordinates), ", ", last(mesh.coordinates), "]")
end
