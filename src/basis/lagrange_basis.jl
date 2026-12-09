"""
    EquidistantNodes()

The `polydeg + 1` equidistant nodes `0, 1 / polydeg, ..., 1` on the reference element
`[0, 1]`.
"""
struct EquidistantNodes end

"""
    LagrangeBasis(RealT = Float64; polydeg, nodes = EquidistantNodes())

The nodal basis of the Lagrange polynomials of degree `polydeg` through the `nodes` on
the reference element `[0, 1]`. Only `polydeg = 1` is implemented: the nodes are `0`
and `1` and the basis functions are `ψ₁(ξ) = 1 - ξ` and `ψ₂(ξ) = ξ`.

It stores the reference matrices
- `mass_matrix[i, j] = ∫₀¹ ψⱼ ψᵢ dξ`,
- `stiffness_matrix[i, j] = ∫₀¹ ψⱼ' ψᵢ' dξ`.

On an element of length `h`, the element mass matrix is `h * mass_matrix` and
the element stiffness matrix is `stiffness_matrix / h`.
"""
struct LagrangeBasis{RealT <: Real, NodesVector <: AbstractVector{RealT},
                     LocalMatrix <: AbstractMatrix{RealT}}
    nodes::NodesVector
    mass_matrix::LocalMatrix
    stiffness_matrix::LocalMatrix
end

function LagrangeBasis(RealT::Type = Float64; polydeg,
                       nodes::EquidistantNodes = EquidistantNodes())
    if polydeg != 1
        throw(ArgumentError("only `polydeg = 1` is implemented, got `polydeg = $polydeg`"))
    end

    node_coordinates = FixedSizeArrayDims{RealT}(undef, (Val(2),))
    node_coordinates .= (0, 1)

    mass_matrix = FixedSizeArrayDims{RealT}(undef, (Val(2), Val(2)))
    mass_matrix .= [2 1; 1 2] ./ 6

    stiffness_matrix = FixedSizeArrayDims{RealT}(undef, (Val(2), Val(2)))
    stiffness_matrix .= [1 -1; -1 1]

    return LagrangeBasis(node_coordinates, mass_matrix, stiffness_matrix)
end

nnodes(basis::LagrangeBasis) = size(basis.mass_matrix, 1)
eachnode(basis::LagrangeBasis) = Base.OneTo(nnodes(basis))
polydeg(basis::LagrangeBasis) = nnodes(basis) - 1

function Base.show(io::IO, basis::LagrangeBasis)
    print(io, "LagrangeBasis(polydeg = ", polydeg(basis), ")")
end
