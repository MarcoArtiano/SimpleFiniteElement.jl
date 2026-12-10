"""
    EquidistantNodes()

The `polydeg + 1` equidistant nodes `0, 1 / polydeg, ..., 1` on the reference element
`[0, 1]`.
"""
struct EquidistantNodes end

"""
    LagrangeBasis(RealT = Float64; polydeg, nodes = EquidistantNodes())

The nodal basis of the Lagrange polynomials of degree `polydeg` through the `nodes` on
the reference element `[0, 1]`. Three degrees are implemented:
- `polydeg = 1` (linear): the nodes `0, 1` and the basis functions `ψ₁(ξ) = 1 - ξ` and
  `ψ₂(ξ) = ξ`,
- `polydeg = 2` (quadratic): the nodes `0, 1/2, 1` and the basis functions
  `ψ₁(ξ) = (1 - ξ) (1 - 2ξ)`, `ψ₂(ξ) = 4ξ (1 - ξ)` and `ψ₃(ξ) = ξ (2ξ - 1)`,
- `polydeg = 3` (cubic): the nodes `0, 1/3, 2/3, 1` and the basis functions
  `ψ₁(ξ) = (1 - ξ) (1 - 3ξ) (2 - 3ξ) / 2`, `ψ₂(ξ) = 9ξ (1 - ξ) (2 - 3ξ) / 2`,
  `ψ₃(ξ) = 9ξ (1 - ξ) (3ξ - 1) / 2` and `ψ₄(ξ) = ξ (3ξ - 1) (3ξ - 2) / 2`.

It stores the reference matrices
- `mass_matrix[i, j] = ∫₀¹ ψⱼ ψᵢ dξ`,
- `stiffness_matrix[i, j] = ∫₀¹ ψⱼ' ψᵢ' dξ`.

On an element of length `dx`, the element mass matrix is `dx * mass_matrix` and
the element stiffness matrix is `stiffness_matrix / dx`.
"""
struct LagrangeBasis{RealT <: Real, NodesVector <: AbstractVector{RealT},
                     LocalMatrix <: AbstractMatrix{RealT}}
    nodes::NodesVector
    mass_matrix::LocalMatrix
    stiffness_matrix::LocalMatrix
end

function LagrangeBasis(RealT::Type = Float64; polydeg,
                       nodes::EquidistantNodes = EquidistantNodes())
    if polydeg == 1
        reference_nodes = (0, 1)
        reference_mass_matrix = [2 1; 1 2] // 6
        reference_stiffness_matrix = [1 -1; -1 1]
    elseif polydeg == 2
        reference_nodes = (0, 1 // 2, 1)
        reference_mass_matrix = [4 2 -1; 2 16 2; -1 2 4] // 30
        reference_stiffness_matrix = [7 -8 1; -8 16 -8; 1 -8 7] // 3
    elseif polydeg == 3
        reference_nodes = (0, 1 // 3, 2 // 3, 1)
        reference_mass_matrix = [128 99 -36 19
                                 99 648 -81 -36
                                 -36 -81 648 99
                                 19 -36 99 128] // 1680
        reference_stiffness_matrix = [148 -189 54 -13
                                      -189 432 -297 54
                                      54 -297 432 -189
                                      -13 54 -189 148] // 40
    else
        throw(ArgumentError("only `polydeg = 1`, `2`, and `3` are implemented, " *
                            "got `polydeg = $polydeg`"))
    end
    n_nodes = polydeg + 1

    node_coordinates = FixedSizeArrayDims{RealT}(undef, (Val(n_nodes),))
    node_coordinates .= reference_nodes

    mass_matrix = FixedSizeArrayDims{RealT}(undef, (Val(n_nodes), Val(n_nodes)))
    mass_matrix .= reference_mass_matrix

    stiffness_matrix = FixedSizeArrayDims{RealT}(undef, (Val(n_nodes), Val(n_nodes)))
    stiffness_matrix .= reference_stiffness_matrix

    return LagrangeBasis(node_coordinates, mass_matrix, stiffness_matrix)
end

nnodes(basis::LagrangeBasis) = size(basis.mass_matrix, 1)
eachnode(basis::LagrangeBasis) = Base.OneTo(nnodes(basis))
