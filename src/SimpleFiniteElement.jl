module SimpleFiniteElement

using FixedSizeArrays: FixedSizeArrays, FixedSizeArrayDims, FixedSizeVector
using LinearAlgebra: dot

include("meshes/cartesian_mesh_1d.jl")
include("basis/lagrange_basis.jl")
include("element_layout.jl")
include("boundary_conditions.jl")
include("local_operators.jl")
include("poisson.jl")

export CartesianMesh1D, nelements, eachelement
export LagrangeBasis, EquidistantNodes, nnodes, eachnode
export node_coordinates
export Dirichlet
export solve_poisson

end # module
