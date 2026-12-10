using Documenter
using SimpleFiniteElement

makedocs(;
         modules = [SimpleFiniteElement],
         sitename = "SimpleFiniteElement.jl",
         format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true",
                                  mathengine = MathJax3()),
         pages = ["Home" => "index.md",
                  "The finite element method in 1D" => "fem_1d.md",
                  "The finite element method in 2D" => "fem_2d.md",
                  "Reference" => "reference.md"],
         checkdocs = :exports)

deploydocs(repo = "github.com/MarcoArtiano/SimpleFiniteElement.jl",
           devbranch = "main",
           push_preview = true)
