# Typed exception hierarchy for BiodiversityMetrics.

"""
    BiodiversityError <: Exception

Abstract root exception type for all domain, phylogenetic, ordination, and extension errors
raised by `BiodiversityMetrics.jl`.
"""
abstract type BiodiversityError <: Exception end

"""
    CommunityDomainError(parameter, value, detail)

Thrown when an abundance vector, community matrix, diversity order `q`, similarity matrix,
trait table, or indicator input lies outside the valid mathematical domain.
"""
struct CommunityDomainError <: BiodiversityError
    parameter::Symbol
    value::Any
    detail::String
    function CommunityDomainError(parameter::Symbol, value, detail::AbstractString)
        return new(parameter, value, String(detail))
    end
end

function Base.showerror(io::IO, e::CommunityDomainError)
    print(io, "CommunityDomainError(", e.parameter, " = ", repr(e.value), "): ", e.detail)
    return nothing
end

"""
    PhylogenyError(operation, detail)

Thrown when a Newick tree string is malformed, a phylogenetic tree violates topological or
branch-length invariants, or community species labels cannot be matched to tree tips.
"""
struct PhylogenyError <: BiodiversityError
    operation::Symbol
    detail::String
    function PhylogenyError(operation::Symbol, detail::AbstractString)
        return new(operation, String(detail))
    end
end

function Base.showerror(io::IO, e::PhylogenyError)
    print(io, "PhylogenyError(", e.operation, "): ", e.detail)
    return nothing
end

"""
    OrdinationError(method, detail)

Thrown when an ordination or permutation test (`fit_pca`, `fit_pcoa`, `fit_nmds`, `fit_rda`,
`fit_cca`, `permanova`) receives degenerate, incompatible, or insufficient-rank inputs.
"""
struct OrdinationError <: BiodiversityError
    method::Symbol
    detail::String
    function OrdinationError(method::Symbol, detail::AbstractString)
        return new(method, String(detail))
    end
end

function Base.showerror(io::IO, e::OrdinationError)
    print(io, "OrdinationError(", e.method, "): ", e.detail)
    return nothing
end

"""
    MissingBiodiversityExtensionError(operation, package, detail="")

Thrown when an optional weak-dependency bridge (`DecisionAnalysis`,
`EcologicalDistributionModels`, `ModelProvenance`, or `ResilienceCore`) is called before
the corresponding package has been loaded with `using`.
"""
struct MissingBiodiversityExtensionError <: BiodiversityError
    operation::Symbol
    package::Symbol
    detail::String
    function MissingBiodiversityExtensionError(
            operation::Symbol, package::Symbol,
            detail::AbstractString = ""
        )
        msg = isempty(detail) ?
            "load `$package` (`using $package`) before calling `$operation`" :
            String(detail)
        return new(operation, package, msg)
    end
end

function Base.showerror(io::IO, e::MissingBiodiversityExtensionError)
    print(
        io, "MissingBiodiversityExtensionError(", e.operation, " requires ", e.package,
        "): ", e.detail
    )
    return nothing
end
