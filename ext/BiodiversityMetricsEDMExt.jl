"""
    BiodiversityMetricsEDMExt

Weak-dependency extension bridging `BiodiversityMetrics.jl` and
`EcologicalDistributionModels.jl`: maps stacked `SpatialPrediction` species distribution
surfaces directly into spatial alpha/beta/gamma Hill-number maps
(`community_diversity_map`) and Baselga spatial beta-diversity decompositions
(`beta_diversity_from_sdm`).
"""
module BiodiversityMetricsEDMExt

using BiodiversityMetrics: CommunityDomainError, alpha_beta_gamma, baselga_beta,
    baselga_multisite, hill_number
using EcologicalDistributionModels: EnvironmentalGrid, SpatialPrediction
using Random: Xoshiro, shuffle!

"""
    SpatialDiversityMap

Immutable spatial diversity map produced by [`community_diversity_map`](@ref) from a stack
of `EcologicalDistributionModels.SpatialPrediction` surfaces.

Fields:
- `grid::EnvironmentalGrid`: shared spatial domain.
- `alpha_map::Matrix{Float64}`: per-cell Hill number ``{}^q D`` (`NaN` outside mask or in
  empty cells).
- `richness_map::Matrix{Float64}`: per-cell summed suitability / expected richness
  ``\\sum_s p_{c,s}`` (`NaN` outside mask).
- `mean_alpha::Float64`: landscape Jost alpha diversity ``{}^q D_\\alpha``.
- `beta::Float64`: landscape Jost multiplicative beta diversity ``{}^q D_\\beta``.
- `gamma::Float64`: landscape Jost gamma diversity ``{}^q D_\\gamma``.
- `q::Float64`: Hill-number order.
- `n_species::Int`: number of species surfaces stacked.
- `n_valid_cells::Int`: number of active (non-empty, unmasked) grid cells.
"""
struct SpatialDiversityMap
    grid::EnvironmentalGrid
    alpha_map::Matrix{Float64}
    richness_map::Matrix{Float64}
    mean_alpha::Float64
    beta::Float64
    gamma::Float64
    q::Float64
    n_species::Int
    n_valid_cells::Int
end

function Base.show(io::IO, ::MIME"text/plain", m::SpatialDiversityMap)
    println(
        io, "SpatialDiversityMap (", m.n_species, " species, ", m.n_valid_cells,
        " valid cells, q = ", round(m.q; digits = 3), "):"
    )
    println(
        io, "  alpha = ", round(m.mean_alpha; digits = 4), ", beta = ",
        round(m.beta; digits = 4), ", gamma = ", round(m.gamma; digits = 4)
    )
    return nothing
end

function _stack_sdm_predictions(
        preds::AbstractVector{<:SpatialPrediction},
        threshold::Float64
    )
    isempty(preds) &&
        throw(
        CommunityDomainError(
            :preds, preds,
            "at least one SpatialPrediction is required"
        )
    )
    g0 = preds[1].grid
    ny, nx = length(g0.ys), length(g0.xs)
    S = length(preds)
    for (k, pr) in enumerate(preds)
        pr.grid == g0 ||
            throw(
            CommunityDomainError(
                :preds, k,
                "SpatialPrediction $k has a different EnvironmentalGrid than prediction 1"
            )
        )
    end
    cell_coords = Tuple{Int, Int}[]
    for j in 1:nx, i in 1:ny
        g0.mask[i, j] || continue
        ok = true
        for s in 1:S
            v = preds[s].values[i, j]
            if !isfinite(v) || v < 0.0
                ok = false
                break
            end
        end
        ok && push!(cell_coords, (i, j))
    end
    isempty(cell_coords) &&
        throw(
        CommunityDomainError(
            :preds, 0,
            "no unmasked cells have finite nonnegative predictions across all species"
        )
    )
    M = Matrix{Float64}(undef, length(cell_coords), S)
    @inbounds for s in 1:S
        V = preds[s].values
        for (c, (i, j)) in enumerate(cell_coords)
            val = V[i, j]
            M[c, s] = val >= threshold ? val : 0.0
        end
    end
    return g0, cell_coords, M
end

function _community_diversity_map(
        preds::AbstractVector{<:SpatialPrediction};
        q::Real = 1.0, threshold::Real = 0.0,
        weights::Union{Symbol, AbstractVector{<:Real}} = :equal
    )
    th = Float64(threshold)
    (isfinite(th) && th >= 0.0) ||
        throw(
        CommunityDomainError(
            :threshold, threshold,
            "threshold must be finite and >= 0"
        )
    )
    grid, cell_coords, M = _stack_sdm_predictions(preds, th)
    ny, nx = length(grid.ys), length(grid.xs)
    alpha_map = fill(NaN, ny, nx)
    rich_map = fill(NaN, ny, nx)
    active_rows = Int[]
    for (c, (i, j)) in enumerate(cell_coords)
        row = view(M, c, :)
        rs = sum(row)
        rich_map[i, j] = rs
        if rs > 0.0
            alpha_map[i, j] = hill_number(row, q)
            push!(active_rows, c)
        end
    end
    isempty(active_rows) &&
        throw(
        CommunityDomainError(
            :threshold, threshold,
            "no cells exceed threshold across all species"
        )
    )
    M_act = M[active_rows, :]
    abg = alpha_beta_gamma(M_act, q; weights)
    return SpatialDiversityMap(
        grid, alpha_map, rich_map, abg.alpha, abg.beta, abg.gamma,
        Float64(q), length(preds), length(active_rows)
    )
end

function _beta_diversity_from_sdm(
        preds::AbstractVector{<:SpatialPrediction};
        family::Symbol = :sorensen, threshold::Real = 0.5,
        sample_cells::Union{Nothing, Integer} = nothing,
        seed::Integer = 1
    )
    th = Float64(threshold)
    (isfinite(th) && th >= 0.0) ||
        throw(
        CommunityDomainError(
            :threshold, threshold,
            "threshold must be finite and >= 0"
        )
    )
    _, cell_coords, M_raw = _stack_sdm_predictions(preds, 0.0)
    M = family === :bray_curtis ? M_raw : Float64.(M_raw .>= th)
    # Keep cells with at least one present/positive species
    active = findall(c -> sum(view(M, c, :)) > 0.0, axes(M, 1))
    length(active) >= 2 ||
        throw(
        CommunityDomainError(
            :threshold, threshold,
            "at least 2 occupied cells are required for spatial beta diversity"
        )
    )
    chosen = if sample_cells !== nothing && Int(sample_cells) < length(active)
        nc = Int(sample_cells)
        nc >= 2 || throw(ArgumentError("sample_cells must be >= 2, got $nc"))
        rng = Xoshiro(Int(seed))
        perm = copy(active)
        shuffle!(rng, perm)
        sort!(perm[1:nc])
    else
        active
    end
    M_sub = M[chosen, :]
    lbls = Symbol[
        Symbol("cell_", cell_coords[c][1], "_", cell_coords[c][2])
            for c in chosen
    ]
    pw = baselga_beta(M_sub; family, labels = lbls)
    ms = baselga_multisite(M_sub; family)
    return (; pairwise = pw, multisite = ms, cell_indices = [cell_coords[c] for c in chosen])
end

end # module BiodiversityMetricsEDMExt
