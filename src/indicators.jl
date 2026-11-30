# Macro-ecological biodiversity indicators: Living Planet Index (Collen et al. 2009;
# McRae et al. 2017), IUCN Red List quantitative Criteria A & B (v3.1), EOO/AOO spatial
# range calculators, and Biodiversity Intactness Index (Scholes & Biggs 2005).

# ==============================================================================
# 1. Living Planet Index (Collen et al. 2009; McRae et al. 2017)
# ==============================================================================

"""
    LivingPlanetIndexResult

Immutable Living Planet Index time series ([`living_planet_index`](@ref); Collen et al.
2009; McRae et al. 2017) anchored at `index[1] == 1.0`, with optional bootstrap confidence
intervals. Implements `Tables.jl` row access.
"""
struct LivingPlanetIndexResult
    years::Vector{Int}
    index::Vector{Float64}
    mean_log10_change::Vector{Float64}
    n_populations::Vector{Int}
    lower::Union{Nothing,Vector{Float64}}
    upper::Union{Nothing,Vector{Float64}}
    weighted::Bool
    n_boot::Int
    conf::Float64
    boot_draws::Union{Nothing,Matrix{Float64}} # n_boot x n_years
end

function _prepare_lpi_series(series::AbstractMatrix, interpolate::Bool,
                             zero_offset::Float64)
    n_pop, n_yr = size(series)
    (n_pop >= 1 && n_yr >= 2) ||
        throw(CommunityDomainError(:series, size(series),
                                   "series must have >= 1 population and >= 2 years"))
    M = fill(NaN, n_pop, n_yr)
    for i in 1:n_pop
        pos_vals = Float64[]
        has_zero = false
        for t in 1:n_yr
            v = series[i, t]
            if _is_missing_val(v)
                M[i, t] = NaN
            else
                fv = Float64(v)
                (isfinite(fv) && fv >= 0.0) ||
                    throw(CommunityDomainError(:series, v,
                                               "population counts must be finite and >= 0 (or missing/NaN)"))
                M[i, t] = fv
                if fv > 0.0
                    push!(pos_vals, fv)
                else
                    has_zero = true
                end
            end
        end
        # Collen et al. (2009) zero adjustment: add 1% of mean positive value to series with zeros
        if has_zero && !isempty(pos_vals) && zero_offset > 0.0
            adj = zero_offset * mean(pos_vals)
            for t in 1:n_yr
                isnan(M[i, t]) || (M[i, t] += adj)
            end
        end
        # Log-linear interpolation across internal missing gaps (Collen et al. 2009)
        if interpolate
            obs_t = findall(t -> !isnan(M[i, t]) && M[i, t] > 0.0, 1:n_yr)
            for k in 1:(length(obs_t) - 1)
                t1 = obs_t[k]
                t2 = obs_t[k + 1]
                t2 - t1 <= 1 && continue
                v1 = M[i, t1]
                v2 = M[i, t2]
                for t in (t1 + 1):(t2 - 1)
                    frac = (t - t1) / (t2 - t1)
                    M[i, t] = v1 * (v2 / v1)^frac
                end
            end
        end
    end
    # Precompute annual log10(N_t / N_{t-1}) matrix (n_pop x (n_yr - 1))
    D = fill(NaN, n_pop, n_yr - 1)
    @inbounds for t in 2:n_yr, i in 1:n_pop
        v_prev = M[i, t - 1]
        v_curr = M[i, t]
        if !isnan(v_prev) && !isnan(v_curr) && v_prev > 0.0 && v_curr > 0.0
            D[i, t - 1] = log10(v_curr / v_prev)
        end
    end
    return D
end

function _compute_lpi_from_d(D::Matrix{Float64}, row_idx::Vector{Int},
                             groups::Union{Nothing,Vector{Symbol}},
                             gweights::Union{Nothing,Dict{Symbol,Float64}})
    n_steps = size(D, 2)
    n_yr = n_steps + 1
    dbar = zeros(Float64, n_yr)
    npop = zeros(Int, n_yr)
    idx = ones(Float64, n_yr)
    if groups === nothing
        for s in 1:n_steps
            acc = 0.0
            cnt = 0
            @inbounds for r in row_idx
                v = D[r, s]
                if !isnan(v)
                    acc += v
                    cnt += 1
                end
            end
            npop[s + 1] = cnt
            dbar[s + 1] = cnt > 0 ? acc / cnt : 0.0
            idx[s + 1] = idx[s] * (10.0^dbar[s + 1])
        end
    else
        uniq_g = collect(keys(gweights))
        for s in 1:n_steps
            w_num = 0.0
            w_den = 0.0
            tot_cnt = 0
            for g in uniq_g
                g_acc = 0.0
                g_cnt = 0
                @inbounds for r in row_idx
                    groups[r] === g || continue
                    v = D[r, s]
                    if !isnan(v)
                        g_acc += v
                        g_cnt += 1
                    end
                end
                if g_cnt > 0
                    wg = gweights[g]
                    w_num += wg * (g_acc / g_cnt)
                    w_den += wg
                    tot_cnt += g_cnt
                end
            end
            npop[s + 1] = tot_cnt
            dbar[s + 1] = w_den > 0.0 ? w_num / w_den : 0.0
            idx[s + 1] = idx[s] * (10.0^dbar[s + 1])
        end
    end
    npop[1] = count(r -> any(s -> !isnan(D[r, s]), 1:n_steps), row_idx)
    return idx, dbar, npop
end

"""
    living_planet_index(series::AbstractMatrix; years=nothing, groups=nothing,
                        group_weights=nothing, interpolate=true, zero_offset=0.01,
                        n_boot=0, seed=1, conf=0.95) -> LivingPlanetIndexResult

Compute the chain geometric-mean Living Planet Index (Collen et al. 2009, *Conservation
Biology* 23:317–327; McRae et al. 2017, *PLoS ONE* 12:e0169156) for a
`n_populations × n_years` abundance matrix `series` (allowing `missing` or `NaN`):

```math
I_1 = 1, \\qquad I_t = I_{t-1} \\cdot 10^{\\bar{d}_t}, \\qquad
d_{i, t} = \\log_{10}\\!\\left(\\frac{N_{i, t}}{N_{i, t-1}}\\right).
```

- When `groups` (per-population group labels) and optional `group_weights` (`Dict` or
  `NamedTuple`; default equal across groups) are supplied, computes the diversity-weighted
  LPI (McRae et al. 2017).
- When `n_boot > 0`, computes percentile bootstrap confidence intervals (resampling
  populations within groups when weighted) using seeded `Random.Xoshiro(seed)`.
"""
function living_planet_index(series::AbstractMatrix;
                             years::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                             groups::Union{Nothing,AbstractVector}=nothing,
                             group_weights=nothing, interpolate::Bool=true,
                             zero_offset::Real=0.01, n_boot::Integer=0, seed::Integer=1,
                             conf::Real=0.95)
    n_pop, n_yr = size(series)
    yrs = if years === nothing
        collect(1:n_yr)
    else
        length(years) == n_yr ||
            throw(ArgumentError("years length ($(length(years))) must match $n_yr columns"))
        Int[Int(y) for y in years]
    end
    zo = Float64(zero_offset)
    (isfinite(zo) && zo >= 0.0) ||
        throw(CommunityDomainError(:zero_offset, zero_offset, "zero_offset must be >= 0"))
    nb = Int(n_boot)
    nb >= 0 || throw(CommunityDomainError(:n_boot, n_boot, "n_boot must be >= 0"))
    cf = Float64(conf)
    (0.0 < cf < 1.0) ||
        throw(CommunityDomainError(:conf, conf, "conf must lie strictly in (0, 1)"))
    D = _prepare_lpi_series(series, interpolate, zo)
    gvec = nothing
    gdict = nothing
    weighted = false
    if groups !== nothing
        length(groups) == n_pop ||
            throw(ArgumentError("groups length ($(length(groups))) must match $n_pop populations"))
        gvec = Symbol[Symbol(g) for g in groups]
        uniq = unique(gvec)
        if group_weights === nothing
            gdict = Dict{Symbol,Float64}(g => 1.0 / length(uniq) for g in uniq)
        else
            gdict = Dict{Symbol,Float64}()
            for g in uniq
                val = if group_weights isa AbstractDict
                    haskey(group_weights, g) ? Float64(group_weights[g]) :
                    haskey(group_weights, String(g)) ? Float64(group_weights[String(g)]) :
                    throw(ArgumentError("missing weight for group :$g"))
                elseif group_weights isa NamedTuple
                    hasproperty(group_weights, g) ? Float64(getproperty(group_weights, g)) :
                    throw(ArgumentError("missing weight for group :$g"))
                else
                    throw(ArgumentError("group_weights must be a Dict or NamedTuple"))
                end
                (isfinite(val) && val > 0.0) ||
                    throw(CommunityDomainError(:group_weights, val,
                                               "group weights must be finite and > 0"))
                gdict[g] = val
            end
            s_w = sum(values(gdict))
            for g in uniq
                gdict[g] /= s_w
            end
        end
        weighted = true
    elseif group_weights !== nothing
        throw(ArgumentError("group_weights requires `groups` to be specified"))
    end
    all_rows = collect(1:n_pop)
    idx, dbar, npop = _compute_lpi_from_d(D, all_rows, gvec, gdict)
    if nb == 0
        return LivingPlanetIndexResult(yrs, idx, dbar, npop, nothing, nothing, weighted, 0,
                                       cf, nothing)
    end
    rng = Xoshiro(Int(seed))
    draws = Matrix{Float64}(undef, nb, n_yr)
    if gvec === nothing
        boot_rows = Vector{Int}(undef, n_pop)
        for b in 1:nb
            @inbounds for k in 1:n_pop
                boot_rows[k] = rand(rng, 1:n_pop)
            end
            ib, _, _ = _compute_lpi_from_d(D, boot_rows, nothing, nothing)
            draws[b, :] .= ib
        end
    else
        # Stratified bootstrap within each group
        group_indices = Dict{Symbol,Vector{Int}}()
        for (i, g) in enumerate(gvec)
            push!(get!(group_indices, g, Int[]), i)
        end
        uniq_g = collect(keys(group_indices))
        boot_rows = Int[]
        sizehint!(boot_rows, n_pop)
        for b in 1:nb
            empty!(boot_rows)
            for g in uniq_g
                g_ids = group_indices[g]
                ng = length(g_ids)
                for _ in 1:ng
                    push!(boot_rows, g_ids[rand(rng, 1:ng)])
                end
            end
            ib, _, _ = _compute_lpi_from_d(D, boot_rows, gvec, gdict)
            draws[b, :] .= ib
        end
    end
    alpha_half = 0.5 * (1.0 - cf)
    lo = Float64[quantile(view(draws, :, t), alpha_half) for t in 1:n_yr]
    hi = Float64[quantile(view(draws, :, t), 1.0 - alpha_half) for t in 1:n_yr]
    return LivingPlanetIndexResult(yrs, idx, dbar, npop, lo, hi, weighted, nb, cf, draws)
end

# ==============================================================================
# 2. IUCN Red List Quantitative Criteria A & B (v3.1) + EOO / AOO
# ==============================================================================

"""
    IUCNAssessment

Immutable IUCN Red List quantitative assessment result ([`iucn_criterion_a`](@ref),
[`iucn_criterion_b`](@ref)) following IUCN Red List Categories and Criteria Version 3.1.

Fields:
- `category::Symbol`: `:CR` (Critically Endangered), `:EN` (Endangered), `:VU`
  (Vulnerable), `:NT` (Near Threatened, if margin requested), or `:LC` (Least Concern).
- `criterion::Symbol`: `:A` or `:B`.
- `criteria_string::String`: IUCN criteria code (e.g. `"A2"`, `"B1ab+2ab"`, or `""` for LC).
- `details::NamedTuple`: quantitative inputs and triggered thresholds.
"""
struct IUCNAssessment
    category::Symbol
    criterion::Symbol
    criteria_string::String
    details::NamedTuple
end

const _IUCN_RANK = Dict{Symbol,Int}(:LC => 0, :NT => 1, :VU => 2, :EN => 3, :CR => 4)

"""
    iucn_criterion_a(decline_pct::Real; subcriterion=:A2, reversible_and_ceased=false,
                     near_threatened_margin=0.0) -> IUCNAssessment
    iucn_criterion_a(n_start::Real, n_end::Real; kwargs...) -> IUCNAssessment

Evaluate IUCN Red List Criterion A (v3.1) population-reduction thresholds over 10 years or
3 generations:

- Subcriterion `:A1` (or `reversible_and_ceased = true`): causes clearly reversible,
  understood, and ceased — `CR ≥ 90%`, `EN ≥ 70%`, `VU ≥ 50%`.
- Subcriteria `:A2`, `:A3`, `:A4` (default `:A2`): `CR ≥ 80%`, `EN ≥ 50%`, `VU ≥ 30%`.

The two-argument form computes `decline_pct = 100 * (n_start - n_end) / n_start`.
"""
function iucn_criterion_a(decline_pct::Real; subcriterion::Symbol=:A2,
                          reversible_and_ceased::Bool=false,
                          near_threatened_margin::Real=0.0)
    subcriterion in (:A1, :A2, :A3, :A4) ||
        throw(ArgumentError("subcriterion must be :A1, :A2, :A3, or :A4; got :$subcriterion"))
    d = Float64(decline_pct)
    (isfinite(d) && d <= 100.0) ||
        throw(CommunityDomainError(:decline_pct, decline_pct,
                                   "decline_pct must be finite and <= 100"))
    margin = Float64(near_threatened_margin)
    (isfinite(margin) && margin >= 0.0) ||
        throw(CommunityDomainError(:near_threatened_margin, near_threatened_margin,
                                   "near_threatened_margin must be >= 0"))
    use_a1 = (subcriterion === :A1) || reversible_and_ceased
    cr_t, en_t, vu_t = use_a1 ? (90.0, 70.0, 50.0) : (80.0, 50.0, 30.0)
    code = use_a1 ? "A1" : String(subcriterion)
    cat, cstr = if d >= cr_t
        (:CR, code)
    elseif d >= en_t
        (:EN, code)
    elseif d >= vu_t
        (:VU, code)
    elseif margin > 0.0 && d >= vu_t - margin
        (:NT, "")
    else
        (:LC, "")
    end
    return IUCNAssessment(cat, :A, cstr,
                          (; decline_pct=d, subcriterion=Symbol(code),
                           thresholds=(; CR=cr_t, EN=en_t, VU=vu_t)))
end

function iucn_criterion_a(n_start::Real, n_end::Real; kwargs...)
    ns = Float64(n_start)
    ne = Float64(n_end)
    (isfinite(ns) && ns > 0.0) ||
        throw(CommunityDomainError(:n_start, n_start, "n_start must be finite and > 0"))
    (isfinite(ne) && ne >= 0.0) ||
        throw(CommunityDomainError(:n_end, n_end, "n_end must be finite and >= 0"))
    decline_pct = 100.0 * (ns - ne) / ns
    return iucn_criterion_a(decline_pct; kwargs...)
end

function _eval_iucn_b_single(area_val::Union{Nothing,Float64},
                             thresholds::Tuple{Float64,Float64,Float64},
                             severely_fragmented::Bool,
                             n_locations::Union{Nothing,Int}, continuing_decline::Bool,
                             extreme_fluctuations::Bool)
    area_val === nothing && return :LC, ""
    cats = (:CR, :EN, :VU)
    loc_lim = (1, 5, 10)
    for k in 1:3
        if area_val < thresholds[k]
            sub_a = severely_fragmented ||
                    (n_locations !== nothing && n_locations <= loc_lim[k])
            sub_b = continuing_decline
            sub_c = extreme_fluctuations
            n_sub = Int(sub_a) + Int(sub_b) + Int(sub_c)
            if n_sub >= 2
                tags = string(sub_a ? "a" : "", sub_b ? "b" : "", sub_c ? "c" : "")
                return cats[k], tags
            end
        end
    end
    return :LC, ""
end

"""
    iucn_criterion_b(; eoo_km2=nothing, aoo_km2=nothing, severely_fragmented=false,
                     n_locations=nothing, continuing_decline=false,
                     extreme_fluctuations=false) -> IUCNAssessment

Evaluate IUCN Red List Criterion B (v3.1) geographic-range thresholds:

- **B1 (Extent of Occurrence, EOO)**: `CR < 100 km²`, `EN < 5,000 km²`, `VU < 20,000 km²`.
- **B2 (Area of Occupancy, AOO)**: `CR < 10 km²`, `EN < 500 km²`, `VU < 2,000 km²`.
- **Subcriteria** (at least 2 of 3 required for the assessed category):
  - `(a)` severely fragmented OR `n_locations ≤ 1` (CR), `≤ 5` (EN), `≤ 10` (VU);
  - `(b)` continuing decline;
  - `(c)` extreme fluctuations.

Applies the IUCN precautionary principle, returning the highest qualifying category across
B1 and B2.
"""
function iucn_criterion_b(; eoo_km2::Union{Nothing,Real}=nothing,
                          aoo_km2::Union{Nothing,Real}=nothing,
                          severely_fragmented::Bool=false,
                          n_locations::Union{Nothing,Integer}=nothing,
                          continuing_decline::Bool=false,
                          extreme_fluctuations::Bool=false)
    (eoo_km2 === nothing && aoo_km2 === nothing) &&
        throw(ArgumentError("at least one of eoo_km2 or aoo_km2 must be provided"))
    eoo = if eoo_km2 === nothing
        nothing
    else
        v = Float64(eoo_km2)
        (isfinite(v) && v >= 0.0) ||
            throw(CommunityDomainError(:eoo_km2, eoo_km2,
                                       "eoo_km2 must be finite and >= 0"))
        v
    end
    aoo = if aoo_km2 === nothing
        nothing
    else
        v = Float64(aoo_km2)
        (isfinite(v) && v >= 0.0) ||
            throw(CommunityDomainError(:aoo_km2, aoo_km2,
                                       "aoo_km2 must be finite and >= 0"))
        v
    end
    nloc = if n_locations === nothing
        nothing
    else
        v = Int(n_locations)
        v >= 1 ||
            throw(CommunityDomainError(:n_locations, n_locations,
                                       "n_locations must be >= 1"))
        v
    end
    cat_b1, tags_b1 = _eval_iucn_b_single(eoo, (100.0, 5000.0, 20000.0),
                                          severely_fragmented, nloc, continuing_decline,
                                          extreme_fluctuations)
    cat_b2, tags_b2 = _eval_iucn_b_single(aoo, (10.0, 500.0, 2000.0), severely_fragmented,
                                          nloc, continuing_decline, extreme_fluctuations)
    r1 = _IUCN_RANK[cat_b1]
    r2 = _IUCN_RANK[cat_b2]
    cat = r1 >= r2 ? cat_b1 : cat_b2
    cstr = if cat === :LC
        ""
    elseif r1 == r2
        "B1" * tags_b1 * "+2" * tags_b2
    elseif r1 > r2
        "B1" * tags_b1
    else
        "B2" * tags_b2
    end
    return IUCNAssessment(cat, :B, cstr,
                          (; eoo_km2=eoo, aoo_km2=aoo, category_b1=cat_b1,
                           category_b2=cat_b2, severely_fragmented, n_locations=nloc,
                           continuing_decline, extreme_fluctuations))
end

"""
    extent_of_occurrence(coords::AbstractMatrix{<:Real}) -> Float64

Compute the IUCN Extent of Occurrence (EOO) as the exact 2D convex-hull area of an
`n × 2` matrix of planar occurrence coordinates (e.g., in kilometres, returning km²).
"""
function extent_of_occurrence(coords::AbstractMatrix{<:Real})
    C = _check_finite_matrix(coords, :coords)
    size(C, 2) == 2 ||
        throw(CommunityDomainError(:coords, size(C), "coords must be an n x 2 matrix"))
    size(C, 1) < 3 && return 0.0
    return convex_hull_volume(C).volume
end

"""
    area_of_occupancy(coords::AbstractMatrix{<:Real}; cell_size=2.0) -> Float64

Compute the IUCN Area of Occupancy (AOO) by counting distinct occupied square grid cells
of width `cell_size` (default `2.0` km, IUCN v3.1 standard 4 km² cells) covering an
`n × 2` matrix of planar occurrence coordinates.
"""
function area_of_occupancy(coords::AbstractMatrix{<:Real}; cell_size::Real=2.0)
    C = _check_finite_matrix(coords, :coords)
    size(C, 2) == 2 ||
        throw(CommunityDomainError(:coords, size(C), "coords must be an n x 2 matrix"))
    cs = Float64(cell_size)
    (isfinite(cs) && cs > 0.0) ||
        throw(CommunityDomainError(:cell_size, cell_size, "cell_size must be positive"))
    cells = Set{Tuple{Int,Int}}()
    @inbounds for i in axes(C, 1)
        push!(cells, (floor(Int, C[i, 1] / cs), floor(Int, C[i, 2] / cs)))
    end
    return length(cells) * cs * cs
end

# ==============================================================================
# 3. Biodiversity Intactness Index (Scholes & Biggs 2005)
# ==============================================================================

"""
    BIIResult

Immutable result of the Scholes & Biggs (2005, *Nature* 434:45–49) Biodiversity
Intactness Index ([`biodiversity_intactness_index`](@ref)).
"""
struct BIIResult
    bii::Float64
    group_intactness::Vector{Float64}
    landuse_intactness::Vector{Float64}
    group_labels::Vector{Symbol}
    landuse_labels::Vector{Symbol}
    total_area::Float64
    capped::Bool
end

"""
    biodiversity_intactness_index(impact_ratios::AbstractMatrix{<:Real},
                                  areas::AbstractVector{<:Real},
                                  richness_weights::AbstractVector{<:Real};
                                  cap_at_one=false, group_labels=nothing,
                                  landuse_labels=nothing) -> BIIResult

Compute the Scholes & Biggs (2005, *Nature* 434:45–49) Biodiversity Intactness Index:

```math
\\mathrm{BII} = \\frac{\\sum_{i=1}^G \\sum_{j=1}^K R_i A_j I_{ij}}{\\sum_{i=1}^G \\sum_{j=1}^K R_i A_j},
```

where `impact_ratios[i, j]` is the abundance ratio ``I_{ij} \\ge 0`` of taxonomic group
``i`` in land-use class ``j`` relative to intact reference baseline, `areas[j]` is the
area ``A_j \\ge 0`` of land-use class ``j``, and `richness_weights[i]` is the reference
species richness ``R_i > 0`` of group ``i``. Set `cap_at_one = true` to cap individual
ratios ``I_{ij}`` at `1.0`.
"""
function biodiversity_intactness_index(impact_ratios::AbstractMatrix{<:Real},
                                       areas::AbstractVector{<:Real},
                                       richness_weights::AbstractVector{<:Real};
                                       cap_at_one::Bool=false, group_labels=nothing,
                                       landuse_labels=nothing)
    I_raw = _check_abundance_matrix(impact_ratios, :impact_ratios)
    G, K = size(I_raw)
    A = _check_nonneg_vector(areas, :areas)
    R = _check_nonneg_vector(richness_weights, :richness_weights)
    length(A) == K ||
        throw(CommunityDomainError(:areas, length(A),
                                   "areas length must match land-use column count ($K)"))
    length(R) == G ||
        throw(CommunityDomainError(:richness_weights, length(R),
                                   "richness_weights length must match group row count ($G)"))
    sum_A = sum(A)
    sum_R = sum(R)
    sum_A > 0.0 || throw(CommunityDomainError(:areas, sum_A, "total area must be > 0"))
    sum_R > 0.0 ||
        throw(CommunityDomainError(:richness_weights, sum_R,
                                   "sum of richness_weights must be > 0"))
    I_mat = cap_at_one ? min.(I_raw, 1.0) : I_raw
    glbls = _clean_labels(group_labels, G, "group_")
    llbls = _clean_labels(landuse_labels, K, "landuse_")
    group_int = Vector{Float64}(undef, G)
    for i in 1:G
        group_int[i] = dot(view(I_mat, i, :), A) / sum_A
    end
    land_int = Vector{Float64}(undef, K)
    for j in 1:K
        land_int[j] = dot(R, view(I_mat, :, j)) / sum_R
    end
    bii_val = dot(R, group_int) / sum_R
    return BIIResult(bii_val, group_int, land_int, glbls, llbls, sum_A, cap_at_one)
end
