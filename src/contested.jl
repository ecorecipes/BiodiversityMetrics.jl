# Contested-concept biodiversity diagnostics motivated by Newman & Peres-Neto (2026,
# Ecological Monographs, 10.1002/ecm.70098):
# - Species-weighting & cumulative contribution curves (Fig. 2)
# - Hill-profile crossings & Lorenz/majorisation dominance (Fig. 1 conservation trolley)
# - Explicit additive vs. multiplicative alpha-beta-gamma partitioning (Box 3 & Table 3)
# - Pluralistic multi-facet biodiversity dashboard

# ==============================================================================
# 1. Species-weighting & cumulative contribution curves (Fig. 2)
# ==============================================================================

"""
    SpeciesContributionProfile

Immutable species-level contribution profile ordered from rarest to commonest among present
species (Newman & Peres-Neto 2026, *Ecological Monographs*, Fig. 2). Implements `Tables.jl`
row access.

# Fields
- `metric::Symbol`: diversity metric (`:richness`, `:shannon`, `:simpson`, `:gini_simpson`,
  or `:hill`).
- `q::Float64`: associated Hill-number order (`0.0` for `:richness`, `1.0` for `:shannon`,
  `2.0` for `:simpson` / `:gini_simpson`, or the user-supplied `q` for `:hill`).
- `species_indices::Vector{Int}`: 1-based indices of present species sorted rarest-to-commonest.
- `relative_abundances::Vector{Float64}`: relative abundances ``p_i`` sorted ascending,
  matching `species_indices`.
- `contributions::Vector{Float64}`: per-species additive contribution ``c(p_i)`` in sorted order.
- `cumulative_proportion::Vector{Float64}`: cumulative share of total contribution
  ``\\sum_{j=1}^k c(p_j) / \\sum_{j=1}^S c(p_j)`` from rarest to commonest.
- `total_value::Float64`: sum of per-species contributions ``\\sum_i c(p_i)``.
- `rarity_half_share::Float64`: share of total contribution coming from the rarer 50% of
  present species (linearly interpolated at ``S / 2`` for odd richness so uniform
  assemblages and `:richness` always yield `0.5`).
"""
struct SpeciesContributionProfile
    metric::Symbol
    q::Float64
    species_indices::Vector{Int}
    relative_abundances::Vector{Float64}
    contributions::Vector{Float64}
    cumulative_proportion::Vector{Float64}
    total_value::Float64
    rarity_half_share::Float64
    function SpeciesContributionProfile(
            metric::Symbol,
            q::Real,
            species_indices::AbstractVector{<:Integer},
            relative_abundances::AbstractVector{<:Real},
            contributions::AbstractVector{<:Real},
            cumulative_proportion::AbstractVector{<:Real},
            total_value::Real,
            rarity_half_share::Real
        )
        n = length(species_indices)
        length(relative_abundances) == n &&
            length(contributions) == n &&
            length(cumulative_proportion) == n ||
            throw(ArgumentError("profile vectors must have equal length"))
        return new(
            metric,
            Float64(q),
            Int[Int(i) for i in species_indices],
            Float64[Float64(p) for p in relative_abundances],
            Float64[Float64(c) for c in contributions],
            Float64[Float64(cp) for cp in cumulative_proportion],
            Float64(total_value),
            Float64(rarity_half_share)
        )
    end
end

"""
    species_contributions(abundances::AbstractVector{<:Real};
                          metric=:shannon, q=1.0) -> SpeciesContributionProfile

Decompose a species abundance vector into per-species contributions ordered from rarest to
commonest (Newman & Peres-Neto 2026, Fig. 2), exposing how strongly each metric weights rare
versus dominant taxa:

- `metric = :richness`: ``c(p_i) = 1`` (equal weight on every present species; `rarity_half_share == 0.5`).
- `metric = :shannon` (default): ``c(p_i) = -p_i \\ln p_i``.
- `metric = :simpson`: ``c(p_i) = p_i^2`` (Simpson concentration).
- `metric = :gini_simpson`: ``c(p_i) = p_i (1 - p_i)`` (Gini–Simpson diversity).
- `metric = :hill`: per-species weighted contribution to the order-`q` Hill kernel
  (``1`` at `q = 0`, ``-p_i \\ln p_i`` at `q = 1`, ``p_i^q`` for finite `q ≠ 1`, and equal
  weight on maximally abundant species at `q = Inf`).
"""
function species_contributions(
        abundances::AbstractVector{<:Real};
        metric::Symbol = :shannon,
        q::Real = 1.0
    )
    valid = (:richness, :shannon, :simpson, :gini_simpson, :hill)
    metric in valid ||
        throw(ArgumentError("metric must be one of $valid; got :$metric"))
    x = _check_nonneg_vector(abundances, :abundances)
    q_eff = if metric === :richness
        0.0
    elseif metric === :shannon
        1.0
    elseif metric === :simpson || metric === :gini_simpson
        2.0
    else
        _check_order_q(q)
    end

    tot = sum(x)
    if tot == 0.0
        return SpeciesContributionProfile(
            metric, q_eff, Int[], Float64[], Float64[], Float64[], 0.0, 0.0
        )
    end

    pres_idx = Int[]
    pres_p = Float64[]
    for i in eachindex(x)
        if x[i] > 0.0
            push!(pres_idx, i)
            push!(pres_p, x[i] / tot)
        end
    end
    perm = sortperm(pres_p)
    sp_idx = pres_idx[perm]
    p_sorted = pres_p[perm]
    m = length(p_sorted)

    contrib = Vector{Float64}(undef, m)
    if metric === :richness || (metric === :hill && q_eff == 0.0)
        fill!(contrib, 1.0)
    elseif metric === :shannon || (metric === :hill && abs(q_eff - 1.0) < 1.0e-10)
        @inbounds for k in 1:m
            pk = p_sorted[k]
            contrib[k] = pk > 0.0 ? -pk * log(pk) : 0.0
        end
    elseif metric === :simpson
        @inbounds for k in 1:m
            pk = p_sorted[k]
            contrib[k] = pk * pk
        end
    elseif metric === :gini_simpson
        @inbounds for k in 1:m
            pk = p_sorted[k]
            contrib[k] = pk * (1.0 - pk)
        end
    elseif isinf(q_eff)
        pmax = p_sorted[end]
        tol_max = 1.0e-15 * pmax
        @inbounds for k in 1:m
            contrib[k] = abs(p_sorted[k] - pmax) <= tol_max ? 1.0 : 0.0
        end
    else # :hill finite q != 0, 1
        @inbounds for k in 1:m
            contrib[k] = p_sorted[k]^q_eff
        end
    end

    total_val = sum(contrib)
    cum_prop = Vector{Float64}(undef, m)
    if total_val > 0.0
        acc = 0.0
        @inbounds for k in 1:m
            acc += contrib[k]
            cum_prop[k] = acc / total_val
        end
        cum_prop[end] = 1.0
    else
        # Single-species edge case for Shannon or Gini-Simpson where c(1) = 0
        fill!(cum_prop, 1.0)
    end

    half = 0.5 * Float64(m)
    k_lo = floor(Int, half)
    frac = half - Float64(k_lo)
    prev_c = k_lo == 0 ? 0.0 : cum_prop[k_lo]
    next_c = cum_prop[k_lo + 1]
    rarity_half = prev_c + frac * (next_c - prev_c)

    return SpeciesContributionProfile(
        metric, q_eff, sp_idx, p_sorted, contrib, cum_prop, total_val, rarity_half
    )
end

# ==============================================================================
# 2. Hill-profile crossings & Lorenz/majorisation dominance (Fig. 1 trolley)
# ==============================================================================

"""
    ProfileCrossingResult

Immutable comparison of two communities' Hill-number diversity profiles across a range of
orders `q` (Newman & Peres-Neto 2026, *Ecological Monographs*, Fig. 1 conservation trolley
problem). Implements `Tables.jl` row access over `q_grid`.

# Fields
- `q_crossings::Vector{Float64}`: refined crossing orders ``q^*`` where
  ``{}^q D(a) = {}^q D(b)`` and the ranking reverses.
- `dominant_low_q::Symbol`: more diverse community at `q_grid[1]` (`:a`, `:b`, or `:tie`).
- `dominant_high_q::Symbol`: more diverse community at `q_grid[end]` (`:a`, `:b`, or `:tie`).
- `strictly_dominates::Symbol`: `:a` if `a` weakly dominates `b` everywhere on `q_grid`
  with strict advantage at some `q` and no crossings; `:b` symmetrically; `:neither` if the
  profiles cross or are identically equal.
- `q_grid::Vector{Float64}`: evaluated diversity orders.
- `profile_a::Vector{Float64}`: Hill profile of community `a` on `q_grid`.
- `profile_b::Vector{Float64}`: Hill profile of community `b` on `q_grid`.
"""
struct ProfileCrossingResult
    q_crossings::Vector{Float64}
    dominant_low_q::Symbol
    dominant_high_q::Symbol
    strictly_dominates::Symbol
    q_grid::Vector{Float64}
    profile_a::Vector{Float64}
    profile_b::Vector{Float64}
    function ProfileCrossingResult(
            q_crossings::AbstractVector{<:Real},
            dominant_low_q::Symbol,
            dominant_high_q::Symbol,
            strictly_dominates::Symbol,
            q_grid::AbstractVector{<:Real},
            profile_a::AbstractVector{<:Real},
            profile_b::AbstractVector{<:Real}
        )
        n = length(q_grid)
        length(profile_a) == n && length(profile_b) == n ||
            throw(ArgumentError("q_grid, profile_a, and profile_b must have equal length"))
        return new(
            Float64[Float64(q) for q in q_crossings],
            dominant_low_q,
            dominant_high_q,
            strictly_dominates,
            Float64[Float64(q) for q in q_grid],
            Float64[Float64(v) for v in profile_a],
            Float64[Float64(v) for v in profile_b]
        )
    end
end

@inline function _hill_diff(xa::Vector{Float64}, xb::Vector{Float64}, q::Float64)
    return hill_number(xa, q) - hill_number(xb, q)
end

function _brent_hill_crossing(
        xa::Vector{Float64}, xb::Vector{Float64},
        a0::Float64, b0::Float64, tol::Float64
    )
    a = a0
    b = b0
    fa = _hill_diff(xa, xb, a)
    fb = _hill_diff(xa, xb, b)
    fa == 0.0 && return a
    fb == 0.0 && return b
    c = a
    fc = fa
    d = b - a
    e = d
    for _ in 1:200
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)
            c = a
            fc = fa
            d = b - a
            e = d
        end
        if abs(fc) < abs(fb)
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        end
        tol1 = 2.0 * eps(Float64) * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 || fb == 0.0
            return b
        end
        if abs(e) >= tol1 && abs(fa) > abs(fb)
            s = fb / fa
            if a == c
                p = 2.0 * xm * s
                q_val = 1.0 - s
            else
                q_val = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q_val * (q_val - r) - (b - a) * (r - 1.0))
                q_val = (q_val - 1.0) * (r - 1.0) * (s - 1.0)
            end
            if p > 0.0
                q_val = -q_val
            else
                p = -p
            end
            min1 = 3.0 * xm * q_val - abs(tol1 * q_val)
            min2 = abs(e * q_val)
            if 2.0 * p < (min1 < min2 ? min1 : min2)
                e = d
                d = p / q_val
            else
                d = xm
                e = d
            end
        else
            d = xm
            e = d
        end
        a = b
        fa = fb
        if abs(d) > tol1
            b += d
        else
            b += xm > 0.0 ? tol1 : -tol1
        end
        fb = _hill_diff(xa, xb, b)
    end
    return b
end

"""
    profile_crossings(a::AbstractVector{<:Real}, b::AbstractVector{<:Real};
                      q_min=0.0, q_max=4.0, n_grid=200,
                      tol=1e-10) -> ProfileCrossingResult

Compare the Hill-number diversity profiles of communities `a` and `b` over `[q_min, q_max]`,
bracketing every sign change of ``{}^q D(a) - {}^q D(b)`` on a uniform grid of `n_grid`
points and refining each crossing order ``q^*`` via pure-Julia Brent–Dekker root-finding
to tolerance `tol`.

When `q_crossings` is non-empty, which community is judged "more biodiverse" reverses across
Hill order `q` (Newman & Peres-Neto 2026, Fig. 1) — an irreducible normative disagreement
about rare-versus-common species weighting rather than a sampling error.
"""
function profile_crossings(
        a::AbstractVector{<:Real},
        b::AbstractVector{<:Real};
        q_min::Real = 0.0,
        q_max::Real = 4.0,
        n_grid::Integer = 200,
        tol::Real = 1.0e-10
    )
    xa = _check_nonneg_vector(a, :a)
    xb = _check_nonneg_vector(b, :b)
    q0 = _check_order_q(q_min)
    q1 = _check_order_q(q_max)
    (isfinite(q0) && isfinite(q1) && q1 > q0) ||
        throw(
        CommunityDomainError(
            :q_max, (q_min, q_max),
            "q_min and q_max must be finite with q_max > q_min"
        )
    )
    ng = Int(n_grid)
    ng >= 2 || throw(CommunityDomainError(:n_grid, n_grid, "n_grid must be >= 2"))
    tolf = Float64(tol)
    (isfinite(tolf) && tolf > 0.0) ||
        throw(CommunityDomainError(:tol, tol, "tol must be finite and > 0"))

    q_grid = collect(range(q0, q1; length = ng))
    prof_a = Float64[hill_number(xa, q) for q in q_grid]
    prof_b = Float64[hill_number(xb, q) for q in q_grid]
    diffs = prof_a .- prof_b

    zero_eps = 1.0e-13
    raw_roots = Float64[]
    i = 1
    while i < ng
        d1 = diffs[i]
        d2 = diffs[i + 1]
        if (d1 > zero_eps && d2 < -zero_eps) || (d1 < -zero_eps && d2 > zero_eps)
            root = _brent_hill_crossing(xa, xb, q_grid[i], q_grid[i + 1], tolf)
            push!(raw_roots, root)
            i += 1
        elseif abs(d2) <= zero_eps && (i + 1) < ng
            # Interior near-zero: scan forward for first non-zero sign
            j = i + 2
            while j <= ng && abs(diffs[j]) <= zero_eps
                j += 1
            end
            if j <= ng && abs(d1) > zero_eps && (d1 * diffs[j] < 0.0)
                root = _brent_hill_crossing(xa, xb, q_grid[i], q_grid[j], tolf)
                push!(raw_roots, root)
            end
            i = j
        else
            i += 1
        end
    end

    sort!(raw_roots)
    crossings = Float64[]
    dedup_tol = max(10.0 * tolf, 1.0e-9)
    for r in raw_roots
        if isempty(crossings) || abs(r - crossings[end]) > dedup_tol
            push!(crossings, r)
        end
    end

    low_tol = 1.0e-11 * max(1.0, abs(prof_a[1]), abs(prof_b[1]))
    dom_low = if diffs[1] > low_tol
        :a
    elseif diffs[1] < -low_tol
        :b
    else
        :tie
    end

    high_tol = 1.0e-11 * max(1.0, abs(prof_a[end]), abs(prof_b[end]))
    dom_high = if diffs[end] > high_tol
        :a
    elseif diffs[end] < -high_tol
        :b
    else
        :tie
    end

    strict_dom = if !isempty(crossings)
        :neither
    else
        a_ge_b = true
        a_gt_b = false
        b_ge_a = true
        b_gt_a = false
        @inbounds for k in 1:ng
            tk = 1.0e-11 * max(1.0, abs(prof_a[k]), abs(prof_b[k]))
            dk = diffs[k]
            if dk < -tk
                a_ge_b = false
            end
            if dk > tk
                a_gt_b = true
                b_ge_a = false
            end
            if dk < -tk
                b_gt_a = true
            end
        end
        if a_ge_b && a_gt_b
            :a
        elseif b_ge_a && b_gt_a
            :b
        else
            :neither
        end
    end

    return ProfileCrossingResult(
        crossings, dom_low, dom_high, strict_dom, q_grid, prof_a, prof_b
    )
end

"""
    lorenz_dominates(a::AbstractVector{<:Real}, b::AbstractVector{<:Real};
                     atol=1e-12) -> Bool

Test exact Hardy–Littlewood–Pólya / Patil–Taillie (1982) majorisation dominance: returns
`true` if and only if community `a` is strictly more diverse/even than community `b` in
the Lorenz sense, meaning the descending relative-abundance vectors (padded with zeros to
equal length ``K = \\max(S_a, S_b)``) satisfy

```math
\\sum_{i=1}^k p_i^{(a)\\downarrow} \\le \\sum_{i=1}^k p_i^{(b)\\downarrow}
\\quad \\forall k \\in \\{1, \\dots, K\\},
```

with at least one strict inequality (up to tolerance `atol`).

By Schur-concavity of Hill numbers, `lorenz_dominates(a, b) == true` guarantees
``{}^q D(a) \\ge {}^q D(b)`` for **every** order ``q \\in [0, \\infty]`` (non-crossing
dominance independent of rare-vs.-common weighting). Note that the converse is slightly
weaker: [`profile_dominates`](@ref) can hold without strict Lorenz majorisation.
"""
function lorenz_dominates(
        a::AbstractVector{<:Real},
        b::AbstractVector{<:Real};
        atol::Real = 1.0e-12
    )
    xa = _check_nonneg_vector(a, :a)
    xb = _check_nonneg_vector(b, :b)
    tol = Float64(atol)
    (isfinite(tol) && tol >= 0.0) ||
        throw(CommunityDomainError(:atol, atol, "atol must be finite and >= 0"))

    sa = sum(xa)
    sb = sum(xb)
    if sa == 0.0
        return false
    elseif sb == 0.0
        return true
    end

    pa = sort!(Float64[v / sa for v in xa if v > 0.0]; rev = true)
    pb = sort!(Float64[v / sb for v in xb if v > 0.0]; rev = true)
    K = max(length(pa), length(pb))

    ua = 0.0
    ub = 0.0
    strict_found = false
    @inbounds for k in 1:K
        ua += k <= length(pa) ? pa[k] : 0.0
        ub += k <= length(pb) ? pb[k] : 0.0
        if ua > ub + tol
            return false
        end
        if ua < ub - tol
            strict_found = true
        end
    end
    return strict_found
end

"""
    profile_dominates(a::AbstractVector{<:Real}, b::AbstractVector{<:Real};
                      q_max=10.0, n_grid=200, atol=1e-12) -> Bool

Test strict non-crossing Hill-profile dominance of community `a` over community `b` across
``q \\in [0, q_{\\max}] \\cup \\{\\infty\\}`` (including the Berger–Parker limit
``1 / \\max_i p_i`` at ``q = \\infty``). Returns `true` when ``{}^q D(a) \\ge {}^q D(b) -
\\text{atol}`` at every evaluated order and ``{}^q D(a) > {}^q D(b) + \\text{atol}`` at
least once.
"""
function profile_dominates(
        a::AbstractVector{<:Real},
        b::AbstractVector{<:Real};
        q_max::Real = 10.0,
        n_grid::Integer = 200,
        atol::Real = 1.0e-12
    )
    xa = _check_nonneg_vector(a, :a)
    xb = _check_nonneg_vector(b, :b)
    q1 = _check_order_q(q_max)
    (isfinite(q1) && q1 > 0.0) ||
        throw(CommunityDomainError(:q_max, q_max, "q_max must be finite and > 0"))
    ng = Int(n_grid)
    ng >= 2 || throw(CommunityDomainError(:n_grid, n_grid, "n_grid must be >= 2"))
    tol = Float64(atol)
    (isfinite(tol) && tol >= 0.0) ||
        throw(CommunityDomainError(:atol, atol, "atol must be finite and >= 0"))

    strict_found = false
    for q in range(0.0, q1; length = ng)
        da = hill_number(xa, q)
        db = hill_number(xb, q)
        if da < db - tol
            return false
        end
        if da > db + tol
            strict_found = true
        end
    end
    da_inf = hill_number(xa, Inf)
    db_inf = hill_number(xb, Inf)
    if da_inf < db_inf - tol
        return false
    end
    if da_inf > db_inf + tol
        strict_found = true
    end
    return strict_found
end

# ==============================================================================
# 3. Additive vs. multiplicative alpha-beta-gamma partitioning (Box 3 & Table 3)
# ==============================================================================

"""
    AdditivePartitionResult

Immutable result of Lande (1996, *Oikos* 76:5–13) additive diversity partitioning
``\\gamma = \\bar{\\alpha} + \\beta_{\\text{add}}`` (Newman & Peres-Neto 2026, Box 3 &
Table 3).

# Fields
- `metric::Symbol`: `:richness`, `:shannon`, `:gini_simpson`, or `:hill`.
- `q::Float64`: associated diversity order.
- `alpha::Float64`: weighted mean within-site diversity ``\\bar{\\alpha} = \\sum_k w_k \\alpha_k``.
- `beta::Float64`: additive between-site diversity ``\\beta_{\\text{add}} = \\gamma - \\bar{\\alpha}``
  (guaranteed nonnegative for concave indices `:richness`, `:shannon`, `:gini_simpson`;
  reported directly without clamping for `:hill`).
- `gamma::Float64`: regional diversity of the `site_weights`-pooled community.
- `site_alpha::Vector{Float64}`: individual site diversities ``\\alpha_k``.
- `site_weights::Vector{Float64}`: normalised site weights summing to 1.
- `alpha_share::Float64`: ``\\bar{\\alpha} / \\gamma`` (`NaN` when ``\\gamma = 0``).
- `beta_share::Float64`: ``\\beta_{\\text{add}} / \\gamma`` (`NaN` when ``\\gamma = 0``).
"""
struct AdditivePartitionResult
    metric::Symbol
    q::Float64
    alpha::Float64
    beta::Float64
    gamma::Float64
    site_alpha::Vector{Float64}
    site_weights::Vector{Float64}
    alpha_share::Float64
    beta_share::Float64
    function AdditivePartitionResult(
            metric::Symbol,
            q::Real,
            alpha::Real,
            beta::Real,
            gamma::Real,
            site_alpha::AbstractVector{<:Real},
            site_weights::AbstractVector{<:Real},
            alpha_share::Real,
            beta_share::Real
        )
        length(site_alpha) == length(site_weights) ||
            throw(ArgumentError("site_alpha and site_weights must have equal length"))
        return new(
            metric,
            Float64(q),
            Float64(alpha),
            Float64(beta),
            Float64(gamma),
            Float64[Float64(v) for v in site_alpha],
            Float64[Float64(v) for v in site_weights],
            Float64(alpha_share),
            Float64(beta_share)
        )
    end
end

function _resolve_site_weights(row_sums::Vector{Float64}, N::Int, weights)
    if weights === nothing || weights === :equal
        return fill(1.0 / Float64(N), N)
    elseif weights === :abundance
        tot = sum(row_sums)
        tot > 0.0 ||
            throw(
            CommunityDomainError(
                :comm, tot,
                "community matrix has zero total abundance"
            )
        )
        return row_sums ./ tot
    elseif weights isa AbstractVector{<:Real}
        length(weights) == N ||
            throw(
            CommunityDomainError(
                :weights, length(weights),
                "weights length must equal number of sites ($N)"
            )
        )
        wv = _check_nonneg_vector(weights, :weights)
        sw = sum(wv)
        sw > 0.0 ||
            throw(CommunityDomainError(:weights, sw, "weights must have positive sum"))
        return wv ./ sw
    else
        throw(
            ArgumentError(
                "weights must be nothing, :equal, :abundance, or a nonnegative vector; got $weights"
            )
        )
    end
end

"""
    additive_alpha_beta_gamma(comm::AbstractMatrix{<:Real};
                              metric=:richness, q=1.0,
                              weights=nothing) -> AdditivePartitionResult

Compute Lande (1996, *Oikos* 76:5–13) additive diversity partitioning
``\\gamma = \\bar{\\alpha} + \\beta_{\\text{add}}`` on a site × species community matrix
`comm`, satisfying ``\\beta_{\\text{add}} = \\gamma - \\bar{\\alpha}`` identically.

# Metrics
- `metric = :richness` (default): species richness ``S`` (`weights = nothing` / `:equal`
  matches `vegan::adipart(..., index = "richness", weights = "unif")`).
- `metric = :shannon`: natural-log Shannon entropy ``H`` (concave, guaranteeing
  ``\\beta_{\\text{add}} \\ge 0``; `weights = :abundance` matches
  `vegan::adipart(..., index = "shannon", weights = "prop")`).
- `metric = :gini_simpson`: Gini–Simpson diversity ``1 - \\sum p_i^2`` (concave,
  guaranteeing ``\\beta_{\\text{add}} \\ge 0``; `weights = :abundance` matches
  `vegan::adipart(..., index = "simpson", weights = "prop")`).
- `metric = :hill`: Hill numbers ``{}^q D`` at order `q`, reporting ``\\gamma - \\bar{\\alpha}``
  explicitly without clamping (highlighting where additive Hill partitioning differs from
  Jost 2007 multiplicative [`alpha_beta_gamma`](@ref)).

`weights` may be `nothing` / `:equal` (equal site weights ``1 / N``), `:abundance`
(weights proportional to site total abundance), or a custom nonnegative site-weight vector.
"""
function additive_alpha_beta_gamma(
        comm::AbstractMatrix{<:Real};
        metric::Symbol = :richness,
        q::Real = 1.0,
        weights = nothing
    )
    valid = (:richness, :shannon, :gini_simpson, :hill)
    metric in valid ||
        throw(ArgumentError("metric must be one of $valid; got :$metric"))
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    row_sums = vec(sum(M; dims = 2))
    w = _resolve_site_weights(row_sums, N, weights)

    if metric === :richness
        site_alpha = Float64[Float64(count(>(0.0), view(M, k, :))) for k in 1:N]
        alpha = dot(w, site_alpha)
        gamma_cnt = 0
        @inbounds for j in 1:S
            present = false
            for k in 1:N
                if w[k] > 0.0 && M[k, j] > 0.0
                    present = true
                    break
                end
            end
            present && (gamma_cnt += 1)
        end
        gamma = Float64(gamma_cnt)
        beta = max(0.0, gamma - alpha)
        a_share = gamma > 0.0 ? alpha / gamma : NaN
        b_share = gamma > 0.0 ? beta / gamma : NaN
        return AdditivePartitionResult(
            :richness, 0.0, alpha, beta, gamma, site_alpha, w, a_share, b_share
        )
    end

    q_eff = if metric === :shannon
        1.0
    elseif metric === :gini_simpson
        2.0
    else
        _check_order_q(q)
    end

    P = zeros(Float64, N, S)
    for k in 1:N
        if row_sums[k] > 0.0
            inv_rs = 1.0 / row_sums[k]
            @inbounds for j in 1:S
                P[k, j] = M[k, j] * inv_rs
            end
        elseif w[k] > 0.0
            throw(
                CommunityDomainError(
                    :comm, k,
                    "site $k has positive weight but zero total abundance"
                )
            )
        end
    end

    p_bar = zeros(Float64, S)
    @inbounds for j in 1:S
        acc = 0.0
        for k in 1:N
            acc += w[k] * P[k, j]
        end
        p_bar[j] = acc
    end

    site_alpha = Vector{Float64}(undef, N)
    gamma = 0.0
    if metric === :shannon
        for k in 1:N
            site_alpha[k] = row_sums[k] > 0.0 ? shannon_entropy(view(P, k, :)) : 0.0
        end
        gamma = shannon_entropy(p_bar)
    elseif metric === :gini_simpson
        for k in 1:N
            site_alpha[k] = row_sums[k] > 0.0 ?
                simpson_index(view(P, k, :); kind = :gini_simpson) : 0.0
        end
        gamma = simpson_index(p_bar; kind = :gini_simpson)
    else # :hill
        for k in 1:N
            site_alpha[k] = row_sums[k] > 0.0 ? hill_number(view(P, k, :), q_eff) : 0.0
        end
        gamma = hill_number(p_bar, q_eff)
    end

    alpha = dot(w, site_alpha)
    raw_beta = gamma - alpha
    beta = metric === :hill ? raw_beta : max(0.0, raw_beta)
    a_share = gamma > 0.0 ? alpha / gamma : NaN
    b_share = gamma > 0.0 ? beta / gamma : NaN
    return AdditivePartitionResult(
        metric, q_eff, alpha, beta, gamma, site_alpha, w, a_share, b_share
    )
end

"""
    PartitionComparison

Side-by-side comparison of rival spatial beta-diversity partitioning frameworks on a single
community matrix (Newman & Peres-Neto 2026, Box 3 & Table 3): Lande (1996) additive
partitioning, Jost (2007) multiplicative Hill-number partitioning, Jurasinski et al. (2009)
proportional versus differentiation beta diversity, and Baselga (2010, 2017) multi-site
turnover versus nestedness / abundance-gradient decompositions. Implements `Tables.jl` row
access.

# Fields
- `q::Float64`: Hill-number order evaluated.
- `additive::AdditivePartitionResult`: Lande additive partition using the natural concave
  index for `q` (`:richness` at `q = 0`, `:shannon` at `q = 1`, `:gini_simpson` at `q = 2`,
  else `:hill`).
- `additive_hill::AdditivePartitionResult`: Lande additive partition evaluated directly on
  Hill numbers ``{}^q D``.
- `multiplicative::AlphaBetaGammaResult`: Jost (2007) exact multiplicative partition
  ``{}^q D_\\gamma = {}^q D_\\alpha \\times {}^q D_\\beta``.
- `jurasinski_proportional_beta::Float64`: Jurasinski et al. (2009) proportional diversity
  ``\\beta_P = {}^q D_\\gamma / {}^q D_\\alpha = {}^q D_\\beta``.
- `jurasinski_differentiation_beta::Float64`: Jurasinski et al. (2009) mean pairwise
  differentiation dissimilarity (Sørensen at `q = 0`, Bray–Curtis at `q > 0`; `0.0` for
  single-site input).
- `baselga_sorensen::Union{Nothing, BaselgaMultisiteResult}`: multi-site incidence Baselga
  partition (`nothing` if fewer than 2 sites).
- `baselga_bray_curtis::Union{Nothing, BaselgaMultisiteResult}`: multi-site abundance
  Baselga partition (`nothing` if fewer than 2 sites).
- `additive_beta_share::Float64`: additive beta share ``\\beta_{\\text{add}} / \\gamma``.
- `multiplicative_beta_fraction::Float64`: normalised multiplicative beta turnover
  ``({}^q D_\\beta - 1) / ({}^q D(w) - 1) \\in [0, 1]`` (`0.0` when ``{}^q D(w) \\le 1``).
"""
struct PartitionComparison
    q::Float64
    additive::AdditivePartitionResult
    additive_hill::AdditivePartitionResult
    multiplicative::AlphaBetaGammaResult
    jurasinski_proportional_beta::Float64
    jurasinski_differentiation_beta::Float64
    baselga_sorensen::Union{Nothing, BaselgaMultisiteResult}
    baselga_bray_curtis::Union{Nothing, BaselgaMultisiteResult}
    additive_beta_share::Float64
    multiplicative_beta_fraction::Float64
end

"""
    compare_partitioning(comm::AbstractMatrix{<:Real};
                         q=1.0, weights=nothing) -> PartitionComparison

Compute Lande (1996) additive partitioning ([`additive_alpha_beta_gamma`](@ref)), Jost
(2007) multiplicative partitioning ([`alpha_beta_gamma`](@ref)), Jurasinski et al. (2009)
proportional versus differentiation beta diversity, and Baselga multi-site turnover versus
nestedness decompositions ([`baselga_multisite`](@ref)) side by side on `comm`.

Reveals directly when alternative scale-representation commitments disagree about the
relative importance of local (``\\alpha``) versus spatial-turnover (``\\beta``) diversity
(Newman & Peres-Neto 2026, Box 3 & Table 3).
"""
function compare_partitioning(
        comm::AbstractMatrix{<:Real};
        q::Real = 1.0,
        weights = nothing
    )
    M = _check_abundance_matrix(comm, :comm)
    qf = _check_order_q(q)
    N = size(M, 1)

    add_metric = if qf == 0.0
        :richness
    elseif abs(qf - 1.0) < 1.0e-10
        :shannon
    elseif qf == 2.0
        :gini_simpson
    else
        :hill
    end

    add_res = additive_alpha_beta_gamma(M; metric = add_metric, q = qf, weights)
    add_hill = add_metric === :hill || add_metric === :richness ?
        add_res :
        additive_alpha_beta_gamma(M; metric = :hill, q = qf, weights)
    w_jost = weights === nothing ? :equal : weights
    mult_res = alpha_beta_gamma(M, qf; weights = w_jost)

    prop_beta = mult_res.beta
    diff_beta = if N >= 2
        d_metric = qf == 0.0 ? :sorensen : :bray_curtis
        D = dissimilarity_matrix(M; metric = d_metric).values
        acc = 0.0
        pairs_cnt = 0
        @inbounds for j in 1:N, i in (j + 1):N
            acc += D[i, j]
            pairs_cnt += 1
        end
        pairs_cnt > 0 ? acc / Float64(pairs_cnt) : 0.0
    else
        0.0
    end

    bs_sor = N >= 2 ? baselga_multisite(M; family = :sorensen) : nothing
    bs_bray = N >= 2 ? baselga_multisite(M; family = :bray_curtis) : nothing

    mult_frac = mult_res.effective_n_sites > 1.0 ?
        clamp((mult_res.beta - 1.0) / (mult_res.effective_n_sites - 1.0), 0.0, 1.0) :
        0.0

    return PartitionComparison(
        qf,
        add_res,
        add_hill,
        mult_res,
        prop_beta,
        diff_beta,
        bs_sor,
        bs_bray,
        add_res.beta_share,
        mult_frac
    )
end

# ==============================================================================
# 4. Pluralistic multi-facet biodiversity dashboard
# ==============================================================================

"""
    BiodiversityDashboard

Pluralistic multi-facet biodiversity summary combining taxonomic Hill profiles across
orders `q_orders`, additive and multiplicative ``\\alpha``–``\\beta``–``\\gamma`` partitions,
optional functional diversity (`FRic`, `FEve`, `FDiv`, `FDis`, `RaoQ`, and functional Hill
numbers) and phylogenetic diversity (Faith's PD and phylogenetic Hill numbers), and
site-level dark diversity and community completeness (Newman & Peres-Neto 2026). Implements
`Tables.jl` site-level row access.

# Fields
- `site_names::Vector{Symbol}`: site labels.
- `species_names::Vector{Symbol}`: species labels.
- `q_orders::Vector{Float64}`: evaluated Hill orders (default `[0.0, 1.0, 2.0]`).
- `site_hill::Matrix{Float64}`: `n_sites × n_q` taxonomic Hill numbers per site.
- `gamma_hill::Vector{Float64}`: pooled regional Hill numbers across `q_orders`.
- `additive_partitions::Vector{AdditivePartitionResult}`: Lande additive partitions per `q`.
- `multiplicative_partitions::Vector{AlphaBetaGammaResult}`: Jost multiplicative partitions per `q`.
- `functional::Union{Nothing, FunctionalDiversityResult}`: site-level functional diversity
  when `traits` is supplied.
- `functional_hill::Union{Nothing, Matrix{Float64}}`: `n_sites × n_q` functional Hill
  numbers when `traits` is supplied.
- `phylogenetic_pd::Union{Nothing, Vector{Float64}}`: per-site Faith's PD when `tree` is supplied.
- `phylogenetic_hill::Union{Nothing, Matrix{Float64}}`: `n_sites × n_q` phylogenetic Hill
  numbers when `tree` is supplied.
- `dark_diversity::Union{Nothing, DarkDiversityResult}`: site-level dark diversity and
  community completeness.
"""
struct BiodiversityDashboard
    site_names::Vector{Symbol}
    species_names::Vector{Symbol}
    q_orders::Vector{Float64}
    site_hill::Matrix{Float64}
    gamma_hill::Vector{Float64}
    additive_partitions::Vector{AdditivePartitionResult}
    multiplicative_partitions::Vector{AlphaBetaGammaResult}
    functional::Union{Nothing, FunctionalDiversityResult}
    functional_hill::Union{Nothing, Matrix{Float64}}
    phylogenetic_pd::Union{Nothing, Vector{Float64}}
    phylogenetic_hill::Union{Nothing, Matrix{Float64}}
    dark_diversity::Union{Nothing, DarkDiversityResult}
end

function _dashboard_trait_distance(traits, S::Int)
    if traits isa DissimilarityMatrix
        return traits, true
    elseif traits isa AbstractMatrix{<:Real}
        T = _check_finite_matrix(traits, :traits)
        size(T, 1) == S ||
            throw(
            CommunityDomainError(
                :traits, size(T),
                "trait matrix rows ($(size(T, 1))) must match species count ($S)"
            )
        )
        stand_ok = true
        for j in axes(T, 2)
            if std(view(T, :, j); corrected = true) <= 0.0
                stand_ok = false
                break
            end
        end
        T_use = copy(T)
        if stand_ok
            for j in axes(T_use, 2)
                mu = mean(view(T_use, :, j))
                sd = std(view(T_use, :, j); corrected = true)
                @. T_use[:, j] = (T_use[:, j] - mu) / sd
            end
        end
        return _pairwise_euclidean(T_use), stand_ok
    else
        return gower_distance(traits), true
    end
end

"""
    biodiversity_dashboard(comm::AbstractMatrix{<:Real};
                           traits=nothing, tree=nothing,
                           q_orders=[0.0, 1.0, 2.0], dark_method=:beals,
                           species_names=nothing,
                           site_names=nothing) -> BiodiversityDashboard

Assemble a pluralistic biodiversity dashboard for site × species matrix `comm`, presenting
taxonomic Hill profiles across `q_orders`, Lande additive and Jost multiplicative
``\\alpha``–``\\beta``–``\\gamma`` decompositions, site-level [`dark_diversity`](@ref) and
completeness, and optional functional (`traits`) and phylogenetic (`tree`) facets side by
side instead of collapsing biodiversity to a single unexamined scalar index.

The returned [`BiodiversityDashboard`](@ref) implements `Tables.jl` row access with one
summary row per site.
"""
function biodiversity_dashboard(
        comm::AbstractMatrix{<:Real};
        traits = nothing,
        tree::Union{Nothing, PhyloTree} = nothing,
        q_orders::AbstractVector{<:Real} = [0.0, 1.0, 2.0],
        dark_method::Symbol = :beals,
        species_names = nothing,
        site_names = nothing
    )
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    isempty(q_orders) &&
        throw(CommunityDomainError(:q_orders, q_orders, "q_orders must be non-empty"))
    qs = Float64[_check_order_q(q) for q in q_orders]
    nq = length(qs)

    s_names = _clean_labels(site_names, N, "site_")
    sp_names = _clean_labels(species_names, S, "sp_")

    site_hill = Matrix{Float64}(undef, N, nq)
    for (j, q) in enumerate(qs)
        site_hill[:, j] = hill_number(M, q)
    end
    pooled = vec(sum(M; dims = 1))
    gamma_hill = Float64[hill_number(pooled, q) for q in qs]

    row_sums = vec(sum(M; dims = 2))
    active_idx = findall(>(0.0), row_sums)
    M_part = length(active_idx) == N ? M : M[active_idx, :]

    add_parts = AdditivePartitionResult[]
    mult_parts = AlphaBetaGammaResult[]
    if !isempty(active_idx)
        for q in qs
            add_m = q == 0.0 ? :richness :
                (abs(q - 1.0) < 1.0e-10 ? :shannon : (q == 2.0 ? :gini_simpson : :hill))
            push!(add_parts, additive_alpha_beta_gamma(M_part; metric = add_m, q))
            push!(mult_parts, alpha_beta_gamma(M_part, q; weights = :equal))
        end
    end

    fd_res, f_hill = if traits === nothing
        (nothing, nothing)
    else
        D_tr, stand_ok = _dashboard_trait_distance(traits, S)
        fd = if traits isa AbstractMatrix{<:Real}
            functional_diversity(M, traits; stand = stand_ok, labels = s_names)
        else
            functional_diversity(M, traits; labels = s_names)
        end
        fh = Matrix{Float64}(undef, N, nq)
        for (j, q) in enumerate(qs)
            fh[:, j] = functional_hill_number(M, D_tr, q)
        end
        (fd, fh)
    end

    p_pd, p_hill = if tree === nothing
        (nothing, nothing)
    else
        sp_arg = species_names === nothing ? nothing : sp_names
        pdv = faith_pd(M, tree; species = sp_arg)
        ph = Matrix{Float64}(undef, N, nq)
        for (j, q) in enumerate(qs)
            ph[:, j] = phylogenetic_hill_number(M, tree, q; species = sp_arg)
        end
        (pdv, ph)
    end

    dd_res = if dark_method === :beals || N >= 2
        dark_diversity(M; method = dark_method)
    else
        nothing
    end

    return BiodiversityDashboard(
        s_names,
        sp_names,
        qs,
        site_hill,
        gamma_hill,
        add_parts,
        mult_parts,
        fd_res,
        f_hill,
        p_pd,
        p_hill,
        dd_res
    )
end
