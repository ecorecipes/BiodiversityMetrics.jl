# Dark diversity (Beals 1984; Pärtel et al. 2011, 2013; Carmona & Pärtel 2021)
# and explicit separation of epistemic sampling shortfalls (Chao1/Chao2, sample coverage)
# from normative locally absent dark diversity (Newman & Peres-Neto 2026).

@inline function _completeness_val(obs::Int, dark::Float64)
    if obs <= 0 && dark <= 0.0
        return NaN
    elseif obs <= 0
        return -Inf
    elseif dark <= 0.0
        return Inf
    else
        return log(Float64(obs) / dark)
    end
end

"""
    DarkDiversityResult

Immutable result of site-level dark diversity estimation ([`dark_diversity`](@ref) or
[`dark_diversity_from_sdm`](@ref)), separating observed local richness from locally absent
species belonging to the site-specific species pool (Pärtel et al. 2011, 2013; Carmona &
Pärtel 2021). Implements `Tables.jl` row access.

# Fields
- `method::Symbol`: estimation method (`:beals`, `:hypergeometric`, or `:sdm`).
- `site_pool_prob::Matrix{Float64}`: `n_sites × n_species` matrix of site-specific species
  pool membership probabilities in `[0, 1]`.
- `dark_prob::Matrix{Float64}`: `n_sites × n_species` matrix equal to `0.0` where a species
  is observed present and `site_pool_prob[i, j]` where locally absent.
- `dark_richness::Vector{Float64}`: expected (when `threshold === :probabilistic`) or
  thresholded dark diversity richness per site.
- `observed_richness::Vector{Int}`: observed local species richness per site.
- `completeness::Vector{Float64}`: Pärtel et al. (2013) community completeness index
  ``\\ln(\\text{observed} / \\text{dark})`` per site (`Inf` when observed > 0 and dark = 0,
  `-Inf` when observed = 0 and dark > 0, `NaN` when both are 0).
- `threshold::Symbol`: aggregation / thresholding mode (`:probabilistic`, `:mean`,
  `:quantile`, or `:fixed`).
"""
struct DarkDiversityResult
    method::Symbol
    site_pool_prob::Matrix{Float64}
    dark_prob::Matrix{Float64}
    dark_richness::Vector{Float64}
    observed_richness::Vector{Int}
    completeness::Vector{Float64}
    threshold::Symbol
    function DarkDiversityResult(
            method::Symbol,
            site_pool_prob::AbstractMatrix{<:Real},
            dark_prob::AbstractMatrix{<:Real},
            dark_richness::AbstractVector{<:Real},
            observed_richness::AbstractVector{<:Integer},
            completeness::AbstractVector{<:Real},
            threshold::Symbol
        )
        sp = Matrix{Float64}(site_pool_prob)
        dp = Matrix{Float64}(dark_prob)
        size(sp) == size(dp) ||
            throw(ArgumentError("site_pool_prob and dark_prob must have identical sizes"))
        n_sites = size(sp, 1)
        length(dark_richness) == n_sites ||
            throw(ArgumentError("dark_richness length must match n_sites ($n_sites)"))
        length(observed_richness) == n_sites ||
            throw(ArgumentError("observed_richness length must match n_sites ($n_sites)"))
        length(completeness) == n_sites ||
            throw(ArgumentError("completeness length must match n_sites ($n_sites)"))
        return new(
            method,
            sp,
            dp,
            Float64[Float64(v) for v in dark_richness],
            Int[Int(v) for v in observed_richness],
            Float64[Float64(v) for v in completeness],
            threshold
        )
    end
end

"""
    dark_diversity(comm::AbstractMatrix{<:Real}; method=:beals,
                   threshold=:probabilistic, q_prob=0.05,
                   include_self=false) -> DarkDiversityResult

Estimate site-level dark diversity (absent species belonging to the ecologically suitable
site-specific species pool) from a site × species community matrix `comm`.

# Methods
- `method = :beals` (default): exact Beals (1984) smoothing (Münzbergová & Herben 2004;
  De Cáceres & Legendre 2008), matching `vegan::beals(comm, include = include_self)`:
  ```math
  b_{ij} = \\frac{1}{S_i - \\mathbb{I}(x_{ij} > 0 \\land \\neg\\text{include\\_self})}
  \\sum_{k} \\frac{N_{jk}}{N_k} \\mathbb{I}(x_{ik} > 0),
  ```
  where ``N_k`` is the occurrence count of species ``k`` and ``N_{jk}`` is the co-occurrence
  count of species ``j`` and ``k``.
- `method = :hypergeometric`: Carmona & Pärtel (2021, *Methods in Ecology and Evolution*
  12:1466–1472) exact hypergeometric co-occurrence indication method (matching
  `DarkDiv::DarkDiv(..., method = "Hypergeometric")`), computing standardised effect sizes
  ```math
  \\mathrm{SES}_{jk} = \\frac{M_{jk} - \\mu_{jk}}{\\sigma_{jk}}, \\quad
  \\mu_{jk} = \\frac{n_j n_k}{N}, \\quad
  \\sigma^2_{jk} = \\frac{n_j n_k (N - n_j)(N - n_k)}{N^2 (N - 1)},
  ```
  transforming via the standard normal CDF ``\\Phi(\\mathrm{SES}_{jk})``, and averaging
  across co-occurring species at site ``i``. Requires at least 2 sites.

# Thresholding
- `threshold = :probabilistic` (default): expected dark richness ``\\sum_{j: x_{ij} = 0} p_{ij}``.
- `threshold = :mean`: count of absent species whose suitability ``p_{ij}`` is at least
  that species' mean suitability across sites where it is observed present.
- `threshold = :quantile`: count of absent species whose suitability ``p_{ij}`` is at least
  the `q_prob` quantile (default `0.05`) of that species' suitability across sites where it
  is observed present.
"""
function dark_diversity(
        comm::AbstractMatrix{<:Real};
        method::Symbol = :beals,
        threshold::Symbol = :probabilistic,
        q_prob::Real = 0.05,
        include_self::Bool = false
    )
    method in (:beals, :hypergeometric) ||
        throw(ArgumentError("method must be :beals or :hypergeometric; got :$method"))
    threshold in (:probabilistic, :mean, :quantile) ||
        throw(
        ArgumentError(
            "threshold must be :probabilistic, :mean, or :quantile; got :$threshold"
        )
    )
    qp = Float64(q_prob)
    (isfinite(qp) && 0.0 <= qp <= 1.0) ||
        throw(CommunityDomainError(:q_prob, q_prob, "q_prob must lie in [0, 1]"))

    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    P = Matrix{Bool}(undef, N, S)
    @inbounds for j in 1:S, i in 1:N
        P[i, j] = M[i, j] > 0.0
    end

    obs_rich = Vector{Int}(undef, N)
    @inbounds for i in 1:N
        cnt = 0
        for j in 1:S
            P[i, j] && (cnt += 1)
        end
        obs_rich[i] = cnt
    end

    n_occ = Vector{Int}(undef, S)
    @inbounds for j in 1:S
        cnt = 0
        for i in 1:N
            P[i, j] && (cnt += 1)
        end
        n_occ[j] = cnt
    end

    cooc = zeros(Int, S, S)
    @inbounds for j in 1:S
        cooc[j, j] = n_occ[j]
        for k in (j + 1):S
            cnt = 0
            for i in 1:N
                (P[i, j] && P[i, k]) && (cnt += 1)
            end
            cooc[j, k] = cnt
            cooc[k, j] = cnt
        end
    end

    site_pool_prob = zeros(Float64, N, S)
    if method === :beals
        cond = zeros(Float64, S, S)
        @inbounds for k in 1:S
            nk = n_occ[k]
            nk == 0 && continue
            inv_nk = 1.0 / Float64(nk)
            for j in 1:S
                cond[j, k] = Float64(cooc[j, k]) * inv_nk
            end
        end
        @inbounds for i in 1:N
            si = obs_rich[i]
            si == 0 && continue
            for j in 1:S
                skip_self = !include_self && P[i, j]
                denom = skip_self ? (si - 1) : si
                if denom <= 0
                    site_pool_prob[i, j] = 0.0
                else
                    acc = 0.0
                    for k in 1:S
                        if P[i, k] && (include_self || k != j)
                            acc += cond[j, k]
                        end
                    end
                    site_pool_prob[i, j] = clamp(acc / Float64(denom), 0.0, 1.0)
                end
            end
        end
    else # :hypergeometric
        N >= 2 ||
            throw(
            CommunityDomainError(
                :comm, N,
                "hypergeometric dark diversity requires at least 2 sites"
            )
        )
        Nf = Float64(N)
        ind = fill(NaN, S, S)
        norm_dist = Normal()
        @inbounds for j in 1:S
            nj = Float64(n_occ[j])
            (nj == 0.0 || nj == Nf) && continue
            for k in 1:S
                (!include_self && j == k) && continue
                nk = Float64(n_occ[k])
                (nk == 0.0 || nk == Nf) && continue
                v = (nj * nk * (Nf - nj) * (Nf - nk)) / (Nf * Nf * (Nf - 1.0))
                if v > 0.0
                    mu = (nj * nk) / Nf
                    ses = (Float64(cooc[j, k]) - mu) / sqrt(v)
                    ind[j, k] = cdf(norm_dist, ses)
                end
            end
        end
        @inbounds for i in 1:N
            si = obs_rich[i]
            for j in 1:S
                if n_occ[j] == 0
                    site_pool_prob[i, j] = 0.0
                elseif n_occ[j] == N
                    site_pool_prob[i, j] = 1.0
                else
                    acc = 0.0
                    cnt = 0
                    for k in 1:S
                        if P[i, k] && isfinite(ind[j, k])
                            acc += ind[j, k]
                            cnt += 1
                        end
                    end
                    if cnt > 0
                        site_pool_prob[i, j] = clamp(acc / Float64(cnt), 0.0, 1.0)
                    else
                        denom = (!include_self && P[i, j]) ? (si - 1) : si
                        site_pool_prob[i, j] = denom > 0 ? 0.5 : 0.0
                    end
                end
            end
        end
    end

    dark_prob = Matrix{Float64}(undef, N, S)
    @inbounds for j in 1:S, i in 1:N
        dark_prob[i, j] = P[i, j] ? 0.0 : site_pool_prob[i, j]
    end

    dark_rich = Vector{Float64}(undef, N)
    if threshold === :probabilistic
        @inbounds for i in 1:N
            acc = 0.0
            for j in 1:S
                acc += dark_prob[i, j]
            end
            dark_rich[i] = acc
        end
    else
        tau = fill(Inf, S)
        for j in 1:S
            n_occ[j] == 0 && continue
            pres_vals = Float64[]
            sizehint!(pres_vals, n_occ[j])
            @inbounds for i in 1:N
                P[i, j] && push!(pres_vals, site_pool_prob[i, j])
            end
            if threshold === :mean
                tau[j] = mean(pres_vals)
            else # :quantile
                tau[j] = quantile(pres_vals, qp)
            end
        end
        @inbounds for i in 1:N
            cnt = 0
            for j in 1:S
                if !P[i, j] && site_pool_prob[i, j] > 0.0 && site_pool_prob[i, j] >= tau[j]
                    cnt += 1
                end
            end
            dark_rich[i] = Float64(cnt)
        end
    end

    comp = Float64[_completeness_val(obs_rich[i], dark_rich[i]) for i in 1:N]
    return DarkDiversityResult(
        method, site_pool_prob, dark_prob, dark_rich, obs_rich, comp, threshold
    )
end

"""
    community_completeness(res::DarkDiversityResult) -> Vector{Float64}

Return the Pärtel et al. (2013, *Global Ecology and Biogeography* 22:1185–1193) community
completeness vector ``\\ln(\\text{observed} / \\text{dark})`` from a
[`DarkDiversityResult`](@ref). Positive values indicate sites where observed richness
exceeds locally absent dark diversity; negative values indicate depleted assemblages
relative to their ecological species pool.
"""
function community_completeness(res::DarkDiversityResult)
    return copy(res.completeness)
end

"""
    ShortfallVsDarkResult

Immutable comparison contrasting **epistemic sampling shortfalls** (undetected species that
are actually present at a site or region, estimated by [`chao1`](@ref), [`chao2`](@ref),
and [`sample_coverage`](@ref), and resolvable in principle by further sampling) against
**normative locally absent dark diversity** (species absent from a site yet eligible members
of its ecological pool under [`dark_diversity`](@ref), reflecting a conceptual scope
commitment rather than a sampling deficit; Newman & Peres-Neto 2026). Implements `Tables.jl`
row access.

# Fields
- `method::Symbol`: dark diversity method (`:beals` or `:hypergeometric`).
- `observed_richness_site::Vector{Int}`: observed species richness per site.
- `observed_richness_gamma::Int`: regional observed species richness across all sites.
- `chao1_undetected_site::Vector{Float64}`: per-site Chao1 estimated undetected present
  species ``\\hat{S}_{\\text{Chao1}} - S_{\\text{obs}}`` (`NaN` if abundances are
  non-integer).
- `coverage_deficit_site::Vector{Float64}`: per-site sample-coverage deficit
  ``1 - \\hat{C}(n_i)`` (`NaN` if abundances are non-integer).
- `chao2_regional::ChaoEstimatorResult`: regional incidence-based [`chao2`](@ref) estimate.
- `chao2_undetected_gamma::Float64`: regional Chao2 estimated undetected species
  ``\\hat{S}_{\\text{Chao2}} - S_{\\text{obs},\\gamma}``.
- `dark_diversity_result::DarkDiversityResult`: underlying site-level dark diversity result.
- `dark_richness_site::Vector{Float64}`: locally absent dark diversity per site.
- `completeness_site::Vector{Float64}`: per-site community completeness
  ``\\ln(S_{\\text{obs}} / \\text{dark})``.
- `mean_epistemic_undetected::Float64`: mean per-site Chao1 undetected richness (`NaN` if
  abundances are non-integer).
- `mean_dark_richness::Float64`: mean per-site dark diversity richness.
- `epistemic_vs_normative_ratio::Float64`: ratio `mean_epistemic_undetected / mean_dark_richness`.
"""
struct ShortfallVsDarkResult
    method::Symbol
    observed_richness_site::Vector{Int}
    observed_richness_gamma::Int
    chao1_undetected_site::Vector{Float64}
    coverage_deficit_site::Vector{Float64}
    chao2_regional::ChaoEstimatorResult
    chao2_undetected_gamma::Float64
    dark_diversity_result::DarkDiversityResult
    dark_richness_site::Vector{Float64}
    completeness_site::Vector{Float64}
    mean_epistemic_undetected::Float64
    mean_dark_richness::Float64
    epistemic_vs_normative_ratio::Float64
end

function _is_integer_matrix(M::Matrix{Float64})
    @inbounds for x in M
        if abs(x - round(x)) > 1.0e-9
            return false
        end
    end
    return true
end

"""
    shortfall_vs_dark_diversity(comm::AbstractMatrix{<:Real};
                                method=:beals, threshold=:probabilistic,
                                q_prob=0.05, include_self=false) -> ShortfallVsDarkResult

Jointly compute epistemic sampling shortfalls ([`chao1`](@ref), [`sample_coverage`](@ref),
and regional [`chao2`](@ref)) alongside normative locally absent [`dark_diversity`](@ref)
for a site × species community matrix `comm`.

Demonstrates that even at complete local sampling coverage (``\\hat{C} = 1``, zero
singletons, zero Chao1 epistemic shortfall), site-level dark diversity can remain
substantial whenever species present elsewhere in the regional ecological pool are locally
absent — a conceptual membership-scope commitment rather than an empirical detection gap.
"""
function shortfall_vs_dark_diversity(
        comm::AbstractMatrix{<:Real};
        method::Symbol = :beals,
        threshold::Symbol = :probabilistic,
        q_prob::Real = 0.05,
        include_self::Bool = false
    )
    M = _check_abundance_matrix(comm, :comm)
    N, S = size(M)
    dd = dark_diversity(M; method, threshold, q_prob, include_self)
    ch2 = chao2(M)
    obs_gamma = count(j -> any(i -> M[i, j] > 0.0, 1:N), 1:S)
    ch2_undet = max(0.0, ch2.estimate - Float64(ch2.observed))

    is_int = _is_integer_matrix(M)
    ch1_undet = Vector{Float64}(undef, N)
    cov_def = Vector{Float64}(undef, N)
    if is_int
        for i in 1:N
            row = view(M, i, :)
            c1 = chao1(row)
            ch1_undet[i] = max(0.0, c1.estimate - Float64(c1.observed))
            cov_def[i] = max(0.0, 1.0 - sample_coverage(row))
        end
    else
        fill!(ch1_undet, NaN)
        fill!(cov_def, NaN)
    end

    mean_epist = is_int ? mean(ch1_undet) : NaN
    mean_dark = mean(dd.dark_richness)
    ratio = if isnan(mean_epist)
        NaN
    elseif mean_dark > 0.0
        mean_epist / mean_dark
    elseif mean_epist == 0.0
        NaN
    else
        Inf
    end

    return ShortfallVsDarkResult(
        method,
        copy(dd.observed_richness),
        obs_gamma,
        ch1_undet,
        cov_def,
        ch2,
        ch2_undet,
        dd,
        copy(dd.dark_richness),
        copy(dd.completeness),
        mean_epist,
        mean_dark,
        ratio
    )
end
