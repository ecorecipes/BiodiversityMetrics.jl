# Hill numbers, Leinster-Cobbold similarity-sensitive diversity, Jost (2007) multiplicative
# alpha-beta-gamma partitioning, Chao1/Chao2 richness estimators, sample coverage, and
# Chao et al. (2014) analytical rarefaction and extrapolation.

# ==============================================================================
# 1. Hill numbers & classical diversity indices
# ==============================================================================

"""
    hill_number(abundances::AbstractVector{<:Real}, q::Real=1.0) -> Float64
    hill_number(comm::AbstractMatrix{<:Real}, q::Real=1.0) -> Vector{Float64}

Compute the Hill number (effective number of species) of order `q ≥ 0` (Hill 1973; Jost
2006) for a species abundance vector or each site (row) of a site × species community
matrix `comm`:

```math
{}^q D(p) = \\left(\\sum_{p_i > 0} p_i^q\\right)^{\\frac{1}{1 - q}},
```

with exact limits at `q = 0` (species richness ``S``), `q = 1` (exponential Shannon entropy
``\\exp(-\\sum p_i \\ln p_i)``), `q = 2` (inverse Simpson concentration
``1 / \\sum p_i^2``), and `q = Inf` (inverse Berger–Parker dominance ``1 / \\max_i p_i``).
Returns `0.0` for an all-zero abundance vector.
"""
function hill_number(abundances::AbstractVector{<:Real}, q::Real = 1.0)
    x = _check_nonneg_vector(abundances, :abundances)
    qf = _check_order_q(q)
    tot = sum(x)
    tot == 0.0 && return 0.0
    if qf == 0.0
        return Float64(count(>(0.0), x))
    elseif abs(qf - 1.0) < 1.0e-10
        h = 0.0
        @inbounds for xi in x
            if xi > 0.0
                p = xi / tot
                h -= p * log(p)
            end
        end
        return exp(h)
    elseif qf == 2.0
        s2 = 0.0
        @inbounds for xi in x
            if xi > 0.0
                p = xi / tot
                s2 += p * p
            end
        end
        return 1.0 / s2
    elseif isinf(qf)
        pmax = maximum(x) / tot
        return 1.0 / pmax
    else
        sq = 0.0
        @inbounds for xi in x
            if xi > 0.0
                p = xi / tot
                sq += p^qf
            end
        end
        return sq^(1.0 / (1.0 - qf))
    end
end

function hill_number(comm::AbstractMatrix{<:Real}, q::Real = 1.0)
    M = _check_abundance_matrix(comm, :comm)
    _check_order_q(q)
    return Float64[hill_number(view(M, i, :), q) for i in axes(M, 1)]
end

"""
    shannon_entropy(abundances::AbstractVector{<:Real}; base=MathConstants.e) -> Float64
    shannon_entropy(comm::AbstractMatrix{<:Real}; base=MathConstants.e) -> Vector{Float64}

Compute the Shannon–Wiener entropy ``H = -\\sum_{p_i > 0} p_i \\log_b(p_i)`` (default natural
logarithm, `base = MathConstants.e`). Returns `0.0` for an empty assemblage.
"""
function shannon_entropy(abundances::AbstractVector{<:Real}; base::Real = MathConstants.e)
    x = _check_nonneg_vector(abundances, :abundances)
    b = Float64(base)
    (isfinite(b) && b > 0.0 && b != 1.0) ||
        throw(CommunityDomainError(:base, base, "logarithm base must be positive and != 1"))
    tot = sum(x)
    tot == 0.0 && return 0.0
    h = 0.0
    @inbounds for xi in x
        if xi > 0.0
            p = xi / tot
            h -= p * log(p)
        end
    end
    return b == MathConstants.e ? h : h / log(b)
end

function shannon_entropy(comm::AbstractMatrix{<:Real}; base::Real = MathConstants.e)
    M = _check_abundance_matrix(comm, :comm)
    return Float64[shannon_entropy(view(M, i, :); base) for i in axes(M, 1)]
end

"""
    simpson_index(abundances::AbstractVector{<:Real}; kind=:gini_simpson) -> Float64
    simpson_index(comm::AbstractMatrix{<:Real}; kind=:gini_simpson) -> Vector{Float64}

Compute a Simpson-family diversity or concentration index:

- `kind = :gini_simpson` (default): ``1 - \\sum_i p_i^2`` (matches `vegan::diversity(..., "simpson")`).
- `kind = :concentration`: ``\\lambda = \\sum_i p_i^2`` (Simpson concentration).
- `kind = :inverse`: ``1 / \\sum_i p_i^2 = {}^2 D`` (matches `vegan::diversity(..., "invsimpson")`).
"""
function simpson_index(abundances::AbstractVector{<:Real}; kind::Symbol = :gini_simpson)
    kind in (:gini_simpson, :concentration, :inverse) ||
        throw(ArgumentError("kind must be :gini_simpson, :concentration, or :inverse; got :$kind"))
    x = _check_nonneg_vector(abundances, :abundances)
    tot = sum(x)
    tot == 0.0 && return 0.0
    s2 = 0.0
    @inbounds for xi in x
        if xi > 0.0
            p = xi / tot
            s2 += p * p
        end
    end
    if kind === :gini_simpson
        return 1.0 - s2
    elseif kind === :concentration
        return s2
    else
        return 1.0 / s2
    end
end

function simpson_index(comm::AbstractMatrix{<:Real}; kind::Symbol = :gini_simpson)
    M = _check_abundance_matrix(comm, :comm)
    return Float64[simpson_index(view(M, i, :); kind) for i in axes(M, 1)]
end

"""
    pielou_evenness(abundances::AbstractVector{<:Real}) -> Float64
    pielou_evenness(comm::AbstractMatrix{<:Real}) -> Vector{Float64}

Compute Pielou's evenness ``J = H / \\ln S``, where ``H`` is natural-log Shannon entropy and
``S`` is species richness. Returns `NaN` when ``S \\le 1``.
"""
function pielou_evenness(abundances::AbstractVector{<:Real})
    x = _check_nonneg_vector(abundances, :abundances)
    s = count(>(0.0), x)
    s <= 1 && return NaN
    return shannon_entropy(x) / log(Float64(s))
end

function pielou_evenness(comm::AbstractMatrix{<:Real})
    M = _check_abundance_matrix(comm, :comm)
    return Float64[pielou_evenness(view(M, i, :)) for i in axes(M, 1)]
end

# ==============================================================================
# 2. Leinster-Cobbold (2012) similarity-sensitive diversity & profiles
# ==============================================================================

"""
    similarity_from_distance(D::AbstractMatrix{<:Real}; scale=1.0,
                             transform=:exponential) -> Matrix{Float64}

Convert a pairwise dissimilarity matrix `D` into a species similarity matrix ``Z`` with
``Z_{ii} = 1`` and ``0 \\le Z_{ij} \\le 1`` for use in [`leinster_cobbold_diversity`](@ref):

- `transform = :exponential` (default, Leinster & Cobbold 2012): ``Z_{ij} = \\exp(-d_{ij} / \\text{scale})``.
- `transform = :linear` (Chao et al. 2019 threshold kernel): ``Z_{ij} = \\max(0, 1 - d_{ij} / \\text{scale})``.
"""
function similarity_from_distance(
        D::AbstractMatrix{<:Real}; scale::Real = 1.0,
        transform::Symbol = :exponential
    )
    Dm = _check_dissimilarity_matrix(D, :D)
    s = Float64(scale)
    (isfinite(s) && s > 0.0) ||
        throw(CommunityDomainError(:scale, scale, "scale must be finite and positive"))
    transform in (:exponential, :linear) ||
        throw(ArgumentError("transform must be :exponential or :linear; got :$transform"))
    n = size(Dm, 1)
    Z = Matrix{Float64}(undef, n, n)
    if transform === :exponential
        @inbounds for j in 1:n, i in 1:n
            Z[i, j] = i == j ? 1.0 : exp(-Dm[i, j] / s)
        end
    else
        @inbounds for j in 1:n, i in 1:n
            Z[i, j] = i == j ? 1.0 : max(0.0, 1.0 - Dm[i, j] / s)
        end
    end
    return Z
end

function _check_similarity_matrix(Z::AbstractMatrix{<:Real}, n::Int)
    size(Z) == (n, n) ||
        throw(
        CommunityDomainError(
            :Z, size(Z),
            "similarity matrix Z must have size ($n, $n)"
        )
    )
    Zm = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        val = Float64(Z[i, j])
        (isfinite(val) && val >= 0.0) ||
            throw(
            CommunityDomainError(
                :Z, Z[i, j],
                "similarity matrix Z must be finite and nonnegative"
            )
        )
        Zm[i, j] = val
    end
    @inbounds for i in 1:n
        Zm[i, i] > 0.0 ||
            throw(
            CommunityDomainError(
                :Z, Zm[i, i],
                "diagonal entries Z[i, i] must be strictly positive"
            )
        )
    end
    return Zm
end

"""
    leinster_cobbold_diversity(abundances::AbstractVector{<:Real},
                               Z::AbstractMatrix{<:Real}, q::Real=1.0) -> Float64
    leinster_cobbold_diversity(comm::AbstractMatrix{<:Real},
                               Z::AbstractMatrix{<:Real}, q::Real=1.0) -> Vector{Float64}

Compute the Leinster–Cobbold (2012, *Ecology* 93:477–489) similarity-sensitive diversity
of order `q ≥ 0` given species similarity matrix `Z` (with ``Z_{ij} \\ge 0``, ``Z_{ii} > 0``):

```math
{}^q D^Z(p) = \\left(\\sum_{p_i > 0} p_i (Z p)_i^{q - 1}\\right)^{\\frac{1}{1 - q}},
```

with exact limits at `q = 0` (``\\sum_{p_i > 0} p_i / (Z p)_i``), `q = 1`
(``\\exp(-\\sum_{p_i > 0} p_i \\ln (Z p)_i)``), `q = 2` (``1 / (p^\\top Z p)``), and
`q = Inf` (``1 / \\max_{p_i > 0} (Z p)_i``). Reduces identically to [`hill_number`](@ref)
when ``Z = I``.
"""
function leinster_cobbold_diversity(
        abundances::AbstractVector{<:Real},
        Z::AbstractMatrix{<:Real}, q::Real = 1.0
    )
    x = _check_nonneg_vector(abundances, :abundances)
    qf = _check_order_q(q)
    n = length(x)
    Zm = _check_similarity_matrix(Z, n)
    tot = sum(x)
    tot == 0.0 && return 0.0
    p = x ./ tot
    zp = Zm * p
    if qf == 0.0
        s = 0.0
        @inbounds for i in 1:n
            if p[i] > 0.0
                s += p[i] / zp[i]
            end
        end
        return s
    elseif abs(qf - 1.0) < 1.0e-10
        h = 0.0
        @inbounds for i in 1:n
            if p[i] > 0.0
                h -= p[i] * log(zp[i])
            end
        end
        return exp(h)
    elseif qf == 2.0
        s2 = 0.0
        @inbounds for i in 1:n
            if p[i] > 0.0
                s2 += p[i] * zp[i]
            end
        end
        return 1.0 / s2
    elseif isinf(qf)
        zmax = 0.0
        @inbounds for i in 1:n
            if p[i] > 0.0 && zp[i] > zmax
                zmax = zp[i]
            end
        end
        return 1.0 / zmax
    else
        acc = 0.0
        @inbounds for i in 1:n
            if p[i] > 0.0
                acc += p[i] * zp[i]^(qf - 1.0)
            end
        end
        return acc^(1.0 / (1.0 - qf))
    end
end

function leinster_cobbold_diversity(
        comm::AbstractMatrix{<:Real},
        Z::AbstractMatrix{<:Real}, q::Real = 1.0
    )
    M = _check_abundance_matrix(comm, :comm)
    _check_order_q(q)
    Zm = _check_similarity_matrix(Z, size(M, 2))
    return Float64[leinster_cobbold_diversity(view(M, i, :), Zm, q) for i in axes(M, 1)]
end

"""
    DiversityProfile

Immutable diversity profile storing effective diversity values across a grid of orders `qs`.
Implements `Tables.jl` row access (`(; q, diversity)`).
"""
struct DiversityProfile
    qs::Vector{Float64}
    values::Vector{Float64}
    similarity_sensitive::Bool
    function DiversityProfile(
            qs::AbstractVector{<:Real}, values::AbstractVector{<:Real},
            similarity_sensitive::Bool
        )
        length(qs) == length(values) ||
            throw(ArgumentError("qs and values must have equal length"))
        return new(
            Float64[Float64(q) for q in qs], Float64[Float64(v) for v in values],
            similarity_sensitive
        )
    end
end

"""
    diversity_profile(abundances::AbstractVector{<:Real}; qs=collect(0.0:0.25:3.0),
                      Z=nothing) -> DiversityProfile

Evaluate a full Hill-number diversity profile (or Leinster–Cobbold similarity-sensitive
profile when similarity matrix `Z` is supplied) over orders `qs`.
"""
function diversity_profile(
        abundances::AbstractVector{<:Real};
        qs::AbstractVector{<:Real} = collect(0.0:0.25:3.0),
        Z::Union{Nothing, AbstractMatrix{<:Real}} = nothing
    )
    x = _check_nonneg_vector(abundances, :abundances)
    isempty(qs) && throw(CommunityDomainError(:qs, qs, "qs must be non-empty"))
    qvec = Float64[_check_order_q(q) for q in qs]
    if Z === nothing
        vals = Float64[hill_number(x, q) for q in qvec]
        return DiversityProfile(qvec, vals, false)
    else
        Zm = _check_similarity_matrix(Z, length(x))
        vals = Float64[leinster_cobbold_diversity(x, Zm, q) for q in qvec]
        return DiversityProfile(qvec, vals, true)
    end
end

# ==============================================================================
# 3. Jost (2007) multiplicative alpha-beta-gamma partitioning
# ==============================================================================

"""
    AlphaBetaGammaResult

Immutable result of Jost (2007, *Ecology* 88:2427–2439) multiplicative diversity
partitioning satisfying the exact identity `gamma == alpha * beta`.

Fields:
- `q::Float64`: Hill-number order.
- `alpha::Float64`: effective within-community (alpha) diversity.
- `beta::Float64`: effective number of completely distinct communities (`gamma / alpha`).
- `gamma::Float64`: pooled regional (gamma) diversity.
- `weights::Vector{Float64}`: normalised site weights summing to 1.
- `site_diversities::Vector{Float64}`: individual site Hill numbers ``{}^q D_k``.
- `n_sites::Int`: number of sites included.
- `effective_n_sites::Float64`: upper bound ``{}^q D(w)`` attained by `beta` when sites
  share zero species.
"""
struct AlphaBetaGammaResult
    q::Float64
    alpha::Float64
    beta::Float64
    gamma::Float64
    weights::Vector{Float64}
    site_diversities::Vector{Float64}
    n_sites::Int
    effective_n_sites::Float64
end

"""
    alpha_beta_gamma(comm::AbstractMatrix{<:Real}, q::Real=1.0;
                     weights=:equal) -> AlphaBetaGammaResult

Partition a site × species community matrix `comm` into multiplicative alpha, beta, and
gamma Hill numbers (Jost 2007, *Ecology* 88:2427–2439, Eqs. 11a–11b), satisfying
``{}^q D_\\gamma = {}^q D_\\alpha \\times {}^q D_\\beta`` identically for arbitrary site
weights and any order `q ≥ 0`:

- `weights = :equal` (default): equal site weights ``w_k = 1 / N``.
- `weights = :abundance`: weights proportional to site total abundances ``w_k = n_k / \\sum_m n_m``.
- `weights::AbstractVector{<:Real}`: custom nonnegative site weights (normalised to sum to 1).

Requires every site with positive weight to have positive total abundance.
"""
function alpha_beta_gamma(
        comm::AbstractMatrix{<:Real}, q::Real = 1.0;
        weights::Union{Symbol, AbstractVector{<:Real}} = :equal
    )
    M = _check_abundance_matrix(comm, :comm)
    qf = _check_order_q(q)
    N, S = size(M)
    row_sums = vec(sum(M; dims = 2))
    w = if weights === :equal
        fill(1.0 / N, N)
    elseif weights === :abundance
        tot = sum(row_sums)
        tot > 0.0 ||
            throw(
            CommunityDomainError(
                :comm, tot,
                "community matrix has zero total abundance"
            )
        )
        row_sums ./ tot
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
        wv ./ sw
    else
        throw(ArgumentError("weights must be :equal, :abundance, or a nonnegative vector; got $weights"))
    end
    P = zeros(Float64, N, S)
    site_divs = zeros(Float64, N)
    for k in 1:N
        if row_sums[k] > 0.0
            @inbounds for j in 1:S
                P[k, j] = M[k, j] / row_sums[k]
            end
            site_divs[k] = hill_number(view(P, k, :), qf)
        elseif w[k] > 0.0
            throw(
                CommunityDomainError(
                    :comm, k,
                    "site $k has positive weight but zero total abundance"
                )
            )
        end
    end
    # Pooled species proportions p_bar = sum_k w_k p_{k, :}
    p_bar = zeros(Float64, S)
    for j in 1:S
        acc = 0.0
        @inbounds for k in 1:N
            acc += w[k] * P[k, j]
        end
        p_bar[j] = acc
    end
    gamma = hill_number(p_bar, qf)
    alpha = if qf == 0.0
        n_pos = count(>(0.0), w)
        sum(site_divs[k] for k in 1:N if w[k] > 0.0) / n_pos
    elseif abs(qf - 1.0) < 1.0e-10
        h_alpha = 0.0
        for k in 1:N
            w[k] > 0.0 || continue
            h_alpha += w[k] * shannon_entropy(view(P, k, :))
        end
        exp(h_alpha)
    elseif isinf(qf)
        wmax = maximum(w)
        wpmax = 0.0
        @inbounds for k in 1:N
            w[k] > 0.0 || continue
            for j in 1:S
                v = w[k] * P[k, j]
                v > wpmax && (wpmax = v)
            end
        end
        wmax / wpmax
    else
        num = 0.0
        den = 0.0
        for k in 1:N
            w[k] > 0.0 || continue
            wkq = w[k]^qf
            den += wkq
            spq = 0.0
            @inbounds for j in 1:S
                P[k, j] > 0.0 && (spq += P[k, j]^qf)
            end
            num += wkq * spq
        end
        (num / den)^(1.0 / (1.0 - qf))
    end
    beta = alpha > 0.0 ? gamma / alpha : 0.0
    eff_n = hill_number(w, qf)
    return AlphaBetaGammaResult(qf, alpha, beta, gamma, w, site_divs, N, eff_n)
end

# ==============================================================================
# 4. Chao1, Chao2, Sample Coverage, & Chao et al. (2014) Rarefaction/Extrapolation
# ==============================================================================

"""
    ChaoEstimatorResult

Immutable result of asymptotic species richness estimation ([`chao1`](@ref) or
[`chao2`](@ref)) with Chao (1987) analytical standard error and log-normal confidence
interval.
"""
struct ChaoEstimatorResult
    estimator::Symbol
    observed::Int
    estimate::Float64
    se::Float64
    lower::Float64
    upper::Float64
    f1::Int
    f2::Int
    sample_size::Int
    bias_corrected::Bool
    conf::Float64
end

function _chao_asymptotic(
        s_obs::Int, f1::Int, f2::Int, n::Int, estimator::Symbol,
        conf::Float64
    )
    (0.0 < conf < 1.0) ||
        throw(CommunityDomainError(:conf, conf, "conf must lie strictly between 0 and 1"))
    z = quantile(Normal(), 0.5 + 0.5 * conf)
    n <= 1 &&
        return ChaoEstimatorResult(
        estimator, s_obs, Float64(s_obs), 0.0, Float64(s_obs),
        Float64(s_obs), f1, f2, n, false, conf
    )
    c_n = (n - 1.0) / n
    bias_corr = (f2 == 0)
    f0 = if f2 > 0
        c_n * (f1 * f1) / (2.0 * f2)
    else
        c_n * (f1 * (f1 - 1.0)) / 2.0
    end
    est = s_obs + f0
    v = if f2 > 0
        r = f1 / f2
        f2 * (0.5 * c_n * r^2 + c_n^2 * r^3 + 0.25 * c_n^2 * r^4)
    elseif f1 > 0
        max(
            0.0,
            0.5 * c_n * f1 * (f1 - 1.0) +
                0.25 * c_n^2 * f1 * (2.0 * f1 - 1.0)^2 -
                0.25 * c_n^2 * (f1^4) / max(est, 1.0)
        )
    else
        0.0
    end
    se = sqrt(max(v, 0.0))
    if f0 > 0.0 && v > 0.0
        K = exp(z * sqrt(log1p(v / (f0 * f0))))
        lo = s_obs + f0 / K
        hi = s_obs + f0 * K
    else
        # Zero undetected estimate: fallback interval at observed richness
        lo = Float64(s_obs)
        hi = Float64(s_obs)
    end
    return ChaoEstimatorResult(
        estimator, s_obs, est, se, lo, hi, f1, f2, n, bias_corr,
        conf
    )
end

"""
    chao1(counts::AbstractVector{<:Real}; conf=0.95) -> ChaoEstimatorResult

Compute the Chao1 asymptotic species richness estimator (Chao 1984, 1987; Chao et al. 2014)
from individual abundance counts, including the finite-sample ``(n - 1) / n`` factor
(matching `iNEXT::ChaoRichness`), analytical standard error, and log-normal confidence
interval at level `conf`.
"""
function chao1(counts::AbstractVector{<:Real}; conf::Real = 0.95)
    c = _check_integer_counts(counts, :counts)
    n = sum(c)
    s_obs = count(>(0), c)
    f1 = count(==(1), c)
    f2 = count(==(2), c)
    return _chao_asymptotic(s_obs, f1, f2, n, :chao1, Float64(conf))
end

"""
    chao2(comm::AbstractMatrix{<:Real}; conf=0.95) -> ChaoEstimatorResult
    chao2(incidence_counts::AbstractVector{<:Real}, n_samples::Integer;
          conf=0.95) -> ChaoEstimatorResult

Compute the Chao2 incidence-based asymptotic species richness estimator (Chao 1987) from
either a site × species community matrix (automatically binarised to presence/absence) or a
vector of species incidence frequencies across `n_samples` sampling units.
"""
function chao2(comm::AbstractMatrix{<:Real}; conf::Real = 0.95)
    M = _check_abundance_matrix(comm, :comm)
    T = size(M, 1)
    inc = Int[count(>(0.0), view(M, :, j)) for j in axes(M, 2)]
    return chao2(inc, T; conf)
end

function chao2(
        incidence_counts::AbstractVector{<:Real}, n_samples::Integer;
        conf::Real = 0.95
    )
    T = Int(n_samples)
    T >= 1 || throw(CommunityDomainError(:n_samples, n_samples, "n_samples must be >= 1"))
    y = _check_integer_counts(incidence_counts, :incidence_counts)
    all(<=(T), y) ||
        throw(
        CommunityDomainError(
            :incidence_counts, maximum(y),
            "incidence count cannot exceed n_samples ($T)"
        )
    )
    s_obs = count(>(0), y)
    q1 = count(==(1), y)
    q2 = count(==(2), y)
    return _chao_asymptotic(s_obs, q1, q2, T, :chao2, Float64(conf))
end

"""
    sample_coverage(counts::AbstractVector{<:Real}) -> Float64

Compute the Chao & Jost (2012, *Ecology* 93:2533–2547) sample coverage estimator
``\\hat{C}(n)`` for individual abundance counts:

```math
\\hat{C}(n) = 1 - \\frac{f_1}{n}\\left[\\frac{(n - 1) f_1}{(n - 1) f_1 + 2 f_2}\\right],
```

returning `1.0` when there are no singletons (``f_1 = 0``) or `0.0` for an empty sample.
"""
function sample_coverage(counts::AbstractVector{<:Real})
    c = _check_integer_counts(counts, :counts)
    n = sum(c)
    n == 0 && return 0.0
    n == 1 && return 0.0
    f1 = count(==(1), c)
    f2 = count(==(2), c)
    f1 == 0 && return 1.0
    denom = (n - 1.0) * f1 + 2.0 * f2
    denom <= 0.0 && return 1.0
    return 1.0 - (f1 / n) * ((n - 1.0) * f1 / denom)
end

function _rarefy_coverage_int(pos::Vector{Int}, n::Int, m::Int)
    m >= n && return _extrapolate_coverage(pos, n, Float64(m))
    m <= 0 && return 0.0
    n <= 1 && return 0.0
    l_den = _logchoose(n - 1, m)
    s = 0.0
    @inbounds for xi in pos
        rem = n - xi
        if rem >= m
            s += (xi / n) * exp(_logchoose(rem, m) - l_den)
        end
    end
    return clamp(1.0 - s, 0.0, 1.0)
end

function _extrapolate_coverage(pos::Vector{Int}, n::Int, m::Float64)
    n <= 1 && return 0.0
    f1 = count(==(1), pos)
    f2 = count(==(2), pos)
    f1 == 0 && return 1.0
    denom = (n - 1.0) * f1 + 2.0 * f2
    denom <= 0.0 && return 1.0
    ratio = ((n - 1.0) * f1) / denom
    m_star = max(0.0, m - n)
    return clamp(1.0 - (f1 / n) * ratio^(m_star + 1.0), 0.0, 1.0)
end

function _coverage_at_size(pos::Vector{Int}, n::Int, m::Float64)
    if m >= n
        return _extrapolate_coverage(pos, n, m)
    elseif m <= 1.0
        return _rarefy_coverage_int(pos, n, 1) * max(m, 0.0)
    else
        m_lo = floor(Int, m)
        m_hi = ceil(Int, m)
        m_lo == m_hi && return _rarefy_coverage_int(pos, n, m_lo)
        c_lo = _rarefy_coverage_int(pos, n, m_lo)
        c_hi = _rarefy_coverage_int(pos, n, m_hi)
        return c_lo + (m - m_lo) * (c_hi - c_lo)
    end
end

function _chao_wang_jost_entropy(pos::Vector{Int}, n::Int)
    n <= 1 && return 0.0
    # Exact first term: sum_{X_i >= 1} (X_i / n) * (digamma(n) - digamma(X_i))
    # Computed directly via harmonic numbers H_{n-1} - H_{X_i - 1} for exact accuracy.
    harm = Vector{Float64}(undef, n)
    harm[1] = 0.0
    @inbounds for k in 2:n
        harm[k] = harm[k - 1] + 1.0 / (k - 1)
    end
    h_n = harm[n]
    s1 = 0.0
    @inbounds for xi in pos
        s1 += (xi / n) * (h_n - harm[xi])
    end
    f1 = count(==(1), pos)
    f2 = count(==(2), pos)
    A = if f2 > 0
        (2.0 * f2) / ((n - 1.0) * f1 + 2.0 * f2)
    elseif f1 > 0
        2.0 / ((n - 1.0) * (f1 - 1.0) + 2.0)
    else
        1.0
    end
    s2 = if f1 == 0 || A >= 1.0
        0.0
    else
        one_m_A = 1.0 - A
        # Accumulate sum_{r=1}^{n-1} (1 - A)^r / r
        series = 0.0
        pow = 1.0
        for r in 1:(n - 1)
            pow *= one_m_A
            series += pow / r
        end
        (f1 / n) * (one_m_A^(1 - n)) * (-log(A) - series)
    end
    return max(0.0, s1 + s2)
end

function _rarefy_q_int(pos::Vector{Int}, n::Int, m::Int, q::Float64)
    m == n && return hill_number(Float64.(pos), q)
    m <= 0 && return 0.0
    m == 1 && return 1.0
    s_obs = length(pos)
    if q == 0.0
        l_den = _logchoose(n, m)
        s = 0.0
        @inbounds for xi in pos
            rem = n - xi
            if rem >= m
                s += exp(_logchoose(rem, m) - l_den)
            end
        end
        return Float64(s_obs) - s
    elseif abs(q - 1.0) < 1.0e-10
        # Exact Chao et al. (2014) Eq. 4b
        l_den = _logchoose(n, m)
        h = 0.0
        for k in 1:m
            fk = 0.0
            @inbounds for xi in pos
                if xi >= k && (n - xi) >= (m - k)
                    fk += exp(_logchoose(xi, k) + _logchoose(n - xi, m - k) - l_den)
                end
            end
            if fk > 0.0
                pk = k / m
                h -= pk * log(pk) * fk
            end
        end
        return exp(h)
    elseif q == 2.0
        # Exact Chao et al. (2014) Eq. 4c
        p2 = 0.0
        denom = Float64(n) * (n - 1.0)
        @inbounds for xi in pos
            p2 += xi * (xi - 1.0) / denom
        end
        return 1.0 / (1.0 / m + ((m - 1.0) / m) * p2)
    else
        # General q >= 0 exact hypergeometric expectation of sum_i (K_i / m)^q
        l_den = _logchoose(n, m)
        acc = 0.0
        for k in 1:m
            fk = 0.0
            @inbounds for xi in pos
                if xi >= k && (n - xi) >= (m - k)
                    fk += exp(_logchoose(xi, k) + _logchoose(n - xi, m - k) - l_den)
                end
            end
            if fk > 0.0
                acc += (k / m)^q * fk
            end
        end
        return acc^(1.0 / (1.0 - q))
    end
end

function _extrapolate_q(pos::Vector{Int}, n::Int, m::Float64, q::Float64)
    m_star = m - n
    m_star <= 0.0 && return hill_number(Float64.(pos), q)
    s_obs = length(pos)
    f1 = count(==(1), pos)
    f2 = count(==(2), pos)
    if q == 0.0
        f0 = f2 > 0 ? ((n - 1.0) / n) * (f1 * f1) / (2.0 * f2) :
            ((n - 1.0) / n) * (f1 * (f1 - 1.0)) / 2.0
        (f0 <= 0.0 || f1 == 0) && return Float64(s_obs)
        step = f1 / (n * f0 + f1)
        return Float64(s_obs) + f0 * (1.0 - (1.0 - step)^m_star)
    elseif abs(q - 1.0) < 1.0e-10
        d_obs = hill_number(Float64.(pos), 1.0)
        d_asy = exp(_chao_wang_jost_entropy(pos, n))
        d0 = d_asy - d_obs
        d0 <= 1.0e-15 && return d_obs
        # Smooth C^1 linkage across m = n using exact one-step increment at n-1 -> n
        d_nm1 = n >= 2 ? _rarefy_q_int(pos, n, n - 1, 1.0) : 1.0
        d1 = max(0.0, d_obs - d_nm1)
        d1 <= 0.0 && return d_obs
        ratio = d0 / (d0 + d1)
        return d_obs + d0 * (1.0 - ratio^m_star)
    elseif q == 2.0
        n <= 1 && return 1.0
        p2 = 0.0
        denom = Float64(n) * (n - 1.0)
        @inbounds for xi in pos
            p2 += xi * (xi - 1.0) / denom
        end
        return 1.0 / (1.0 / m + ((m - 1.0) / m) * p2)
    else
        # Smooth interpolation between q=0, q=1, q=2 or asymptotic Chao-Jost approximation
        # via exact order-q asymptotic estimator + smooth C^1 linkage at n
        d_obs = hill_number(Float64.(pos), q)
        d_nm1 = n >= 2 ? _rarefy_q_int(pos, n, n - 1, q) : 1.0
        d1 = max(0.0, d_obs - d_nm1)
        # Asymptotic upper bound using bootstrap assemblage probabilities
        p_hat = _bootstrap_assemblage_probs(pos, n)
        d_asy = max(d_obs, hill_number(p_hat, q))
        d0 = d_asy - d_obs
        (d0 <= 1.0e-15 || d1 <= 0.0) && return d_obs
        return d_obs + d0 * (1.0 - (d0 / (d0 + d1))^m_star)
    end
end

function _diversity_at_size(pos::Vector{Int}, n::Int, m::Float64, q::Float64)
    if m >= n
        return _extrapolate_q(pos, n, m, q)
    elseif q == 2.0
        # Exact closed form for all continuous m >= 1
        m <= 1.0 && return 1.0
        n <= 1 && return 1.0
        p2 = 0.0
        denom = Float64(n) * (n - 1.0)
        @inbounds for xi in pos
            p2 += xi * (xi - 1.0) / denom
        end
        return 1.0 / (1.0 / m + ((m - 1.0) / m) * p2)
    else
        m_lo = max(1, floor(Int, m))
        m_hi = max(1, ceil(Int, m))
        m_lo == m_hi && return _rarefy_q_int(pos, n, m_lo, q)
        v_lo = _rarefy_q_int(pos, n, m_lo, q)
        v_hi = _rarefy_q_int(pos, n, m_hi, q)
        return v_lo + (m - m_lo) * (v_hi - v_lo)
    end
end

function _bootstrap_assemblage_probs(pos::Vector{Int}, n::Int)
    f1 = count(==(1), pos)
    f2 = count(==(2), pos)
    c_hat = sample_coverage(pos)
    f0 = f2 > 0 ? ((n - 1.0) / n) * (f1 * f1) / (2.0 * f2) :
        ((n - 1.0) / n) * (f1 * (f1 - 1.0)) / 2.0
    f0_int = max(0, ceil(Int, f0))
    # Chao et al. (2014) Appendix G bootstrap species relative abundances
    denom = 0.0
    @inbounds for xi in pos
        pi_emp = xi / n
        denom += pi_emp * (1.0 - pi_emp)^n
    end
    lambda_hat = denom > 0.0 ? (1.0 - c_hat) / denom : 0.0
    probs = Vector{Float64}(undef, length(pos) + f0_int)
    @inbounds for (i, xi) in enumerate(pos)
        pi_emp = xi / n
        probs[i] = max(0.0, pi_emp * (1.0 - lambda_hat * (1.0 - pi_emp)^n))
    end
    if f0_int > 0
        p_unseen = max(0.0, (1.0 - c_hat) / f0_int)
        @inbounds for k in 1:f0_int
            probs[length(pos) + k] = p_unseen
        end
    end
    s = sum(probs)
    s > 0.0 && (probs ./= s)
    return probs
end

"""
    RarefactionExtrapolationResult

Immutable result of Chao et al. (2014, *Ecological Monographs* 84:45–67) individual-based
rarefaction and extrapolation across sample sizes and diversity orders `qs`. Implements
`Tables.jl` row access.
"""
struct RarefactionExtrapolationResult
    sizes::Vector{Float64}
    qs::Vector{Float64}
    diversity::Matrix{Float64}      # length(sizes) x length(qs)
    se::Union{Nothing, Matrix{Float64}}
    lower::Union{Nothing, Matrix{Float64}}
    upper::Union{Nothing, Matrix{Float64}}
    coverage::Vector{Float64}
    method::Vector{Symbol}          # :rarefaction, :observed, :extrapolation
    observed_n::Int
    observed_richness::Int
    observed_coverage::Float64
    n_boot::Int
    conf::Float64
    boot_draws::Union{Nothing, Array{Float64, 3}} # n_boot x length(sizes) x length(qs)
end

"""
    rarefaction_extrapolation(counts::AbstractVector{<:Real}; sizes=nothing,
                              qs=[0.0, 1.0, 2.0], n_boot=0, seed=1,
                              conf=0.95) -> RarefactionExtrapolationResult

Compute exact Chao et al. (2014, *Ecological Monographs* 84:45–67) analytical rarefaction
(interpolation for ``m < n``) and extrapolation (for ``m > n``) curves for Hill numbers of
orders `qs` and sample coverage ``\\hat{C}(m)``.

When `n_boot > 0`, computes bootstrap standard errors and normal-approximation confidence
intervals at level `conf` using Chao et al. (2014) Appendix G bootstrap assemblages driven
by a seeded `Random.Xoshiro(seed)`.
"""
function rarefaction_extrapolation(
        counts::AbstractVector{<:Real};
        sizes::Union{Nothing, AbstractVector{<:Real}} = nothing,
        qs::AbstractVector{<:Real} = [0.0, 1.0, 2.0],
        n_boot::Integer = 0, seed::Integer = 1, conf::Real = 0.95
    )
    c = _check_integer_counts(counts, :counts)
    pos = filter(>(0), c)
    n = sum(pos)
    n >= 1 || throw(CommunityDomainError(:counts, n, "total count must be >= 1"))
    isempty(qs) && throw(CommunityDomainError(:qs, qs, "qs must be non-empty"))
    qvec = Float64[_check_order_q(q) for q in qs]
    nb = Int(n_boot)
    nb >= 0 || throw(CommunityDomainError(:n_boot, n_boot, "n_boot must be >= 0"))
    cf = Float64(conf)
    (0.0 < cf < 1.0) ||
        throw(CommunityDomainError(:conf, conf, "conf must lie strictly between 0 and 1"))
    m_vec = if sizes === nothing
        s_lo = unique(round.(Int, range(1, n; length = min(n, 15))))
        s_hi = unique(round.(Int, range(n, 2 * n; length = min(n + 1, 15))))
        Float64.(sort!(unique(vcat(s_lo, s_hi))))
    else
        isempty(sizes) &&
            throw(CommunityDomainError(:sizes, sizes, "sizes must be non-empty"))
        mv = Float64[Float64(m) for m in sizes]
        all(m -> isfinite(m) && m >= 1.0, mv) ||
            throw(CommunityDomainError(:sizes, sizes, "all sizes must be finite and >= 1"))
        mv
    end
    nm = length(m_vec)
    nq = length(qvec)
    div_mat = Matrix{Float64}(undef, nm, nq)
    cov_vec = Vector{Float64}(undef, nm)
    methods_vec = Vector{Symbol}(undef, nm)
    for (i, m) in enumerate(m_vec)
        cov_vec[i] = _coverage_at_size(pos, n, m)
        methods_vec[i] = abs(m - n) < 1.0e-9 ? :observed :
            (m < n ? :rarefaction : :extrapolation)
        for (j, q) in enumerate(qvec)
            div_mat[i, j] = _diversity_at_size(pos, n, m, q)
        end
    end
    obs_cov = sample_coverage(pos)
    if nb == 0
        return RarefactionExtrapolationResult(
            m_vec, qvec, div_mat, nothing, nothing,
            nothing, cov_vec, methods_vec, n, length(pos),
            obs_cov, 0, cf, nothing
        )
    end
    rng = Xoshiro(Int(seed))
    p_boot = _bootstrap_assemblage_probs(pos, n)
    S_boot = length(p_boot)
    draws = Array{Float64, 3}(undef, nb, nm, nq)
    w_boot = Weights(p_boot)
    boot_counts = Vector{Int}(undef, S_boot)
    for b in 1:nb
        fill!(boot_counts, 0)
        # Multinomial(n, p_boot) via fast categorical draws from seeded Xoshiro
        for _ in 1:n
            idx = sample(rng, 1:S_boot, w_boot)
            boot_counts[idx] += 1
        end
        bpos = filter(>(0), boot_counts)
        for (i, m) in enumerate(m_vec), (j, q) in enumerate(qvec)
            draws[b, i, j] = _diversity_at_size(bpos, n, m, q)
        end
    end
    z = quantile(Normal(), 0.5 + 0.5 * cf)
    se_mat = Matrix{Float64}(undef, nm, nq)
    lo_mat = Matrix{Float64}(undef, nm, nq)
    hi_mat = Matrix{Float64}(undef, nm, nq)
    for j in 1:nq, i in 1:nm
        s_ij = nb > 1 ? std(view(draws, :, i, j); corrected = true) : 0.0
        se_mat[i, j] = s_ij
        lo_mat[i, j] = max(0.0, div_mat[i, j] - z * s_ij)
        hi_mat[i, j] = div_mat[i, j] + z * s_ij
    end
    return RarefactionExtrapolationResult(
        m_vec, qvec, div_mat, se_mat, lo_mat, hi_mat,
        cov_vec, methods_vec, n, length(pos), obs_cov, nb,
        cf, draws
    )
end

"""
    CoverageStandardizedResult

Immutable result of [`coverage_standardized_diversity`](@ref) at a target sample coverage.
"""
struct CoverageStandardizedResult
    target_coverage::Float64
    effective_size::Float64
    method::Symbol
    qs::Vector{Float64}
    diversity::Vector{Float64}
    observed_n::Int
    observed_coverage::Float64
end

"""
    coverage_standardized_diversity(counts::AbstractVector{<:Real},
                                    target_coverage::Real;
                                    qs=[0.0, 1.0, 2.0]) -> CoverageStandardizedResult

Compute coverage-based rarefaction or extrapolation (Chao & Jost 2012; Chao et al. 2014) at
a specified target sample coverage `target_coverage ∈ (0, 1)`. Finds the sample size
``m^*`` achieving ``\\hat{C}(m^*) = C^*`` and evaluates Hill numbers of orders `qs` at
``m^*``.
"""
function coverage_standardized_diversity(
        counts::AbstractVector{<:Real},
        target_coverage::Real;
        qs::AbstractVector{<:Real} = [0.0, 1.0, 2.0]
    )
    c = _check_integer_counts(counts, :counts)
    pos = filter(>(0), c)
    n = sum(pos)
    n >= 2 || throw(CommunityDomainError(:counts, n, "total count must be >= 2"))
    tc = Float64(target_coverage)
    (isfinite(tc) && 0.0 < tc < 1.0) ||
        throw(
        CommunityDomainError(
            :target_coverage, target_coverage,
            "target_coverage must lie strictly in (0, 1)"
        )
    )
    qvec = Float64[_check_order_q(q) for q in qs]
    c_obs = sample_coverage(pos)
    f1 = count(==(1), pos)
    f2 = count(==(2), pos)
    if abs(tc - c_obs) < 1.0e-12
        m_star = Float64(n)
        meth = :observed
    elseif tc < c_obs
        meth = :rarefaction
        c1 = _rarefy_coverage_int(pos, n, 1)
        if tc <= c1
            m_star = max(1.0, tc / max(c1, 1.0e-12))
        else
            # Discrete bracket [m_lo, m_hi] inside 1:n with linear interpolation
            lo = 1
            hi = n
            while hi - lo > 1
                mid = (lo + hi) >>> 1
                if _rarefy_coverage_int(pos, n, mid) < tc
                    lo = mid
                else
                    hi = mid
                end
            end
            c_lo = _rarefy_coverage_int(pos, n, lo)
            c_hi = _rarefy_coverage_int(pos, n, hi)
            frac = c_hi > c_lo ? (tc - c_lo) / (c_hi - c_lo) : 0.0
            m_star = lo + frac
        end
    else
        meth = :extrapolation
        if f1 == 0
            m_star = Float64(n)
        else
            denom = (n - 1.0) * f1 + 2.0 * f2
            ratio = ((n - 1.0) * f1) / denom
            if ratio <= 0.0 || ratio >= 1.0
                m_star = Float64(n)
            else
                # Solve 1 - (f1/n) * ratio^(m_star_extra + 1) = tc
                # => m_star_extra = log((1 - tc) * n / f1) / log(ratio) - 1
                m_extra = log((1.0 - tc) * n / f1) / log(ratio) - 1.0
                m_star = Float64(n) + max(0.0, m_extra)
            end
        end
    end
    divs = Float64[_diversity_at_size(pos, n, m_star, q) for q in qvec]
    return CoverageStandardizedResult(tc, m_star, meth, qvec, divs, n, c_obs)
end
