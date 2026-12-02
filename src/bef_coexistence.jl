# Biodiversity-Ecosystem Functioning (Loreau & Hector 2001) additive partitioning and
# Modern Coexistence Theory (Chesson 2000; Godoy & Levine 2014).

# ==============================================================================
# 1. Loreau & Hector (2001, Nature 412:72-76) BEF Partitioning
# ==============================================================================

"""
    LoreauHectorResult

Immutable result of the Loreau & Hector (2001, *Nature* 412:72–76) additive partitioning
of biodiversity effects on ecosystem functioning, satisfying the exact identity:

```math
\\Delta Y = \\text{complementarity} + \\text{selection}.
```

Fields:
- `net_effect::Float64`: net biodiversity effect ``\\Delta Y = Y_O - Y_E``.
- `complementarity::Float64`: complementarity effect ``N \\overline{\\Delta RY} \\bar{M}``.
- `selection::Float64`: selection effect ``N \\operatorname{cov}_N(\\Delta RY, M)``.
- `observed_yield::Float64`: total observed mixture yield ``Y_O = \\sum_i Y_{Oi}``.
- `expected_yield::Float64`: total expected mixture yield ``Y_E = \\sum_i RY_{Ei} M_i``.
- `relative_yield_total::Float64`: ``RYT = \\sum_i Y_{Oi} / M_i``.
- `transgressive_overyielding::Float64`: ``D_{\\max} = (Y_O - \\max_i M_i) / \\max_i M_i``.
- `delta_ry::Vector{Float64}`: per-species relative yield deviations ``\\Delta RY_i``.
- `ry_observed::Vector{Float64}`: per-species observed relative yields ``RY_{Oi}``.
- `ry_expected::Vector{Float64}`: per-species planted proportions ``RY_{Ei}``.
- `monoculture_yields::Vector{Float64}`: species monoculture yields ``M_i``.
- `mixture_yields::Vector{Float64}`: species yields in mixture ``Y_{Oi}``.
- `n_species::Int`: species richness ``N`` in mixture.
"""
struct LoreauHectorResult
    net_effect::Float64
    complementarity::Float64
    selection::Float64
    observed_yield::Float64
    expected_yield::Float64
    relative_yield_total::Float64
    transgressive_overyielding::Float64
    delta_ry::Vector{Float64}
    ry_observed::Vector{Float64}
    ry_expected::Vector{Float64}
    monoculture_yields::Vector{Float64}
    mixture_yields::Vector{Float64}
    n_species::Int
end

"""
    loreau_hector_partition(monoculture_yields::AbstractVector{<:Real},
                            mixture_yields::AbstractVector{<:Real};
                            planted_proportions=nothing) -> LoreauHectorResult

Decompose the net biodiversity effect ``\\Delta Y = Y_O - Y_E`` into the additive
**complementarity effect** and **selection effect** (Loreau & Hector 2001, *Nature*
412:72–76):

```math
\\Delta Y = N \\overline{\\Delta RY} \\bar{M} + N \\operatorname{cov}_N(\\Delta RY, M),
```

where ``M_i > 0`` are monoculture yields, ``Y_{Oi} \\ge 0`` are observed species yields in
mixture, ``RY_{Ei}`` are initial planted proportions (default uniform ``1 / N``), and
``\\Delta RY_i = Y_{Oi} / M_i - RY_{Ei}``.
"""
function loreau_hector_partition(
        monoculture_yields::AbstractVector{<:Real},
        mixture_yields::AbstractVector{<:Real};
        planted_proportions::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    M = _check_nonneg_vector(monoculture_yields, :monoculture_yields)
    Y = _check_nonneg_vector(mixture_yields, :mixture_yields)
    N = length(M)
    length(Y) == N ||
        throw(
        CommunityDomainError(
            :mixture_yields, length(Y),
            "mixture_yields length must equal monoculture_yields length ($N)"
        )
    )
    N >= 2 ||
        throw(
        CommunityDomainError(
            :monoculture_yields, N,
            "Loreau-Hector partitioning requires at least 2 species"
        )
    )
    all(>(0.0), M) ||
        throw(
        CommunityDomainError(
            :monoculture_yields, minimum(M),
            "all monoculture yields must be strictly positive"
        )
    )
    ry_e = if planted_proportions === nothing
        fill(1.0 / N, N)
    else
        length(planted_proportions) == N ||
            throw(
            CommunityDomainError(
                :planted_proportions, length(planted_proportions),
                "planted_proportions length must equal $N"
            )
        )
        pv = _check_nonneg_vector(planted_proportions, :planted_proportions)
        s = sum(pv)
        s > 0.0 ||
            throw(
            CommunityDomainError(
                :planted_proportions, s,
                "planted_proportions must have positive sum"
            )
        )
        pv ./ s
    end
    ry_o = Y ./ M
    delta_ry = ry_o .- ry_e
    y_o = sum(Y)
    y_e = dot(ry_e, M)
    net = y_o - y_e
    m_bar = mean(M)
    dry_bar = mean(delta_ry)
    ce = N * dry_bar * m_bar
    # Population covariance (denominator N) so N * cov_N = sum((dRY - mean)(M - mean))
    se = 0.0
    @inbounds for i in 1:N
        se += (delta_ry[i] - dry_bar) * (M[i] - m_bar)
    end
    ryt = sum(ry_o)
    m_max = maximum(M)
    d_max = (y_o - m_max) / m_max
    return LoreauHectorResult(
        net, ce, se, y_o, y_e, ryt, d_max, delta_ry, ry_o, ry_e, M,
        Y, N
    )
end

# ==============================================================================
# 2. Chesson (2000) & Godoy & Levine (2014) Modern Coexistence Theory (MCT)
# ==============================================================================

"""
    ChessonCoexistenceResult

Immutable result of two-species Modern Coexistence Theory analysis
([`chesson_coexistence`](@ref); Chesson 2000, *Annual Review of Ecology and Systematics*
31:343–366; Godoy & Levine 2014, *Ecology* 95:726–736).

Fields:
- `model::Symbol`: `:beverton_holt` or `:lotka_volterra`.
- `niche_overlap::Float64`: ``\\rho = \\sqrt{(\\alpha_{12} \\alpha_{21}) / (\\alpha_{11} \\alpha_{22})}``.
- `niche_difference::Float64`: stabilising niche difference ``1 - \\rho``.
- `fitness_ratio::Float64`: average fitness ratio ``\\kappa_2 / \\kappa_1``.
- `invasion_rate_1::Float64`: low-density invasion growth rate of species 1 against
  resident species 2.
- `invasion_rate_2::Float64`: low-density invasion growth rate of species 2 against
  resident species 1.
- `resident_equilibria::Tuple{Float64,Float64}`: monoculture equilibrium abundances
  ``(N_1^*, N_2^*)``.
- `outcome::Symbol`: `:coexistence`, `:priority_effect`, `:species1_wins`,
  `:species2_wins`, or `:neutral`.
"""
struct ChessonCoexistenceResult
    model::Symbol
    niche_overlap::Float64
    niche_difference::Float64
    fitness_ratio::Float64
    invasion_rate_1::Float64
    invasion_rate_2::Float64
    resident_equilibria::Tuple{Float64, Float64}
    outcome::Symbol
end

function _validate_mct_alpha(alpha::AbstractMatrix{<:Real})
    size(alpha) == (2, 2) ||
        throw(
        CommunityDomainError(
            :alpha, size(alpha),
            "competition matrix alpha must be 2 x 2"
        )
    )
    A = _check_finite_matrix(alpha, :alpha)
    (A[1, 1] > 0.0 && A[2, 2] > 0.0) ||
        throw(
        CommunityDomainError(
            :alpha, (A[1, 1], A[2, 2]),
            "intraspecific competition coefficients alpha[1,1], alpha[2,2] must be > 0"
        )
    )
    (A[1, 2] >= 0.0 && A[2, 1] >= 0.0) ||
        throw(
        CommunityDomainError(
            :alpha, (A[1, 2], A[2, 1]),
            "interspecific competition coefficients alpha[1,2], alpha[2,1] must be >= 0"
        )
    )
    return A
end

"""
    invasion_growth_rate_mct(growth_rates, alpha; model=:beverton_holt,
                             germination=(1.0, 1.0),
                             seed_survival=(0.0, 0.0)) -> NamedTuple

Compute exact low-density mutual invasion growth rates `(; r_1_invades_2, r_2_invades_1)`
for a two-species competitive system under either:

- `model = :beverton_holt` (Godoy & Levine 2014 annual-plant model): `growth_rates` holds
  per-germinant seed production ``(\\lambda_1, \\lambda_2)`` with germination fractions
  `germination = (g_1, g_2)` and seed-bank survival `seed_survival = (s_1, s_2)`, giving
  demographic ratios ``\\eta_i = \\lambda_i g_i / (1 - (1 - g_i) s_i) > 1``.
- `model = :lotka_volterra` (continuous Lotka–Volterra
  ``\\dot{N}_i / N_i = r_i - \\alpha_{ii} N_i - \\alpha_{ij} N_j``): `growth_rates` holds
  intrinsic growth rates ``(r_1, r_2) > 0``.
"""
function invasion_growth_rate_mct(
        growth_rates, alpha::AbstractMatrix{<:Real};
        model::Symbol = :beverton_holt,
        germination = (1.0, 1.0), seed_survival = (0.0, 0.0)
    )
    model in (:beverton_holt, :lotka_volterra) ||
        throw(ArgumentError("model must be :beverton_holt or :lotka_volterra; got :$model"))
    length(growth_rates) == 2 ||
        throw(
        CommunityDomainError(
            :growth_rates, growth_rates,
            "growth_rates must have length 2"
        )
    )
    A = _validate_mct_alpha(alpha)
    g1, g2 = Float64(growth_rates[1]), Float64(growth_rates[2])
    (isfinite(g1) && isfinite(g2)) ||
        throw(
        CommunityDomainError(
            :growth_rates, growth_rates,
            "growth_rates must be finite"
        )
    )
    if model === :beverton_holt
        germ1, germ2 = Float64(germination[1]), Float64(germination[2])
        s1, s2 = Float64(seed_survival[1]), Float64(seed_survival[2])
        (0.0 < germ1 <= 1.0 && 0.0 < germ2 <= 1.0) ||
            throw(
            CommunityDomainError(
                :germination, germination,
                "germination fractions must lie in (0, 1]"
            )
        )
        (0.0 <= s1 < 1.0 && 0.0 <= s2 < 1.0) ||
            throw(
            CommunityDomainError(
                :seed_survival, seed_survival,
                "seed_survival probabilities must lie in [0, 1)"
            )
        )
        eta1 = (g1 * germ1) / (1.0 - (1.0 - germ1) * s1)
        eta2 = (g2 * germ2) / (1.0 - (1.0 - germ2) * s2)
        (eta1 > 1.0 && eta2 > 1.0) ||
            throw(
            CommunityDomainError(
                :growth_rates, (eta1, eta2),
                "both species must have finite monoculture equilibrium (eta_i > 1)"
            )
        )
        r12 = log(
            (1.0 - germ1) * s1 +
                (germ1 * g1) / (1.0 + (A[1, 2] / A[2, 2]) * (eta2 - 1.0))
        )
        r21 = log(
            (1.0 - germ2) * s2 +
                (germ2 * g2) / (1.0 + (A[2, 1] / A[1, 1]) * (eta1 - 1.0))
        )
        return (; r_1_invades_2 = r12, r_2_invades_1 = r21)
    else
        (g1 > 0.0 && g2 > 0.0) ||
            throw(
            CommunityDomainError(
                :growth_rates, (g1, g2),
                "Lotka-Volterra intrinsic growth rates must be > 0"
            )
        )
        r12 = g1 - A[1, 2] * (g2 / A[2, 2])
        r21 = g2 - A[2, 1] * (g1 / A[1, 1])
        return (; r_1_invades_2 = r12, r_2_invades_1 = r21)
    end
end

"""
    chesson_coexistence(growth_rates, alpha; model=:beverton_holt,
                        germination=(1.0, 1.0),
                        seed_survival=(0.0, 0.0)) -> ChessonCoexistenceResult

Compute Chesson (2000) / Godoy & Levine (2014) niche overlap ``\\rho``, stabilising niche
difference ``1 - \\rho``, fitness ratio ``\\kappa_2 / \\kappa_1``, exact mutual invasion
growth rates, resident equilibria, and dynamical outcome classification:

- `:coexistence`: ``r_{1 \\to 2} > 0`` and ``r_{2 \\to 1} > 0`` (equivalently
  ``\\rho < \\kappa_2 / \\kappa_1 < 1 / \\rho`` with ``\\rho < 1``).
- `:priority_effect`: ``r_{1 \\to 2} < 0`` and ``r_{2 \\to 1} < 0`` (equivalently
  ``1 / \\rho < \\kappa_2 / \\kappa_1 < \\rho`` with ``\\rho > 1``).
- `:species1_wins`: species 1 invades and excludes species 2.
- `:species2_wins`: species 2 invades and excludes species 1.
- `:neutral`: both invasion growth rates vanish.
"""
function chesson_coexistence(
        growth_rates, alpha::AbstractMatrix{<:Real};
        model::Symbol = :beverton_holt,
        germination = (1.0, 1.0), seed_survival = (0.0, 0.0)
    )
    inv_rates = invasion_growth_rate_mct(
        growth_rates, alpha; model, germination,
        seed_survival
    )
    A = _validate_mct_alpha(alpha)
    rho = sqrt((A[1, 2] * A[2, 1]) / (A[1, 1] * A[2, 2]))
    niche_diff = 1.0 - rho
    comp_factor = (A[1, 2] > 0.0 && A[2, 1] > 0.0) ?
        sqrt((A[1, 1] * A[1, 2]) / (A[2, 2] * A[2, 1])) :
        (
            A[1, 2] == 0.0 && A[2, 1] == 0.0 ? 1.0 :
            (A[1, 2] == 0.0 ? 0.0 : Inf)
        )
    g1, g2 = Float64(growth_rates[1]), Float64(growth_rates[2])
    if model === :beverton_holt
        germ1, germ2 = Float64(germination[1]), Float64(germination[2])
        s1, s2 = Float64(seed_survival[1]), Float64(seed_survival[2])
        eta1 = (g1 * germ1) / (1.0 - (1.0 - germ1) * s1)
        eta2 = (g2 * germ2) / (1.0 - (1.0 - germ2) * s2)
        fit_ratio = ((eta2 - 1.0) / (eta1 - 1.0)) * comp_factor
        eq1 = (eta1 - 1.0) / (A[1, 1] * germ1)
        eq2 = (eta2 - 1.0) / (A[2, 2] * germ2)
    else
        fit_ratio = (g2 / g1) * comp_factor
        eq1 = g1 / A[1, 1]
        eq2 = g2 / A[2, 2]
    end
    r12 = inv_rates.r_1_invades_2
    r21 = inv_rates.r_2_invades_1
    tol = 1.0e-12
    outcome = if r12 > tol && r21 > tol
        :coexistence
    elseif r12 < -tol && r21 < -tol
        :priority_effect
    elseif r12 > tol && r21 <= tol
        :species1_wins
    elseif r21 > tol && r12 <= tol
        :species2_wins
    else
        :neutral
    end
    return ChessonCoexistenceResult(
        model, rho, niche_diff, fit_ratio, r12, r21,
        (eq1, eq2), outcome
    )
end
