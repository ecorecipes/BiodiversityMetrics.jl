# EcologicalInterfaces adapters, weak-dependency extension stubs (zero method overwrites),
# Tables.jl row access, and plain-text Base.show formatting.

# ==============================================================================
# 1. EcologicalInterfaces: CommunityScenarioProblem & parameter_draws / draw_weights
# ==============================================================================

"""
    CommunityScenarioProblem(baseline_community, parameters;
                             action_effect=(comm, θ, action) -> comm,
                             tree=nothing, traits=nothing, noise_sd=0.0,
                             action=no_intervention)

Immutable community-management simulation problem implementing the `EcologicalInterfaces`
model-to-decision adapter verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`)
for seamless integration with `DecisionAnalysis.jl`.

- `baseline_community`: site × species abundance matrix (`Matrix{Float64}`).
- `parameters::NamedTuple`: uncertain ecological parameters updated by `with_parameters`.
- `action_effect(comm, θ, action)`: pure function returning the modified site × species
  community matrix under management `action` (for `no_intervention`, `action_effect` still
  receives `no_intervention` so baseline parameter uncertainty is propagated cleanly).
- `tree`: optional [`PhyloTree`](@ref); when provided, `outcome` also reports mean
  `:faith_pd`.
- `traits`: optional species trait matrix or [`DissimilarityMatrix`](@ref); when provided,
  `outcome` also reports mean `:fdis` and `:rao_q`.
- `noise_sd::Float64`: optional log-normal multiplicative observation/demographic noise SD
  drawn from `rng` inside `simulate`.
"""
struct CommunityScenarioProblem{P <: NamedTuple, F, A, T}
    baseline_community::Matrix{Float64}
    parameters::P
    action_effect::F
    tree::Union{Nothing, PhyloTree}
    traits::T
    noise_sd::Float64
    action::A
    function CommunityScenarioProblem(
            baseline_community::AbstractMatrix{<:Real},
            parameters::P;
            action_effect::F = (comm, _, _) -> comm,
            tree::Union{Nothing, PhyloTree} = nothing,
            traits::T = nothing, noise_sd::Real = 0.0,
            action::A = no_intervention
        ) where {P <: NamedTuple, F, A, T}
        M = _check_abundance_matrix(baseline_community, :baseline_community)
        ns = Float64(noise_sd)
        (isfinite(ns) && ns >= 0.0) ||
            throw(CommunityDomainError(:noise_sd, noise_sd, "noise_sd must be >= 0"))
        return new{P, F, A, T}(M, parameters, action_effect, tree, traits, ns, action)
    end
end

function EcologicalInterfaces.with_parameters(prob::CommunityScenarioProblem, θ::NamedTuple)
    merged = merge(prob.parameters, θ)
    return CommunityScenarioProblem(
        prob.baseline_community, merged;
        action_effect = prob.action_effect, tree = prob.tree,
        traits = prob.traits, noise_sd = prob.noise_sd,
        action = prob.action
    )
end

function EcologicalInterfaces.apply_action(prob::CommunityScenarioProblem, ::NoIntervention)
    return CommunityScenarioProblem(
        prob.baseline_community, prob.parameters;
        action_effect = prob.action_effect, tree = prob.tree,
        traits = prob.traits, noise_sd = prob.noise_sd,
        action = no_intervention
    )
end

function EcologicalInterfaces.apply_action(prob::CommunityScenarioProblem, action)
    return CommunityScenarioProblem(
        prob.baseline_community, prob.parameters;
        action_effect = prob.action_effect, tree = prob.tree,
        traits = prob.traits, noise_sd = prob.noise_sd, action
    )
end

function EcologicalInterfaces.simulate(
        prob::CommunityScenarioProblem;
        rng::AbstractRNG = Xoshiro(1)
    )
    M_raw = prob.action_effect(prob.baseline_community, prob.parameters, prob.action)
    M = _check_abundance_matrix(M_raw, :simulated_community)
    if prob.noise_sd > 0.0
        σ = prob.noise_sd
        M_noisy = similar(M)
        @inbounds for j in axes(M, 2), i in axes(M, 1)
            M_noisy[i, j] = M[i, j] > 0.0 ? M[i, j] * exp(σ * randn(rng) - 0.5 * σ * σ) :
                0.0
        end
        M = M_noisy
    end
    return (; community = M, action = prob.action)
end

function EcologicalInterfaces.outcome(prob::CommunityScenarioProblem, sol::NamedTuple)
    M = sol.community
    pooled = vec(sum(M; dims = 1))
    h0 = hill_number(pooled, 0.0)
    h1 = hill_number(pooled, 1.0)
    h2 = hill_number(pooled, 2.0)
    sh = shannon_entropy(pooled)
    tot_ab = sum(pooled)
    abg = if all(>(0.0), vec(sum(M; dims = 2)))
        alpha_beta_gamma(M, 1.0; weights = :equal)
    else
        nothing
    end
    a1 = abg === nothing ? h1 : abg.alpha
    b1 = abg === nothing ? 1.0 : abg.beta
    g1 = abg === nothing ? h1 : abg.gamma
    base = (;
        hill_q0 = h0, hill_q1 = h1, hill_q2 = h2, shannon = sh, total_abundance = tot_ab,
        alpha_q1 = a1, beta_q1 = b1, gamma_q1 = g1,
    )
    if prob.tree !== nothing && prob.traits !== nothing
        pd_val = faith_pd(pooled, prob.tree)
        fd_res = functional_diversity(reshape(pooled, 1, :), prob.traits; stand = false)
        return merge(
            base,
            (; faith_pd = pd_val, fdis = fd_res.fdis[1], rao_q = fd_res.rao_q[1])
        )
    elseif prob.tree !== nothing
        pd_val = faith_pd(pooled, prob.tree)
        return merge(base, (; faith_pd = pd_val))
    elseif prob.traits !== nothing
        fd_res = functional_diversity(reshape(pooled, 1, :), prob.traits; stand = false)
        return merge(base, (; fdis = fd_res.fdis[1], rao_q = fd_res.rao_q[1]))
    end
    return base
end

function EcologicalInterfaces.parameter_draws(
        res::RarefactionExtrapolationResult;
        size_index::Integer = length(res.sizes)
    )
    res.boot_draws === nothing &&
        throw(
        CommunityDomainError(
            :boot_draws, nothing,
            "re-run rarefaction_extrapolation with n_boot > 0 to obtain parameter_draws"
        )
    )
    si = Int(size_index)
    (1 <= si <= length(res.sizes)) ||
        throw(ArgumentError("size_index must lie in 1:$(length(res.sizes)), got $si"))
    names = Tuple(Symbol("hill_q", replace(string(q), "." => "_")) for q in res.qs)
    cols = Tuple(Vector{Float64}(res.boot_draws[:, si, j]) for j in eachindex(res.qs))
    return NamedTuple{names}(cols)
end

function EcologicalInterfaces.draw_weights(res::RarefactionExtrapolationResult)
    res.boot_draws === nothing &&
        throw(
        CommunityDomainError(
            :boot_draws, nothing,
            "re-run rarefaction_extrapolation with n_boot > 0 to obtain draw_weights"
        )
    )
    nb = res.n_boot
    return fill(1.0 / nb, nb)
end

function EcologicalInterfaces.parameter_draws(res::LivingPlanetIndexResult)
    res.boot_draws === nothing &&
        throw(
        CommunityDomainError(
            :boot_draws, nothing,
            "re-run living_planet_index with n_boot > 0 to obtain parameter_draws"
        )
    )
    final_lpi = Vector{Float64}(res.boot_draws[:, end])
    mean_lpi = vec(mean(res.boot_draws; dims = 2))
    decline_pct = 100.0 .* (1.0 .- final_lpi)
    return (; final_lpi, mean_lpi, decline_pct)
end

function EcologicalInterfaces.draw_weights(res::LivingPlanetIndexResult)
    res.boot_draws === nothing &&
        throw(
        CommunityDomainError(
            :boot_draws, nothing,
            "re-run living_planet_index with n_boot > 0 to obtain draw_weights"
        )
    )
    nb = res.n_boot
    return fill(1.0 / nb, nb)
end

# ==============================================================================
# 2. Extension stubs (Base.get_extension dispatch; zero precompilation overwrites)
# ==============================================================================

"""
    biodiversity_utility(metric::Symbol=:hill_q1; kwargs...)

Construct a `BiodiversityUtility <: EcologicalInterfaces.AbstractUtility` wrapping a
biodiversity objective (`:hill_q0`, `:hill_q1`, `:hill_q2`, `:faith_pd`, `:fdis`,
`:rao_q`, `:alpha_q1`, `:gamma_q1`, `:lpi`, `:bii`, or `:weighted` with `weights`) for
`DecisionAnalysis.jl`. Requires `using DecisionAnalysis` (extension
`BiodiversityMetricsDecisionAnalysisExt`).
"""
function biodiversity_utility(metric::Symbol = :hill_q1; kwargs...)
    ext = Base.get_extension(BiodiversityMetrics, :BiodiversityMetricsDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingBiodiversityExtensionError(:biodiversity_utility, :DecisionAnalysis))
    return ext._biodiversity_utility(metric; kwargs...)
end

"""
    biodiversity_decision_problem(prob::CommunityScenarioProblem, actions; kwargs...)

Build a `DecisionAnalysis.DecisionProblem` directly from a [`CommunityScenarioProblem`](@ref),
candidate management `actions`, a `SampleBelief` (or parameter draw table `draws`), and a
biodiversity utility (default `biodiversity_utility(:hill_q1)`). Requires
`using DecisionAnalysis` (extension `BiodiversityMetricsDecisionAnalysisExt`).
"""
function biodiversity_decision_problem(prob::CommunityScenarioProblem, actions; kwargs...)
    ext = Base.get_extension(BiodiversityMetrics, :BiodiversityMetricsDecisionAnalysisExt)
    ext === nothing &&
        throw(
        MissingBiodiversityExtensionError(
            :biodiversity_decision_problem,
            :DecisionAnalysis
        )
    )
    return ext._biodiversity_decision_problem(prob, actions; kwargs...)
end

"""
    community_diversity_map(preds; q=1.0, threshold=0.0, weights=:equal)

Compute a spatial alpha/beta/gamma Hill-number diversity surface (`SpatialDiversityMap`)
directly from a vector of `EcologicalDistributionModels.SpatialPrediction` species
surfaces sharing a common `EnvironmentalGrid`. Requires
`using EcologicalDistributionModels` (extension `BiodiversityMetricsEDMExt`).
"""
function community_diversity_map(preds; kwargs...)
    ext = Base.get_extension(BiodiversityMetrics, :BiodiversityMetricsEDMExt)
    ext === nothing &&
        throw(
        MissingBiodiversityExtensionError(
            :community_diversity_map,
            :EcologicalDistributionModels
        )
    )
    return ext._community_diversity_map(preds; kwargs...)
end

"""
    beta_diversity_from_sdm(preds; family=:sorensen, threshold=0.5,
                            sample_cells=nothing, seed=1)

Compute pairwise and multi-site Baselga beta-diversity decompositions directly from stacked
`EcologicalDistributionModels.SpatialPrediction` surfaces. Requires
`using EcologicalDistributionModels` (extension `BiodiversityMetricsEDMExt`).
"""
function beta_diversity_from_sdm(preds; kwargs...)
    ext = Base.get_extension(BiodiversityMetrics, :BiodiversityMetricsEDMExt)
    ext === nothing &&
        throw(
        MissingBiodiversityExtensionError(
            :beta_diversity_from_sdm,
            :EcologicalDistributionModels
        )
    )
    return ext._beta_diversity_from_sdm(preds; kwargs...)
end

# ==============================================================================
# 3. Tables.jl row access
# ==============================================================================

Tables.istable(::Type{DiversityProfile}) = true
Tables.rowaccess(::Type{DiversityProfile}) = true
function Tables.rows(p::DiversityProfile)
    return [(; q = p.qs[i], diversity = p.values[i]) for i in eachindex(p.qs)]
end

Tables.istable(::Type{RarefactionExtrapolationResult}) = true
Tables.rowaccess(::Type{RarefactionExtrapolationResult}) = true
function Tables.rows(r::RarefactionExtrapolationResult)
    rows = NamedTuple[]
    se = r.se
    lower = r.lower
    upper = r.upper
    for (j, q) in enumerate(r.qs), (i, m) in enumerate(r.sizes)
        if se === nothing || lower === nothing || upper === nothing
            push!(
                rows,
                (;
                    size = m, method = r.method[i], q, coverage = r.coverage[i],
                    diversity = r.diversity[i, j],
                )
            )
        else
            push!(
                rows,
                (;
                    size = m, method = r.method[i], q, coverage = r.coverage[i],
                    diversity = r.diversity[i, j], se = se[i, j], lower = lower[i, j],
                    upper = upper[i, j],
                )
            )
        end
    end
    return rows
end

Tables.istable(::Type{FunctionalDiversityResult}) = true
Tables.rowaccess(::Type{FunctionalDiversityResult}) = true
function Tables.rows(r::FunctionalDiversityResult)
    return [
        (;
            site = r.labels[i], richness = r.richness[i], fric = r.fric[i], feve = r.feve[i],
            fdiv = r.fdiv[i], fdis = r.fdis[i], rao_q = r.rao_q[i],
        ) for i in eachindex(r.labels)
    ]
end

Tables.istable(::Type{PhylogeneticSESResult}) = true
Tables.rowaccess(::Type{PhylogeneticSESResult}) = true
function Tables.rows(r::PhylogeneticSESResult)
    return [
        (;
            site = r.labels[i], richness = r.richness[i], observed = r.observed[i],
            null_mean = r.null_mean[i], null_sd = r.null_sd[i], z_score = r.z_score[i],
            index = r.index_values[i], p_value = r.p_value[i],
        ) for i in eachindex(r.labels)
    ]
end

Tables.istable(::Type{LivingPlanetIndexResult}) = true
Tables.rowaccess(::Type{LivingPlanetIndexResult}) = true
function Tables.rows(r::LivingPlanetIndexResult)
    lower = r.lower
    upper = r.upper
    if lower === nothing || upper === nothing
        return [
            (;
                year = r.years[i], index = r.index[i],
                mean_log10_change = r.mean_log10_change[i],
                n_populations = r.n_populations[i],
            ) for i in eachindex(r.years)
        ]
    end
    return [
        (;
            year = r.years[i], index = r.index[i], lower = lower[i], upper = upper[i],
            mean_log10_change = r.mean_log10_change[i], n_populations = r.n_populations[i],
        )
            for i in eachindex(r.years)
    ]
end

Tables.istable(::Type{PermanovaResult}) = true
Tables.rowaccess(::Type{PermanovaResult}) = true
function Tables.rows(r::PermanovaResult)
    return [
        (;
            source = :Model, df = r.df_model, ss = r.ss_model, r_squared = r.r_squared,
            pseudo_f = r.pseudo_f, p_value = r.p_value,
        ),
        (;
            source = :Residual, df = r.df_residual, ss = r.ss_residual,
            r_squared = 1.0 - r.r_squared, pseudo_f = NaN, p_value = NaN,
        ),
        (;
            source = :Total, df = r.df_total, ss = r.ss_total, r_squared = 1.0, pseudo_f = NaN,
            p_value = NaN,
        ),
    ]
end

Tables.istable(::Type{LoreauHectorResult}) = true
Tables.rowaccess(::Type{LoreauHectorResult}) = true
function Tables.rows(r::LoreauHectorResult)
    return [
        (;
            species = i, monoculture = r.monoculture_yields[i], mixture = r.mixture_yields[i],
            ry_expected = r.ry_expected[i], ry_observed = r.ry_observed[i],
            delta_ry = r.delta_ry[i],
        ) for i in 1:(r.n_species)
    ]
end

# ==============================================================================
# 4. Plain-text Base.show formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function _print_aligned_table(
        io::IO, headers::Vector{String},
        rows::Vector{Vector{String}}
    )
    ncol = length(headers)
    widths = [length(h) for h in headers]
    for r in rows, j in 1:ncol
        widths[j] = max(widths[j], length(r[j]))
    end
    print(io, "  ", rpad(headers[1], widths[1]))
    for j in 2:ncol
        print(io, "  ", lpad(headers[j], widths[j]))
    end
    println(io)
    print(io, "  ", repeat("-", widths[1]))
    for j in 2:ncol
        print(io, "  ", repeat("-", widths[j]))
    end
    for r in rows
        println(io)
        print(io, "  ", rpad(r[1], widths[1]))
        for j in 2:ncol
            print(io, "  ", lpad(r[j], widths[j]))
        end
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::AlphaBetaGammaResult)
    println(
        io, "AlphaBetaGammaResult (q = ", _fmt_num(r.q; digits = 3), ", ", r.n_sites,
        " sites):"
    )
    println(
        io, "  alpha = ", _fmt_num(r.alpha), ", beta = ", _fmt_num(r.beta),
        " (max ", _fmt_num(r.effective_n_sites), "), gamma = ", _fmt_num(r.gamma)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::ChaoEstimatorResult)
    println(
        io, "ChaoEstimatorResult (:", r.estimator, ", n = ", r.sample_size, ", f1 = ",
        r.f1, ", f2 = ", r.f2, "):"
    )
    println(
        io, "  observed = ", r.observed, ", estimate = ",
        _fmt_num(r.estimate; digits = 2),
        " (SE ", _fmt_num(r.se; digits = 2), ", ", round(Int, 100 * r.conf), "% CI [",
        _fmt_num(r.lower; digits = 2), ", ", _fmt_num(r.upper; digits = 2), "])"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::RarefactionExtrapolationResult)
    println(
        io, "RarefactionExtrapolationResult (n = ", r.observed_n, ", S_obs = ",
        r.observed_richness, ", coverage = ", _fmt_num(r.observed_coverage),
        ", n_boot = ", r.n_boot, ")"
    )
    show_n = min(length(r.sizes), 8)
    headers = vcat(["m", "method", "SC"], ["q=" * _fmt_num(q; digits = 2) for q in r.qs])
    rows = Vector{Vector{String}}()
    for i in 1:show_n
        row = String[
            _fmt_num(r.sizes[i]; digits = 1), String(r.method[i]),
            _fmt_num(r.coverage[i]; digits = 4),
        ]
        for j in eachindex(r.qs)
            push!(row, _fmt_num(r.diversity[i, j]; digits = 3))
        end
        push!(rows, row)
    end
    _print_aligned_table(io, headers, rows)
    length(r.sizes) > show_n &&
        println(io, "\n  ... (", length(r.sizes) - show_n, " more sizes)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", d::DissimilarityMatrix)
    n = size(d.values, 1)
    println(io, "DissimilarityMatrix (:", d.metric, ", ", n, " x ", n, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::BaselgaMultisiteResult)
    println(
        io, "BaselgaMultisiteResult (:", r.family, ", ", r.n_sites, " sites, ",
        r.n_species, " species):"
    )
    println(
        io, "  total = ", _fmt_num(r.total), " = turnover ", _fmt_num(r.turnover),
        " + nestedness ", _fmt_num(r.nestedness)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::FunctionalDiversityResult)
    println(
        io, "FunctionalDiversityResult (", length(r.labels), " sites, ", r.n_axes,
        " axes, rao=:", r.rao_convention, ")"
    )
    show_n = min(length(r.labels), 8)
    headers = ["site", "S", "FRic", "FEve", "FDiv", "FDis", "RaoQ"]
    rows = [
        String[
            String(r.labels[i]), string(r.richness[i]),
            _fmt_num(r.fric[i]; digits = 3),
            _fmt_num(r.feve[i]; digits = 3), _fmt_num(r.fdiv[i]; digits = 3),
            _fmt_num(r.fdis[i]; digits = 3), _fmt_num(r.rao_q[i]; digits = 3),
        ]
            for i in 1:show_n
    ]
    _print_aligned_table(io, headers, rows)
    length(r.labels) > show_n &&
        println(io, "\n  ... (", length(r.labels) - show_n, " more sites)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", t::PhyloTree)
    println(
        io, "PhyloTree (", length(t.tips), " tips, ", length(t.parent),
        " nodes, total branch length = ", _fmt_num(total_branch_length(t)), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::PermanovaResult)
    println(io, "PermanovaResult (n = ", r.n_obs, ", permutations = ", r.n_perm, "):")
    rows = [
        [
            "Model", string(r.df_model), _fmt_num(r.ss_model), _fmt_num(r.r_squared),
            _fmt_num(r.pseudo_f), _fmt_num(r.p_value),
        ],
        [
            "Residual", string(r.df_residual), _fmt_num(r.ss_residual),
            _fmt_num(1.0 - r.r_squared), "-", "-",
        ],
        ["Total", string(r.df_total), _fmt_num(r.ss_total), "1.0", "-", "-"],
    ]
    _print_aligned_table(io, ["source", "df", "SS", "R2", "F", "p"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::LoreauHectorResult)
    println(io, "LoreauHectorResult (N = ", r.n_species, " species):")
    println(
        io, "  Delta Y = ", _fmt_num(r.net_effect), " = Complementarity ",
        _fmt_num(r.complementarity), " + Selection ", _fmt_num(r.selection)
    )
    println(
        io, "  Y_O = ", _fmt_num(r.observed_yield), ", Y_E = ",
        _fmt_num(r.expected_yield), ", RYT = ", _fmt_num(r.relative_yield_total),
        ", D_max = ", _fmt_num(r.transgressive_overyielding)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::ChessonCoexistenceResult)
    println(io, "ChessonCoexistenceResult (:", r.model, ", outcome = :", r.outcome, "):")
    println(
        io, "  niche overlap rho = ", _fmt_num(r.niche_overlap),
        ", niche diff (1 - rho) = ", _fmt_num(r.niche_difference),
        ", fitness ratio k2/k1 = ", _fmt_num(r.fitness_ratio)
    )
    println(
        io, "  invasion rates: r_{1->2} = ", _fmt_num(r.invasion_rate_1),
        ", r_{2->1} = ", _fmt_num(r.invasion_rate_2)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::LivingPlanetIndexResult)
    println(
        io, "LivingPlanetIndexResult (", length(r.years), " years, weighted=",
        r.weighted, ", n_boot=", r.n_boot, "):"
    )
    println(
        io, "  ", r.years[1], " -> ", r.years[end], ": index = ",
        _fmt_num(r.index[1]), " -> ", _fmt_num(r.index[end])
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::IUCNAssessment)
    print(io, "IUCNAssessment(:", r.category, ", criterion=:", r.criterion)
    isempty(r.criteria_string) || print(io, ", criteria=", repr(r.criteria_string))
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::BIIResult)
    println(
        io, "BIIResult (BII = ", _fmt_num(r.bii), ", ", length(r.group_labels),
        " groups x ", length(r.landuse_labels), " land uses, capped=", r.capped, ")"
    )
    return nothing
end
