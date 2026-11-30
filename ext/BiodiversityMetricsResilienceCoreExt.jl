"""
    BiodiversityMetricsResilienceCoreExt

Compositional provenance (`derivation_events`, `derivation_ledger`) and sample-coverage /
rarefaction fidelity certificates (`coarsening_bound` returning `CoarseningBound`)
bridging `BiodiversityMetrics.jl` to `ResilienceCore.jl`.
"""
module BiodiversityMetricsResilienceCoreExt

using BiodiversityMetrics: AlphaBetaGammaResult, BaselgaMultisiteResult,
                           CoverageStandardizedResult, FunctionalDiversityResult,
                           LivingPlanetIndexResult, LoreauHectorResult, PermanovaResult,
                           RarefactionExtrapolationResult
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger,
                      coarsening_bound, derivation_events, derivation_ledger

function ResilienceCore.coarsening_bound(res::RarefactionExtrapolationResult;
                                         fine_model::Symbol=:true_assemblage,
                                         coarse_model::Symbol=:observed_sample,
                                         note::AbstractString="")
    deficit = clamp(1.0 - res.observed_coverage, 0.0, 1.0)
    msg = isempty(note) ?
          "Good-Turing / Chao-Jost sample coverage deficit 1 - C(n=$(res.observed_n)) = " *
          "$(round(deficit; digits=6)) (S_obs=$(res.observed_richness))" :
          String(note)
    witness = Dict{Symbol,Any}(:observed_n => res.observed_n,
                               :observed_richness => res.observed_richness,
                               :observed_coverage => res.observed_coverage,
                               :coverage_deficit => deficit)
    return coarsening_bound(fine_model, coarse_model, deficit; metric=:tv,
                            method=:truncation, witness, note=msg)
end

function ResilienceCore.coarsening_bound(res::CoverageStandardizedResult;
                                         fine_model::Symbol=:true_assemblage,
                                         coarse_model::Symbol=:coverage_standardized_sample,
                                         note::AbstractString="")
    deficit = clamp(1.0 - res.target_coverage, 0.0, 1.0)
    msg = isempty(note) ?
          "Coverage-standardised assemblage at C*=$(res.target_coverage) " *
          "(effective size m*=$(round(res.effective_size; digits=2)), method=:$(res.method))" :
          String(note)
    witness = Dict{Symbol,Any}(:target_coverage => res.target_coverage,
                               :effective_size => res.effective_size,
                               :method => res.method,
                               :observed_coverage => res.observed_coverage)
    return coarsening_bound(fine_model, coarse_model, deficit; metric=:tv,
                            method=:truncation, witness, note=msg)
end

function ResilienceCore.derivation_events(res::RarefactionExtrapolationResult;
                                          model_name::Symbol=:rarefaction_extrapolation)
    deficit = clamp(1.0 - res.observed_coverage, 0.0, 1.0)
    return DerivationEvent[DerivationEvent(:approximate, :sample_coverage_truncation;
                                           inputs=Symbol[:true_assemblage],
                                           witness=Dict{Symbol,Any}(:observed_n =>
                                                                        res.observed_n,
                                                                    :observed_richness =>
                                                                        res.observed_richness,
                                                                    :observed_coverage =>
                                                                        res.observed_coverage),
                                           verification=:checked_runtime,
                                           error_bound=deficit,
                                           note="Observed sample coverage C(n=$(res.observed_n)) = $(round(res.observed_coverage; digits=4))"),
                           DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:sample_coverage_truncation],
                                           witness=Dict{Symbol,Any}(:qs => res.qs,
                                                                    :n_sizes =>
                                                                        length(res.sizes),
                                                                    :n_boot => res.n_boot),
                                           verification=:checked_runtime,
                                           note="Chao et al. (2014) analytical rarefaction/extrapolation across $(length(res.sizes)) sample sizes")]
end

function ResilienceCore.derivation_events(res::AlphaBetaGammaResult;
                                          model_name::Symbol=:alpha_beta_gamma)
    residual = abs(res.alpha * res.beta - res.gamma)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:community_matrix],
                                           witness=Dict{Symbol,Any}(:q => res.q,
                                                                    :alpha => res.alpha,
                                                                    :beta => res.beta,
                                                                    :gamma => res.gamma,
                                                                    :n_sites => res.n_sites,
                                                                    :identity_residual =>
                                                                        residual),
                                           verification=:checked_runtime,
                                           error_bound=residual,
                                           note="Jost (2007) multiplicative partition gamma = alpha * beta at q=$(res.q)")]
end

function ResilienceCore.derivation_events(res::BaselgaMultisiteResult;
                                          model_name::Symbol=:baselga_multisite)
    residual = abs((res.turnover + res.nestedness) - res.total)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:community_matrix],
                                           witness=Dict{Symbol,Any}(:family => res.family,
                                                                    :total => res.total,
                                                                    :turnover =>
                                                                        res.turnover,
                                                                    :nestedness =>
                                                                        res.nestedness,
                                                                    :n_sites => res.n_sites,
                                                                    :n_species =>
                                                                        res.n_species),
                                           verification=:checked_runtime,
                                           error_bound=residual,
                                           note="Baselga multi-site beta partition (family=:$(res.family))")]
end

function ResilienceCore.derivation_events(res::FunctionalDiversityResult;
                                          model_name::Symbol=:functional_diversity)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:community_matrix, :trait_space],
                                           witness=Dict{Symbol,Any}(:n_sites =>
                                                                        length(res.labels),
                                                                    :n_axes => res.n_axes,
                                                                    :rao_convention =>
                                                                        res.rao_convention),
                                           verification=:checked_runtime,
                                           note="Villéger (2008) / Laliberté-Legendre (2010) functional diversity in $(res.n_axes)D trait space")]
end

function ResilienceCore.derivation_events(res::PermanovaResult;
                                          model_name::Symbol=:permanova)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:dissimilarity_matrix,
                                                         :predictors],
                                           witness=Dict{Symbol,Any}(:df_model =>
                                                                        res.df_model,
                                                                    :df_residual =>
                                                                        res.df_residual,
                                                                    :r_squared =>
                                                                        res.r_squared,
                                                                    :pseudo_f =>
                                                                        res.pseudo_f,
                                                                    :p_value => res.p_value,
                                                                    :n_perm => res.n_perm),
                                           verification=:checked_runtime,
                                           note="Anderson (2001) PERMANOVA (R2=$(round(res.r_squared; digits=4)), F=$(round(res.pseudo_f; digits=3)))")]
end

function ResilienceCore.derivation_events(res::LoreauHectorResult;
                                          model_name::Symbol=:loreau_hector)
    residual = abs((res.complementarity + res.selection) - res.net_effect)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:monoculture_yields,
                                                         :mixture_yields],
                                           witness=Dict{Symbol,Any}(:net_effect =>
                                                                        res.net_effect,
                                                                    :complementarity =>
                                                                        res.complementarity,
                                                                    :selection =>
                                                                        res.selection,
                                                                    :ryt =>
                                                                        res.relative_yield_total,
                                                                    :n_species =>
                                                                        res.n_species),
                                           verification=:checked_runtime,
                                           error_bound=residual,
                                           note="Loreau & Hector (2001) additive BEF partitioning (N=$(res.n_species))")]
end

function ResilienceCore.derivation_events(res::LivingPlanetIndexResult;
                                          model_name::Symbol=:living_planet_index)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:population_time_series],
                                           witness=Dict{Symbol,Any}(:n_years =>
                                                                        length(res.years),
                                                                    :final_index =>
                                                                        res.index[end],
                                                                    :weighted =>
                                                                        res.weighted,
                                                                    :n_boot => res.n_boot),
                                           verification=:checked_runtime,
                                           note="Living Planet Index ($(res.years[1])-$(res.years[end]), final=$(round(res.index[end]; digits=4)))")]
end

const _LEDGER_TYPES = Union{AlphaBetaGammaResult,BaselgaMultisiteResult,
                            FunctionalDiversityResult,LivingPlanetIndexResult,
                            LoreauHectorResult,PermanovaResult,
                            RarefactionExtrapolationResult}

function ResilienceCore.derivation_ledger(res::_LEDGER_TYPES;
                                          model_name::Symbol=nameof(typeof(res)))
    evs = derivation_events(res; model_name)
    meta = Dict{Symbol,Any}(:result_type => nameof(typeof(res)),
                            :package => :BiodiversityMetrics)
    return ModelLedger(model_name, evs, meta)
end

end # module BiodiversityMetricsResilienceCoreExt
