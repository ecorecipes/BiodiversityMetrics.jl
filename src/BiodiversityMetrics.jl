"""
    BiodiversityMetrics

Taxonomic, functional, and phylogenetic biodiversity metrics, beta-diversity partitioning,
rarefaction and sample-coverage standardisation, multivariate ordination, BEF/coexistence
analysis, and conservation status indicators for the `ecorecipes` Julia ecosystem.

Provides:
- **Hill numbers & coverage-based inference**: [`hill_number`](@ref),
  [`diversity_profile`](@ref), [`leinster_cobbold_diversity`](@ref) (Leinster & Cobbold
  2012), [`alpha_beta_gamma`](@ref) (Jost 2007), [`chao1`](@ref), [`chao2`](@ref),
  [`sample_coverage`](@ref), [`rarefaction_extrapolation`](@ref), and
  [`coverage_standardized_diversity`](@ref) (Chao et al. 2014).
- **Beta-diversity partitioning**: [`dissimilarity_matrix`](@ref) (`:jaccard`, `:sorensen`,
  `:bray_curtis`, `:horn`, `:morisita`, `:hellinger`, `:chord`, `:euclidean`),
  [`baselga_beta`](@ref), and [`baselga_multisite`](@ref) (Baselga 2010, 2012, 2013, 2017).
- **Functional diversity**: [`gower_distance`](@ref) (mixed traits + missing values),
  exact pure-Julia ``d``-dimensional [`convex_hull_volume`](@ref),
  [`functional_diversity`](@ref) (`FRic`, `FEve`, `FDiv`, `FDis`, `rao_q`, CWM; Villéger
  et al. 2008; Laliberté & Legendre 2010), [`rao_q`](@ref), and
  [`functional_hill_number`](@ref) (Chao et al. 2019).
- **Phylogenetic diversity**: lightweight [`PhyloTree`](@ref) and [`parse_newick`](@ref),
  [`cophenetic_matrix`](@ref), [`faith_pd`](@ref), [`mean_pairwise_distance`](@ref),
  [`mean_nearest_taxon_distance`](@ref), null-model [`ses_mpd`](@ref) / [`ses_mntd`](@ref),
  and [`phylogenetic_hill_number`](@ref) (Chao et al. 2010).
- **Ordination & multivariate inference**: [`fit_pca`](@ref), [`fit_pcoa`](@ref) (with
  `:lingoes` and `:cailliez` corrections), [`fit_nmds`](@ref), [`fit_rda`](@ref),
  [`fit_cca`](@ref), and [`permanova`](@ref) (Anderson 2001).
- **BEF & Modern Coexistence Theory**: [`loreau_hector_partition`](@ref) (Loreau & Hector
  2001), [`chesson_coexistence`](@ref), and [`invasion_growth_rate_mct`](@ref) (Chesson
  2000; Godoy & Levine 2014).
- **Conservation indicators**: [`living_planet_index`](@ref) (Collen et al. 2009; McRae
  et al. 2017), [`iucn_criterion_a`](@ref), [`iucn_criterion_b`](@ref),
  [`extent_of_occurrence`](@ref), [`area_of_occupancy`](@ref), and
  [`biodiversity_intactness_index`](@ref) (Scholes & Biggs 2005).
- **Contested-concept diagnostics & dark diversity** (Newman & Peres-Neto 2026):
  [`species_contributions`](@ref), [`profile_crossings`](@ref), [`lorenz_dominates`](@ref),
  [`profile_dominates`](@ref), [`additive_alpha_beta_gamma`](@ref),
  [`compare_partitioning`](@ref), [`dark_diversity`](@ref) (`:beals`, `:hypergeometric`),
  [`community_completeness`](@ref), [`shortfall_vs_dark_diversity`](@ref), and
  [`biodiversity_dashboard`](@ref).
- **Ecosystem bridges**: `EcologicalInterfaces` verbs, `Tables.jl` row access, and optional
  weak-dependency extensions for `ResilienceCore.jl`, `DecisionAnalysis.jl`
  ([`biodiversity_decision_problem`](@ref), [`biodiversity_conception_suite`](@ref)),
  `EcologicalDistributionModels.jl` ([`community_diversity_map`](@ref),
  [`beta_diversity_from_sdm`](@ref), [`dark_diversity_from_sdm`](@ref)), and
  `ModelProvenance.jl` ([`biodiversity_commitment_ledger`](@ref)).
"""
module BiodiversityMetrics

using Distributions: Normal, cdf, quantile
using EcologicalInterfaces: EcologicalInterfaces, NoIntervention, apply_action,
    draw_weights, no_intervention, outcome, parameter_draws,
    simulate, with_parameters
using LinearAlgebra: Diagonal, Symmetric, det, dot, eigen, eigvals, mul!, norm, svd, tr
using Logging: @warn
using Random: AbstractRNG, Xoshiro, shuffle!
using SpecialFunctions: loggamma
using Statistics: mean, std
using StatsAPI: StatsAPI
using StatsBase: Weights, sample, tiedrank
using Tables: Tables

# Errors
export BiodiversityError, CommunityDomainError, PhylogenyError, OrdinationError,
    MissingBiodiversityExtensionError

# Hill numbers, Leinster-Cobbold, Jost alpha-beta-gamma, Chao & rarefaction/extrapolation
export hill_number, shannon_entropy, simpson_index, pielou_evenness,
    similarity_from_distance, leinster_cobbold_diversity, DiversityProfile,
    diversity_profile, AlphaBetaGammaResult, alpha_beta_gamma, ChaoEstimatorResult,
    chao1, chao2, sample_coverage, RarefactionExtrapolationResult,
    rarefaction_extrapolation, CoverageStandardizedResult,
    coverage_standardized_diversity

# Pairwise dissimilarities & Baselga beta-diversity partitioning
export DissimilarityMatrix, dissimilarity_matrix, BaselgaBetaResult, baselga_beta,
    BaselgaMultisiteResult, baselga_multisite

# Ordination & PERMANOVA
export PCAResult, fit_pca, PCoAResult, fit_pcoa, NMDSResult, fit_nmds, RDAResult, fit_rda,
    CCAResult, fit_cca, PermanovaResult, permanova

# Functional diversity
export gower_distance, convex_hull_volume, rao_q, functional_hill_number,
    FunctionalDiversityResult, functional_diversity

# Phylogenetic diversity
export PhyloTree, parse_newick, tip_names, total_branch_length, cophenetic_matrix,
    faith_pd, mean_pairwise_distance, mean_nearest_taxon_distance,
    PhylogeneticSESResult, ses_mpd, ses_mntd, phylogenetic_hill_number

# BEF & Modern Coexistence Theory
export LoreauHectorResult, loreau_hector_partition, ChessonCoexistenceResult,
    invasion_growth_rate_mct, chesson_coexistence

# Conservation indicators
export LivingPlanetIndexResult, living_planet_index, IUCNAssessment, iucn_criterion_a,
    iucn_criterion_b, extent_of_occurrence, area_of_occupancy, BIIResult,
    biodiversity_intactness_index

# Dark diversity & sampling shortfall separation
export DarkDiversityResult, dark_diversity, community_completeness,
    ShortfallVsDarkResult, shortfall_vs_dark_diversity

# Contested-concept diagnostics, partitioning comparison, and pluralistic dashboard
export SpeciesContributionProfile, species_contributions, ProfileCrossingResult,
    profile_crossings, lorenz_dominates, profile_dominates, AdditivePartitionResult,
    additive_alpha_beta_gamma, PartitionComparison, compare_partitioning,
    BiodiversityDashboard, biodiversity_dashboard

# Ecosystem interfaces & weak-dependency extension hooks
export CommunityScenarioProblem, biodiversity_utility, biodiversity_decision_problem,
    biodiversity_conception_suite, community_diversity_map, beta_diversity_from_sdm,
    dark_diversity_from_sdm, biodiversity_commitment_ledger

include("errors.jl")
include("utils.jl")
include("hill.jl")
include("beta.jl")
include("ordination.jl")
include("functional.jl")
include("phylogenetic.jl")
include("bef_coexistence.jl")
include("indicators.jl")
include("dark_diversity.jl")
include("contested.jl")
include("interfaces.jl")

end # module BiodiversityMetrics
