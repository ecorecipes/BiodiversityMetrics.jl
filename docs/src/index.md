# BiodiversityMetrics.jl

`BiodiversityMetrics.jl` provides exact, immutable, cross-language-validated biodiversity
quantification for the `ecorecipes` Julia ecosystem (Julia 1.13+):

- **Taxonomic diversity & coverage-based standardisation**: Hill numbers, Leinster–Cobbold
  similarity-sensitive diversity, Jost (2007) multiplicative ``\alpha``–``\beta``–``\gamma``
  partitioning, Chao1/Chao2 richness estimators, sample coverage, and Chao et al. (2014)
  analytical rarefaction and extrapolation.
- **Beta-diversity partitioning**: eight pairwise dissimilarity metrics plus Baselga
  (2010, 2012, 2013, 2017) turnover vs. nestedness and abundance-gradient decompositions.
- **Functional diversity**: mixed-trait Gower dissimilarity (including Podani ordinal
  traits and missing values), exact pure-Julia 1D/2D/3D/4D+ convex hulls (`FRic`), Prim
  MST functional evenness (`FEve`), `FDiv`, `FDis`, CWM, Rao's quadratic entropy, and Chao
  et al. (2019) functional Hill numbers.
- **Phylogenetic diversity**: zero-dependency [`PhyloTree`](@ref) and Newick parser,
  cophenetic distances, Faith's PD, MPD, MNTD, null-model standardised effect sizes
  (NRI / NTI), and Chao et al. (2010) phylogenetic Hill numbers.
- **Multivariate ordination & hypothesis testing**: PCA, PCoA (`:none`, `:lingoes`,
  `:cailliez`), multi-start NMDS (Kruskal stress-1 + PAV + SMACOF), RDA, CCA, and
  PERMANOVA.
- **BEF & Modern Coexistence Theory**: Loreau & Hector (2001) additive complementarity vs.
  selection partitioning and Chesson (2000) / Godoy & Levine (2014) niche-vs.-fitness
  coexistence analysis.
- **Conservation indicators**: Living Planet Index (Collen et al. 2009; McRae et al. 2017),
  IUCN Red List v3.1 quantitative Criteria A & B with EOO/AOO calculators, and Scholes &
  Biggs (2005) Biodiversity Intactness Index.
- **Contested-concept diagnostics & dark diversity** (Newman & Peres-Neto 2026):
  species-weighting contribution curves ([`species_contributions`](@ref)), Hill-profile
  crossings and Hardy–Littlewood–Pólya majorisation ([`profile_crossings`](@ref),
  [`lorenz_dominates`](@ref), [`profile_dominates`](@ref)), Lande (1996) additive versus
  Jost (2007) multiplicative and Baselga beta partitioning
  ([`additive_alpha_beta_gamma`](@ref), [`compare_partitioning`](@ref)), Beals and
  Carmona–Pärtel (2021) hypergeometric dark diversity ([`dark_diversity`](@ref),
  [`community_completeness`](@ref), [`shortfall_vs_dark_diversity`](@ref)), and pluralistic
  multi-facet dashboards ([`biodiversity_dashboard`](@ref)).
- **Ecosystem integration**: implements `EcologicalInterfaces`, `StatsAPI`, and `Tables.jl`,
  with optional weak-dependency extensions for `ResilienceCore.jl`, `DecisionAnalysis.jl`
  ([`biodiversity_decision_problem`](@ref), [`biodiversity_conception_suite`](@ref)),
  `EcologicalDistributionModels.jl` ([`community_diversity_map`](@ref),
  [`beta_diversity_from_sdm`](@ref), [`dark_diversity_from_sdm`](@ref)), and
  `ModelProvenance.jl` ([`biodiversity_commitment_ledger`](@ref)).

## Quick start

```julia
using BiodiversityMetrics

# Hill numbers and Chao et al. (2014) rarefaction / extrapolation
counts = [48, 31, 19, 14, 11, 8, 6, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1]
re = rarefaction_extrapolation(counts; sizes=[25, 50, 100, 160, 250], qs=[0.0, 1.0, 2.0])
cs = coverage_standardized_diversity(counts, 0.95; qs=[0.0, 1.0, 2.0])

# Loreau & Hector (2001) BEF partitioning
lh = loreau_hector_partition([220.0, 480.0, 150.0, 360.0], [75.0, 145.0, 62.0, 115.0])
```

## Cross-language verification

Every numerical routine is validated against R (`vegan`, `FD`, `hillR`, `iNEXT`, `ape`,
`picante`, `betapart`) and Python (`numpy`, `scipy`) in `validation/README.md` and
enforced on every test run via `test/test_validation.jl`.
