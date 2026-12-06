# BiodiversityMetrics.jl

Taxonomic, functional, and phylogenetic biodiversity metrics, beta-diversity partitioning,
rarefaction and sample-coverage standardisation, multivariate ordination, BEF/coexistence
analysis, and conservation status indicators for the `ecorecipes` Julia ecosystem
(Julia 1.13+).

## Features

- **Hill numbers & coverage-based inference**: Hill numbers ``{}^q D`` (`q ≥ 0, Inf`),
  Leinster–Cobbold (2012) similarity-sensitive diversity ``{}^q D^Z``, Jost (2007) exact
  multiplicative ``\alpha``–``\beta``–``\gamma`` partitioning for arbitrary site weights,
  Chao1/Chao2 richness estimators, Good–Turing / Chao–Jost sample coverage, and Chao et al.
  (2014) analytical rarefaction, extrapolation, and coverage standardisation.
- **Beta-diversity partitioning**: eight standard ecological dissimilarities (`:jaccard`,
  `:sorensen`, `:bray_curtis`, `:horn`, `:morisita`, `:hellinger`, `:chord`, `:euclidean`)
  and Baselga (2010, 2012, 2013, 2017) pairwise and multi-site turnover vs. nestedness /
  abundance-gradient decompositions.
- **Functional diversity**: Gower dissimilarity supporting continuous, binary, asymmetric
  binary, categorical, and Podani ordinal traits with missing values; exact pure-Julia
  1D/2D/3D/4D+ convex-hull hypervolume (`FRic`), Prim MST functional evenness (`FEve`),
  functional divergence (`FDiv`), functional dispersion (`FDis`), Community-Weighted Means,
  Rao's quadratic entropy (both linear and half-squared conventions), and Chao et al.
  (2019) functional Hill numbers.
- **Phylogenetic diversity**: zero-dependency `PhyloTree` + Newick parser, exact
  cophenetic distances, Faith's PD (`include_root = true/false`), weighted/unweighted MPD
  and MNTD, null-model `ses_mpd` / `ses_mntd` (NRI / NTI), and Chao et al. (2010)
  phylogenetic Hill numbers ``{}^q \mathrm{PD}``.
- **Ordination & multivariate testing**: PCA, PCoA with Lingoes and Cailliez negative-
  eigenvalue corrections, multi-start NMDS (Kruskal stress-1 + PAV + SMACOF), RDA with
  Ezekiel adjusted ``R^2``, CCA, and Anderson (2001) PERMANOVA.
- **BEF & Modern Coexistence Theory**: Loreau & Hector (2001) complementarity vs.
  selection partitioning and Chesson (2000) / Godoy & Levine (2014) niche-overlap,
  fitness-ratio, invasion-growth-rate, and coexistence-regime analysis.
- **Conservation indicators**: Living Planet Index (unweighted & diversity-weighted with
  stratified bootstrap CIs), IUCN Red List v3.1 quantitative Criteria A & B with EOO/AOO
  calculators, and Scholes & Biggs (2005) Biodiversity Intactness Index.
- **Contested-concept diagnostics & dark diversity** (Newman & Peres-Neto 2026):
  `species_contributions` rarity-weighting curves, `profile_crossings` / `lorenz_dominates`
  / `profile_dominates` Hill-profile crossing and majorisation tests, Lande (1996)
  `additive_alpha_beta_gamma` and `compare_partitioning`, Beals & Carmona–Pärtel (2021)
  hypergeometric `dark_diversity`, `community_completeness`, `shortfall_vs_dark_diversity`,
  and pluralistic `biodiversity_dashboard`.
- **Ecosystem integration**: implements `EcologicalInterfaces`, `StatsAPI`, and `Tables.jl`,
  with optional weak-dependency extensions for `ResilienceCore.jl`, `DecisionAnalysis.jl`
  (`biodiversity_decision_problem`, `biodiversity_conception_suite`),
  `EcologicalDistributionModels.jl` (`community_diversity_map`, `beta_diversity_from_sdm`,
  `dark_diversity_from_sdm`), and `ModelProvenance.jl` (`biodiversity_commitment_ledger`).

## Quick example

```julia
using BiodiversityMetrics

counts = [48, 31, 19, 14, 11, 8, 6, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1]
re = rarefaction_extrapolation(counts; sizes=[25, 50, 100, 160, 250], qs=[0.0, 1.0, 2.0])
cs = coverage_standardized_diversity(counts, 0.95; qs=[0.0, 1.0, 2.0])
```

## Documentation, validation, and vignettes

- Published-study replication vignettes live under `vignettes/` (rendered once to `.md`,
  `.html`, and `.pdf`) and are synced to `docs/src/tutorials/`.
- Cross-language numerical validation against R (`vegan`, `FD`, `hillR`, `iNEXT`, `ape`,
  `picante`, `betapart`) and Python (`numpy`, `scipy`) is documented in `validation/README.md`.
