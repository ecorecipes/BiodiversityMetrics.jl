# BiodiversityMetrics.jl

Taxonomic, functional, and phylogenetic biodiversity metrics, beta-diversity partitioning,
rarefaction and coverage-based standardisation, multivariate ordination, BEF/coexistence
analysis, and conservation status indicators for the `ecorecipes` Julia 1.13 ecosystem.

## Place in the ecosystem

`BiodiversityMetrics.jl` sits in the strictly Catlab-free numerical core of `ecorecipes`
(ADR 0009). Its hard dependencies are standard registered Julia statistical packages
(`Distributions`, `SpecialFunctions`, `StatsAPI`, `StatsBase`, `Tables`), standard
libraries (`LinearAlgebra`, `Logging`, `Random`, `Statistics`), and the zero-dependency
`EcologicalInterfaces.jl`.

Four optional weak-dependency extensions bridge into sibling `ecorecipes` packages
without adding hard dependencies or precompilation method overwrites:

- `ext/BiodiversityMetricsResilienceCoreExt.jl` (`ResilienceCore`): `derivation_events` /
  `derivation_ledger` across biodiversity results plus `coarsening_bound` emitting
  `CoarseningBound` TV fidelity certificates from sample-coverage deficits ``1 - \hat{C}(n)``.
- `ext/BiodiversityMetricsDecisionAnalysisExt.jl` (`DecisionAnalysis`): `BiodiversityUtility
  <: EcologicalInterfaces.AbstractUtility` (`biodiversity_utility`),
  `biodiversity_decision_problem`, and `biodiversity_conception_suite` (`ConceptionSet`)
  connecting `CommunityScenarioProblem` into `DecisionAnalysis.jl`.
- `ext/BiodiversityMetricsEDMExt.jl` (`EcologicalDistributionModels`):
  `community_diversity_map` (`SpatialDiversityMap`), `beta_diversity_from_sdm`, and
  `dark_diversity_from_sdm` computing spatial diversity and dark-diversity surfaces directly
  from stacked `SpatialPrediction` rasters or suitability matrices.
- `ext/BiodiversityMetricsModelProvenanceExt.jl` (`ModelProvenance`):
  `biodiversity_commitment_ledger` constructing verified `CommitmentLedger` Box 4
  normative/conceptual disclosures across Newman & Peres-Neto (2026) Table 4 dimensions.

A companion `CategoricalBiodiversityMetrics.jl` can lift Leinster (2021) magnitude of
enriched categories, Jost's chain rule, and phylogenetic subtree inclusions functorially
without modifying this core (see `docs/src/categorical.md`).

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: ZERO `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`.
- **Reserved ecosystem names**: NEVER define, import, or export `:compose`, `:otimes`,
  `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, or `:regrets`.
  Enforced by `test/test_docstrings.jl`.
- **Zero `Core.Box` closures**: Every method owned by `BiodiversityMetrics` must be free of
  boxed variables. Enforced by `test/test_docstrings.jl`.
- **Zero precompilation method overwrites**: All public extension hooks dispatch through
  `Base.get_extension(BiodiversityMetrics, ...)` and throw
  `MissingBiodiversityExtensionError` before the weak dependency is loaded.
- **Exact mathematics & seeded `Xoshiro`**: All public structs are immutable and copy their
  input arrays; every random routine (bootstrap, permutation tests, NMDS multi-starts, null
  models) uses a seeded `Random.Xoshiro`.
- **Every owned exported symbol has a docstring** (`test/test_docstrings.jl`) and appears
  in the strict Documenter manual (`docs/make.jl`, no `warnonly`).

## Layout

- `src/errors.jl`: `BiodiversityError` and subclasses (`CommunityDomainError`,
  `PhylogenyError`, `OrdinationError`, `MissingBiodiversityExtensionError`).
- `src/utils.jl`: shared validation, label, and log-binomial helpers.
- `src/hill.jl`: Hill numbers, Leinster–Cobbold similarity-sensitive diversity, Jost
  (2007) multiplicative ``\alpha``–``\beta``–``\gamma`` partitioning, Chao1/Chao2, sample
  coverage, and Chao et al. (2014) analytical rarefaction/extrapolation.
- `src/beta.jl`: `DissimilarityMatrix` (8 metrics) and Baselga (2010, 2012, 2013, 2017)
  pairwise and multi-site beta partitioning.
- `src/ordination.jl`: PCA, PCoA (`:none`/`:lingoes`/`:cailliez`), NMDS (Kruskal stress-1
  + PAV + SMACOF), RDA, CCA, and PERMANOVA.
- `src/functional.jl`: Gower dissimilarity, exact pure-Julia 1D/2D/3D/4D+ convex hull,
  Prim MST, Villéger (2008) & Laliberté–Legendre (2010) `FRic`/`FEve`/`FDiv`/`FDis`/CWM,
  Rao's ``Q``, and Chao et al. (2019) functional Hill numbers.
- `src/phylogenetic.jl`: lightweight `PhyloTree`, Newick parser, `cophenetic_matrix`,
  Faith's PD, MPD, MNTD, null-model `ses_mpd`/`ses_mntd`, and Chao et al. (2010)
  phylogenetic Hill numbers.
- `src/bef_coexistence.jl`: Loreau & Hector (2001) BEF partitioning and Chesson (2000) /
  Godoy & Levine (2014) Modern Coexistence Theory.
- `src/indicators.jl`: Living Planet Index, IUCN Red List Criteria A & B (v3.1), EOO/AOO,
  and Scholes & Biggs (2005) Biodiversity Intactness Index.
- `src/dark_diversity.jl`: Beals (1984) and Carmona & Pärtel (2021) hypergeometric dark
  diversity, Pärtel et al. (2013) community completeness, and epistemic shortfall vs.
  normative dark diversity separation.
- `src/contested.jl`: species-weighting contribution curves, Hill-profile crossings and
  Hardy–Littlewood–Pólya majorisation dominance, Lande (1996) additive vs. Jost (2007)
  multiplicative partitioning comparison, and pluralistic `BiodiversityDashboard`.
- `src/interfaces.jl`: `CommunityScenarioProblem`, `EcologicalInterfaces` verbs,
  extension stubs, `Tables.jl` row access, and plain-text `Base.show`.
- `ext/`: weak-dependency extensions for `ResilienceCore`, `DecisionAnalysis`,
  `EcologicalDistributionModels`, and `ModelProvenance`.
- `vignettes/`: four executed Quarto vignettes rendered once to `.md`, `.html`, and `.pdf`
  and synced to `docs/src/tutorials/`.
- `validation/` & `test/fixtures/validation/`: cross-language R/Python validation scripts
  and provenance-stamped JSON fixtures read by pure-Julia `test/test_validation.jl`.

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl --check
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`Runic.jl` (run `julia +1.13 --project=@runic -m Runic --inplace .`); `snake_case` functions,
`CamelCase` types, leading underscore for internals; British spelling in prose and American
in identifiers; no emojis.
