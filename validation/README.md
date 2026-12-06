# Validation against other software

Comparisons of `BiodiversityMetrics.jl` with established R ecology packages (`vegan`,
`FD`, `hillR`, `iNEXT`, `ape`, `picante`, `betapart`) and with independent Python
implementations (`numpy`, `scipy`). The scripts here write provenance-stamped JSON
fixture files under `test/fixtures/validation/`; the Julia test suite
(`test/test_validation.jl`) only reads those fixtures, so `Pkg.test()` remains 100% pure
Julia with neither R nor Python required.

## Licence & GPL boundary

The R reference packages (`vegan`, `FD`, `hillR`, `iNEXT`, `ape`, `picante`, `betapart`)
are licensed under the GPL. No R source code and no GPL-licensed datasets shipped inside R
packages are copied into this repository. All shared validation inputs in
`test/fixtures/validation/shared_inputs.json` are generated deterministically by
`validation/make_inputs.jl` from seeded synthetic draws (`Random.Xoshiro(20261101..20261102)`)
together with the classic published 1975 Dutch hunting spider community table:

- **van der Aart & Smeenk-Enserink (1975, *Netherlands Journal of Zoology* 25:1–45,
  Tables 1–2)**: 28 pitfall-trap sites × 12 wolf/hunting spider species and 6
  ``\log(x+1)``-transformed dune habitat covariates (also analysed in ter Braak 1986).

## What is compared

| Metric / Method | Reference | Script | Fixture |
|:--|:--|:--|:--|
| Hill numbers (`hill_number`, ``q \in \{0, 0.5, 1, 1.5, 2, 3\}``) | R `hillR::hill_taxa` 0.7.0 | `biodiversity_reference.R` | `test/fixtures/validation/r_biodiversity_reference.json` |
| Chao1 richness, sample coverage, Chao et al. (2014) size- & coverage-based R/E | R `iNEXT` 3.0.2 (`DataInfo`, `ChaoRichness`, `estimateD`) & `vegan::rarefy` 2.7.8 | `biodiversity_reference.R` | `r_biodiversity_reference.json` |
| Classical diversity (`shannon_entropy`, `simpson_index`) & 9 pairwise dissimilarities (`dissimilarity_matrix`) | R `vegan` 2.7.8 (`diversity`, `vegdist`) | `biodiversity_reference.R` | `r_biodiversity_reference.json` |
| Baselga pairwise & multi-site beta partitioning (`:sorensen`, `:jaccard`, `:bray_curtis`) | R `betapart` 1.6.1 (`beta.pair`, `beta.multi`, `beta.pair.abund`, `beta.multi.abund`) | `biodiversity_reference.R` | `r_biodiversity_reference.json` |
| Multidimensional functional diversity (3D raw/std & 4D convex-hull `FRic`, `FEve`, `FDiv`, `FDis`, `RaoQ`) & mixed-trait Gower distance | R `FD` 1.0.12.6 (`dbFD`, `gowdis`) | `biodiversity_reference.R` | `r_biodiversity_reference.json` |
| Cophenetic matrix, Faith's PD (root/no-root), MPD & MNTD (weighted/unweighted), phylogenetic Hill numbers (10-tip ultrametric & 6-tip non-ultrametric) | R `ape` 5.8.1, `picante` 1.8.4, `hillR` 0.7.0 | `biodiversity_reference.R` | `r_biodiversity_reference.json` |
| RDA, Ezekiel adjusted ``R^2``, CCA, PERMANOVA (`adonis2`), and PCoA (`:lingoes`, `:cailliez`) | R `vegan` 2.7.8 & `ape` 5.8.1 | `biodiversity_reference.R` | `r_biodiversity_reference.json` |
| Dark diversity (`:beals` & `:hypergeometric`, `:probabilistic`/`:mean`/`:quantile`), Lande additive partitioning (`additive_alpha_beta_gamma`), `species_contributions`, and `profile_crossings` ``q^*`` | R `vegan` 2.7.8 (`beals`, `adipart`), `hillR` 0.7.0 (`hill_taxa` + `uniroot`), and exact R Carmona–Pärtel (2021) hypergeometric | `parity_contested.R` | `test/fixtures/validation/r_contested_reference.json` |
| Leinster–Cobbold ``{}^q D^Z``, Chao (2019) functional Hill, Jost ``\gamma = \alpha \times \beta`` (equal, abundance, custom weights), 3D/4D `ConvexHull`, Loreau–Hector BEF, Chesson MCT (Beverton–Holt & Lotka–Volterra), Living Planet Index, EOO/AOO, Scholes–Biggs BII | Independent Python `numpy` 2.0.2 / `scipy` 1.13.1 | `scipy_biodiversity_reference.py` | `test/fixtures/validation/py_biodiversity_reference.json` |

## Versions used

- **Julia**: 1.13.4 (`BiodiversityMetrics.jl` 0.1.0, `JSON` 1.13.4).
- **R**: 4.6.0 (2026-04-24), `vegan` 2.7.8, `FD` 1.0.12.6, `hillR` 0.7.0, `iNEXT` 3.0.2, `ape` 5.8.1, `picante` 1.8.4, `betapart` 1.6.1, `jsonlite` 2.0.0.
- **Python**: 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1 (`requirements.txt`).

## How to run

From the package root:

```sh
# 1. Regenerate deterministic shared inputs
julia +1.13 -e 'using Pkg; Pkg.activate(; temp=true); Pkg.add("JSON"); include("validation/make_inputs.jl")'

# 2. Regenerate R reference fixture
Rscript validation/biodiversity_reference.R

# 3. Regenerate Python reference fixture
python3 -m venv validation/.venv
validation/.venv/bin/pip install -r validation/requirements.txt
validation/.venv/bin/python validation/scipy_biodiversity_reference.py

# 4. Run the pure-Julia test suite (reads fixtures only; needs neither R nor Python)
julia +1.13 --project -e 'using Pkg; Pkg.test()'

# 5. Print side-by-side numerical comparison table
julia +1.13 -e 'using Pkg; Pkg.activate(; temp=true); Pkg.develop(path="."); Pkg.add("JSON"); include("validation/compare_all.jl")'
```

## Results

### R reference packages (`vegan`, `FD`, `hillR`, `iNEXT`, `ape`, `picante`, `betapart`)

| Estimator / Metric | Reference package | Max `\|Diff\|` | Notes |
|:--|:--|--:|:--|
| `hill_number` (``q = 0, 0.5, 1, 1.5, 2, 3``) | `hillR::hill_taxa` | `2.87e-13` | 12-digit JSON precision |
| `sample_coverage` | `iNEXT::DataInfo` | `1.59e-05` | `DataInfo` rounds `SC` to 4 d.p. (Finding 1) |
| `chao1` (`estimate`, `se`, `lower`, `upper`) | `iNEXT::ChaoRichness` | `3.75e-04` | `ChaoRichness` rounds to 3 d.p. (Finding 1) |
| `rarefaction_extrapolation` (`m <= n`, ``q = 0``) | `vegan::rarefy` | `7.06e-13` | |
| `rarefaction_extrapolation` (size-based ``q = 0, 1, 2`` & `SC`) | `iNEXT::estimateD` | `1.19e-12` | Rarefaction, observed, and extrapolation |
| `coverage_standardized_diversity` (``q = 0, 1, 2`` & ``m^*``) | `iNEXT::estimateD` | `2.23e-04` | `uniroot` tol & continuous ``q=2`` (Finding 2) |
| `shannon_entropy`, `simpson_index` (`:gini_simpson`, `:inverse`) | `vegan::diversity` | `4.70e-13` | |
| `dissimilarity_matrix` (all 9 metrics / binary modes) | `vegan::vegdist` | `4.82e-13` | |
| `baselga_beta` & `baselga_multisite` (`:sorensen`, `:jaccard`, `:bray_curtis`) | `betapart` | `4.90e-14` | Pairwise & multi-site |
| `functional_diversity` 3D raw (`FRic`, `FEve`, `FDiv`, `FDis`, `RaoQ`) | `FD::dbFD` | `5.42e-13` | `rao_convention = :half_squared` (Finding 3) |
| `functional_diversity` 3D standardised (`stand = true`) | `FD::dbFD` | `3.63e-13` | |
| `functional_diversity` 4D raw (`FRic`, `FEve`, `FDiv`, `FDis`, `RaoQ`) | `FD::dbFD` | `6.55e-13` | Pure-Julia 4D Quickhull |
| `gower_distance` (continuous + binary + categorical + Podani ordinal + missing) | `FD::gowdis` | `4.91e-14` | |
| `cophenetic_matrix` (10-tip tree) | `ape::cophenetic` | `0.00e+00` | Exact |
| `faith_pd` (`include_root = true` and `false`) | `picante::pd` | `0.00e+00` | Exact |
| `mean_pairwise_distance` & `mean_nearest_taxon_distance` (unweighted & weighted) | `picante::mpd`, `mntd` | `4.48e-13` | |
| `phylogenetic_hill_number` (``q = 0, 1, 2``; 10-tip ultrametric & 6-tip non-ultrametric) | `hillR::hill_phylo` | `4.94e-13` | |
| `fit_rda` on 1975 Dutch spiders (`total = 4553.028`, `con = 3095.280`, `adj R2 = 0.58835`) | `vegan::rda` + `RsquareAdj` | `3.64e-12` | |
| `fit_cca` on 1975 Dutch spiders (`total = 1.92296`, `con = 1.23605`, all 6 eigenvalues) | `vegan::cca` | `1.83e-13` | |
| `permanova` on 1975 Dutch spiders (``F = 25.88203``, ``R^2 = 0.76389``) | `vegan::adonis2` | `1.53e-13` | |
| `fit_pcoa` on spider Bray–Curtis (`:lingoes` & `:cailliez` top-5 eigenvalues) | `ape::pcoa` | `2.57e-13` | |
| `dark_diversity` (`:beals`, `include_self = false/true`, `:mean`/`:quantile`) | `vegan::beals` | `5.00e-14` | `comm8`, `sparse`, and 1975 spiders |
| `dark_diversity` (`:hypergeometric`, Carmona & Pärtel 2021) | Exact R hypergeometric (`pnorm`) | `4.97e-14` | `comm8`, `sparse`, and 1975 spiders |
| `additive_alpha_beta_gamma` (`:richness`, `:shannon`, `:gini_simpson`) | `vegan::adipart` & Lande R | `4.44e-13` | `unif` and `prop` weights |
| `species_contributions` & `profile_crossings` root ``q^*`` | `hillR::hill_taxa` + `uniroot` | `4.45e-14` | ``q^*`` matches to `1.95e-14` |

### Independent Python (`numpy` / `scipy`) reference suite

| Estimator / Metric | Python reference | Max `\|Diff\|` |
|:--|:--|--:|
| `leinster_cobbold_diversity` (``q = 0, 0.5, 1, 1.5, 2, 3, \infty``; 3 scales) | `numpy` | `1.78e-15` |
| `functional_hill_number` (Chao et al. 2019, ``q = 0, 1, 2``) | `numpy` | `1.78e-15` |
| `alpha_beta_gamma` (Jost 2007; equal, abundance & custom weights; ``q = 0..3``) | `numpy` | `5.33e-15` |
| `convex_hull_volume` (3D & 4D trait hulls) | `scipy.spatial.ConvexHull` | `1.78e-15` |
| `loreau_hector_partition` (equal & unequal planted proportions) | `numpy` | `0.00e+00` |
| `chesson_coexistence` (5 regimes across Beverton–Holt & Lotka–Volterra) | `numpy` | `0.00e+00` |
| `living_planet_index` (unweighted & diversity-weighted with gaps & zeros) | `numpy` | `1.11e-16` |
| `extent_of_occurrence`, `area_of_occupancy`, `biodiversity_intactness_index` | `scipy.spatial.ConvexHull` / `numpy` | `0.00e+00` |

## Findings & Conventions

1. **`iNEXT::DataInfo` and `iNEXT::ChaoRichness` round printed columns internally.**
   `DataInfo(x)$SC` is rounded to 4 decimal places (`0.9690` vs exact `0.968984`), and
   `ChaoRichness(x)` rounds `Estimator`, `Est_s.e.`, `95% Lower`, and `95% Upper` to 3
   decimal places (`22.141`, `4.855`, `18.669`, `43.627` vs our full-precision `22.140625`,
   `4.855036`, `18.669012`, `43.626992`). Every rounded digit matches identically.

2. **`iNEXT::estimateD(base = "coverage")` root tolerance and non-integer `q = 2` interpolation.**
   `iNEXT::estimateD` inverts ``\hat{C}(m) = C^*`` via `uniroot` (returning `SC = 0.8499999`
   for `target = 0.85`, shifting ``m^*`` by ``2.4 \times 10^{-5}``) and linearly interpolates
   ``{}^2 \hat{D}(m)`` between ``\lfloor m^* \rfloor`` and ``\lceil m^* \rceil``, whereas
   `coverage_standardized_diversity` evaluates the exact closed-form continuous formula for
   ``q = 2`` (`|diff| = 2.23e-4` on ``q = 2`` and `<= 3.5e-6` on ``q = 0, 1``).

3. **Rao's quadratic entropy convention (`:linear` vs `:half_squared`).**
   `FD::dbFD` delegates `RaoQ` on Euclidean trait distances to `ade4::divc`, which evaluates
   ``Q = \frac{1}{2} \sum_{i,j} p_i p_j d_{ij}^2`` (equal to weighted trait variance),
   whereas Botta-Dukát (2005) writes ``Q = \sum_{i,j} p_i p_j d_{ij}``. Both `rao_q` and
   `functional_diversity` expose `rao_convention = :linear` (default) and
   `rao_convention = :half_squared` (matching `FD::dbFD` to `5e-13`).

4. **Exact transcription audit of van der Aart & Smeenk-Enserink (1975).**
   Cross-checking `validation/make_inputs.jl` against the 1975 table caught two single-cell
   abundance typos (site 18 `Zoraspin`: `0`, site 26 `Pardmont`: `0`) and one covariate
   entry (site 16 `fallen_leaves`: `99`), after which every RDA, CCA, PCoA, and PERMANOVA
   quantity agreed with `vegan` and `ape` to `<= 3.64e-12`.
