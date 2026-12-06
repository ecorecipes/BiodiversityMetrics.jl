# Contested biodiversity: Hill-profile crossings, dark diversity, and dual epistemic–normative decision auditing
Simon Frost

- [About this tutorial](#about-this-tutorial)
- [1. Conservation trolley crossings and Lorenz majorisation (Fig.
  1)](#1-conservation-trolley-crossings-and-lorenz-majorisation-fig-1)
- [2. Species-weighting and cumulative contribution curves (Fig.
  2)](#2-species-weighting-and-cumulative-contribution-curves-fig-2)
- [3. Scale representation: additive vs. multiplicative partitioning
  flips (Box
  3)](#3-scale-representation-additive-vs-multiplicative-partitioning-flips-box-3)
- [4. Epistemic sampling shortfalls vs. normative dark
  diversity](#4-epistemic-sampling-shortfalls-vs-normative-dark-diversity)
- [5. Dual epistemic–normative decision auditing & representational
  curvature
  (`DecisionAnalysis.jl`)](#5-dual-epistemicnormative-decision-auditing--representational-curvature-decisionanalysisjl)
- [6. Box 4 normative commitment ledger
  (`ModelProvenance.jl`)](#6-box-4-normative-commitment-ledger-modelprovenancejl)
- [Conceptual & Normative Commitments (Box 4 Disclosure): Two-Site
  Reserve Management
  Audit](#conceptual--normative-commitments-box-4-disclosure-two-site-reserve-management-audit)
  - [Substantive Commitments (Normative — What
    Matters)](#substantive-commitments-normative--what-matters)
  - [Representational Commitments (Operationalisation &
    Formalisation)](#representational-commitments-operationalisation--formalisation)
  - [Technical Commitments (Data-Resolvable
    Implementation)](#technical-commitments-data-resolvable-implementation)
- [References](#references)

## About this tutorial

Newman & Peres-Neto (2026, *Ecological Monographs*, `10.1002/ecm.70098`)
argue that biodiversity is an *essentially contested concept*: choosing
a single scalar diversity index silently embeds substantive value
judgements (which species, facets, or absences count) and
representational commitments (how species abundances, spatial scales, or
uncertainty are weighted) that additional data alone cannot resolve.

This tutorial demonstrates the full `BiodiversityMetrics.jl` `v0.1.1`
toolkit alongside `DecisionAnalysis.jl` and `ModelProvenance.jl`:

1.  **Conservation trolley crossings & Lorenz majorisation** (Fig. 1):
    detecting exact Hill-profile crossing orders $q^*$ via
    `profile_crossings`, `lorenz_dominates`, and `profile_dominates`.
2.  **Species-weighting & cumulative contribution curves** (Fig. 2):
    auditing how much weight rare versus common species receive via
    `species_contributions`.
3.  **Scale-representation flips** (Box 3 & Table 3): contrasting
    Lande (1996) additive partitioning (`additive_alpha_beta_gamma`),
    Jost (2007) multiplicative Hill partitioning (`alpha_beta_gamma`),
    Jurasinski differentiation, and Baselga turnover/nestedness via
    `compare_partitioning`.
4.  **Epistemic sampling shortfalls vs. normative dark diversity**:
    separating undetected *present* species (`chao1`, `sample_coverage`,
    `chao2`) from locally *absent* pool-eligible species
    (`dark_diversity`, `community_completeness`,
    `shortfall_vs_dark_diversity`) and assembling a pluralistic
    `biodiversity_dashboard`.
5.  **Dual epistemic–normative decision auditing & representational
    curvature flips**: combining `biodiversity_conception_suite` with
    `DecisionAnalysis.jl` (`conception_audit`, `ConceptionAdmissible`,
    `ConceptionMinimaxRegret`, `representational_curvature_audit`,
    `conception_guardrail_audit`).
6.  **Machine-auditable Box 4 disclosure**: emitting and verifying a
    `ModelProvenance.CommitmentLedger` via
    `biodiversity_commitment_ledger`.

``` julia
using BiodiversityMetrics
using DecisionAnalysis
using EcologicalInterfaces: no_intervention
using Markdown
using ModelProvenance
using Plots
using Random
using Statistics
using Tables
include(joinpath("..", "_common.jl"))
```

## 1. Conservation trolley crossings and Lorenz majorisation (Fig. 1)

Suppose a reserve planner must choose between two candidate sites:

- **Site A** hosts six species ($S = 6$) but is strongly dominated by
  one generalist (`[65, 12, 9, 7, 4, 3]`).
- **Site B** hosts only four species ($S = 4$) but in perfectly even
  proportions (`[25, 25, 25, 25]`).
- **Site C** is a degraded three-species assemblage (`[50, 25, 25]`)
  with fewer species and lower evenness than Site B.

By Hardy–Littlewood–Pólya majorisation (Patil & Taillie 1982), if
community $X$ strictly Lorenz-dominates community $Y$, then
${}^q D(X) \ge {}^q D(Y)$ holds for *every* Hill order
$q \in [0, \infty]$ regardless of rare-versus-common weighting. When
Lorenz curves cross, however, Hill profiles can reverse order — turning
site selection into a normative “conservation trolley problem” where
richness ($q = 0$) and evenness-weighted diversity ($q = 1, 2$)
disagree.

``` julia
site_a = [65.0, 12.0, 9.0, 7.0, 4.0, 3.0]
site_b = [25.0, 25.0, 25.0, 25.0]
site_c = [50.0, 25.0, 25.0]

pc_ab = profile_crossings(site_a, site_b; q_min = 0.0, q_max = 4.0, n_grid = 250)
pc_bc = profile_crossings(site_b, site_c; q_min = 0.0, q_max = 4.0, n_grid = 250)

md_table(
    ["comparison", "q* crossing(s)", "low-q winner", "high-q winner",
     "Lorenz dominates?", "profile dominates?"],
    [
        [
            "Site A vs Site B",
            join([fmt(q; digits = 4) for q in pc_ab.q_crossings], ", "),
            pc_ab.dominant_low_q, pc_ab.dominant_high_q,
            lorenz_dominates(site_a, site_b) || lorenz_dominates(site_b, site_a),
            profile_dominates(site_a, site_b) || profile_dominates(site_b, site_a),
        ],
        [
            "Site B vs Site C",
            isempty(pc_bc.q_crossings) ? "none" : join(pc_bc.q_crossings, ", "),
            pc_bc.dominant_low_q, pc_bc.dominant_high_q,
            lorenz_dominates(site_b, site_c),
            profile_dominates(site_b, site_c),
        ],
    ]
)
```

| comparison | q\* crossing(s) | low-q winner | high-q winner | Lorenz dominates? | profile dominates? |
|:---|---:|---:|---:|---:|---:|
| Site A vs Site B | 0.638 | `a` | `b` | \- | \- |
| Site B vs Site C | none | `a` | `a` | yes | yes |

Site A and Site B cross at an exact order $q^* \approx 0.638$: any
stakeholder adopting species richness ($q = 0$) ranks Site A ahead of
Site B ($6.0 > 4.0$), whereas any stakeholder adopting exponential
Shannon ($q = 1$) or inverse Simpson ($q = 2$) ranks Site B ahead of
Site A. By contrast, Site B strictly Lorenz-dominates Site C, so every
Hill order $q \ge 0$ unanimously prefers Site B over Site C.

``` julia
q_grid = pc_ab.q_grid
prof_a = pc_ab.profile_a
prof_b = pc_ab.profile_b
prof_c = [hill_number(site_c, q) for q in q_grid]
q_star = pc_ab.q_crossings[1]
d_star = hill_number(site_a, q_star)

p1 = plot(
    q_grid, prof_a;
    color = :firebrick, linewidth = 2, label = "Site A (S=6, skewed)",
    xlabel = "Hill order q", ylabel = "Effective species (^q D)",
    title = "Hill profiles & crossing q*",
    legend = :topright, titlefontsize = 10, guidefontsize = 9,
    tickfontsize = 8, legendfontsize = 8
)
plot!(p1, q_grid, prof_b; color = :steelblue, linewidth = 2, label = "Site B (S=4, even)")
plot!(p1, q_grid, prof_c; color = :grey50, linestyle = :dash, linewidth = 2, label = "Site C (S=3, degraded)")
vline!(p1, [q_star]; color = :black, linestyle = :dot, linewidth = 1, label = "")
scatter!(p1, [q_star], [d_star]; color = :black, markersize = 5, label = "q* = $(fmt(q_star; digits = 3))")

# Descending cumulative Lorenz curves (padded to K = 6)
function lorenz_cum(v, K)
    p = sort(v ./ sum(v); rev = true)
    padded = vcat(p, zeros(K - length(p)))
    return vcat(0.0, cumsum(padded))
end
ks = 0:6
p2 = plot(
    ks, lorenz_cum(site_a, 6);
    color = :firebrick, marker = :circle, markersize = 4, linewidth = 2,
    label = "Site A (skewed)", xlabel = "Top-k species rank",
    ylabel = "Cumulative abundance U_k", title = "Lorenz majorisation curves",
    legend = :bottomright, ylims = (0.0, 1.05),
    titlefontsize = 10, guidefontsize = 9, tickfontsize = 8, legendfontsize = 8
)
plot!(p2, ks, lorenz_cum(site_b, 6); color = :steelblue, marker = :square, markersize = 4, linewidth = 2, label = "Site B (even)")
plot!(p2, ks, lorenz_cum(site_c, 6); color = :grey50, linestyle = :dash, marker = :diamond, markersize = 4, linewidth = 2, label = "Site C (degraded)")

plt_fig1 = plot(
    p1, p2;
    layout = (1, 2), size = (780, 340), dpi = 200,
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm, top_margin = 3Plots.mm
)
png_figure(plt_fig1)
```

![](04_contested_biodiversity_trolley_and_dark_diversity_files/figure-commonmark/cell-4-output-1.png)

## 2. Species-weighting and cumulative contribution curves (Fig. 2)

To make the implicit rare-versus-common weighting of each biodiversity
index transparent, `species_contributions` orders all present species
from rarest to commonest and computes both per-species additive
contributions $c(p_i)$ and the cumulative share contributed by the rarer
50% of species (`rarity_half_share`).

``` julia
grassland = [140.0, 75.0, 42.0, 24.0, 15.0, 9.0, 6.0, 4.0, 3.0, 2.0, 1.0, 1.0]

specs = [
    ("Richness (q = 0)", :richness, 0.0),
    ("Hill kernel (q = 0.5)", :hill, 0.5),
    ("Shannon entropy (q = 1)", :shannon, 1.0),
    ("Gini-Simpson (q = 2)", :gini_simpson, 2.0),
    ("Simpson conc. (q = 2)", :simpson, 2.0),
    ("Berger-Parker (q = Inf)", :hill, Inf),
]
profiles = [(lbl, species_contributions(grassland; metric = m, q = qv)) for (lbl, m, qv) in specs]

md_table(
    ["metric", "order q", "total value", "rarer-half share"],
    [[lbl, pr.q, pr.total_value, pr.rarity_half_share] for (lbl, pr) in profiles];
    digits = 4
)
```

| metric                  | order q | total value | rarer-half share |
|:------------------------|--------:|------------:|-----------------:|
| Richness (q = 0)        |     0.0 |        12.0 |              0.5 |
| Hill kernel (q = 0.5)   |     0.5 |      2.6939 |           0.1985 |
| Shannon entropy (q = 1) |     1.0 |      1.6433 |           0.1459 |
| Gini-Simpson (q = 2)    |     2.0 |      0.7305 |           0.0714 |
| Simpson conc. (q = 2)   |     2.0 |      0.2695 |           0.0024 |
| Berger-Parker (q = Inf) |     Inf |         1.0 |              0.0 |

Notice how sharply the rarer half of the 12-species assemblage loses
influence as $q$ rises: it accounts for exactly 50.0% of species
richness, 14.6% of Shannon entropy, 7.1% of Gini–Simpson diversity, and
just 0.24% of Simpson concentration.

``` julia
n_sp = length(grassland)
rank_frac = collect(1:n_sp) ./ n_sp
cols = [:forestgreen, :teal, :steelblue, :darkorange, :firebrick, :purple]
styles = [:solid, :dash, :solid, :dashdot, :solid, :dot]

plt_fig2 = plot(
    ;
    xlabel = "Cumulative fraction of species (rarest to commonest)",
    ylabel = "Cumulative share of index total",
    title = "Cumulative species contribution curves (12-species grassland)",
    legend = :topleft, size = (660, 370), dpi = 200,
    xlims = (0.0, 1.02), ylims = (-0.02, 1.05),
    titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 8,
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm
)
for ((lbl, pr), c, ls) in zip(profiles, cols, styles)
    plot!(
        plt_fig2, vcat(0.0, rank_frac), vcat(0.0, pr.cumulative_proportion);
        color = c, linestyle = ls, linewidth = 2, label = lbl
    )
end
vline!(plt_fig2, [0.5]; color = :black, linestyle = :dot, linewidth = 1, label = "Rarer 50% threshold")
png_figure(plt_fig2)
```

![](04_contested_biodiversity_trolley_and_dark_diversity_files/figure-commonmark/cell-6-output-1.png)

## 3. Scale representation: additive vs. multiplicative partitioning flips (Box 3)

Even once species richness ($q = 0$) is fixed, partitioning regional
diversity $\gamma$ into local ($\alpha$) and between-site ($\beta$)
components requires a representational choice between Lande (1996)
additive partitioning ($\beta_{\text{add}} = \gamma - \bar{\alpha}$),
Jost (2007) multiplicative Hill partitioning
(${}^q D_\beta = {}^q D_\gamma / {}^q D_\alpha$), Jurasinski
differentiation dissimilarity, and Baselga turnover/nestedness.

Consider two two-site landscapes:

- **Landscape 1** has rich local sites ($S = 8$ each), sharing 4 species
  with 4 unique species per site ($\gamma = 12$).
- **Landscape 2** has species-poorer sites ($S = 3$ each) with zero
  overlap ($\gamma = 6$).

``` julia
landscape_1 = [
    1 1 1 1 1 1 1 1 0 0 0 0;
    1 1 1 1 0 0 0 0 1 1 1 1
]
landscape_2 = [
    1 1 1 0 0 0;
    0 0 0 1 1 1
]

cp1 = compare_partitioning(landscape_1; q = 0.0)
cp2 = compare_partitioning(landscape_2; q = 0.0)

md_table(
    ["landscape", "alpha", "gamma", "Lande beta_add", "Jost beta_mult",
     "Jurasinski diff.", "Baselga total (turn.)"],
    [
        [
            "Landscape 1 (rich, partial overlap)",
            cp1.additive.alpha, cp1.additive.gamma, cp1.additive.beta,
            cp1.multiplicative.beta, cp1.jurasinski_differentiation_beta,
            "$(fmt(cp1.baselga_sorensen.total; digits = 3)) ($(fmt(cp1.baselga_sorensen.turnover; digits = 3)))",
        ],
        [
            "Landscape 2 (poorer, complete turnover)",
            cp2.additive.alpha, cp2.additive.gamma, cp2.additive.beta,
            cp2.multiplicative.beta, cp2.jurasinski_differentiation_beta,
            "$(fmt(cp2.baselga_sorensen.total; digits = 3)) ($(fmt(cp2.baselga_sorensen.turnover; digits = 3)))",
        ],
    ];
    digits = 3
)
```

| landscape | alpha | gamma | Lande beta_add | Jost beta_mult | Jurasinski diff. | Baselga total (turn.) |
|:---|---:|---:|---:|---:|---:|---:|
| Landscape 1 (rich, partial overlap) | 8.0 | 12.0 | 4.0 | 1.5 | 0.5 | 0.5 (0.5) |
| Landscape 2 (poorer, complete turnover) | 3.0 | 6.0 | 3.0 | 2.0 | 1.0 | 1.0 (1.0) |

Lande additive $\beta_{\text{add}}$ ranks **Landscape 1 higher**
($4.0 > 3.0$ additional species), because additive richness beta scales
with local richness $\alpha$, whereas Jost multiplicative ${}^0 D_\beta$
($2.0 > 1.5$ effective distinct communities), Jurasinski Sørensen
differentiation ($1.0 > 0.5$), and Baselga multi-site turnover
($1.0 > 0.5$) all rank **Landscape 2 higher**.

``` julia
p_add = bar(
    ["Landscape 1", "Landscape 2"], [cp1.additive.beta, cp2.additive.beta];
    color = [:steelblue, :darkorange], legend = false,
    ylabel = "Additive beta (species)", title = "Lande additive: L1 > L2",
    ylims = (0.0, 5.0), titlefontsize = 10, guidefontsize = 9, tickfontsize = 9
)
p_mult = bar(
    ["Landscape 1", "Landscape 2"], [cp1.multiplicative.beta, cp2.multiplicative.beta];
    color = [:steelblue, :darkorange], legend = false,
    ylabel = "Multiplicative beta (eff. sites)", title = "Jost multiplicative: L2 > L1",
    ylims = (0.0, 2.5), titlefontsize = 10, guidefontsize = 9, tickfontsize = 9
)
plt_fig3 = plot(
    p_add, p_mult;
    layout = (1, 2), size = (740, 320), dpi = 200,
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm
)
png_figure(plt_fig3)
```

![](04_contested_biodiversity_trolley_and_dark_diversity_files/figure-commonmark/cell-8-output-1.png)

## 4. Epistemic sampling shortfalls vs. normative dark diversity

Biodiversity deficits arise from two fundamentally different sources
that should never be conflated:

- **Epistemic sampling shortfalls** (`chao1`, `sample_coverage`,
  `chao2`): species that are *present* at a site but missed due to
  finite sampling effort. Better sampling shrinks these deficits toward
  zero.
- **Normative locally absent dark diversity** (`dark_diversity`):
  species that are genuinely *absent* from a site yet belong to its
  ecologically suitable regional species pool (Pärtel et al. 2011;
  Carmona & Pärtel 2021). Whether locally absent pool species count
  against a site’s intactness is a conceptual membership-scope
  commitment that does *not* vanish even at 100% sample coverage.

We contrast two surveys of the same six-site × eight-species
metacommunity: a **high-effort** survey with zero singletons
($\hat{C}_i = 1$ at every site) and a **sparse** survey with singletons
and doubletons.

``` julia
comm_high = [
    40 30 20  0  0  0 15  0;
    35 25  0 22  0  0 18  0;
     0 28 38 24 16  0  0  0;
     0  0 30 34 26 20  0  0;
     0  0  0 20 35 32 22 16;
    24  0  0  0 20 30 28 22
]

comm_sparse = [
    12  5  1  0  0  0  1  0;
    10  4  0  2  0  0  1  0;
     0  6  8  2  1  0  0  0;
     0  0  7  9  1  1  0  0;
     0  0  0  3 10  6  1  1;
     5  0  0  0  1  8  4  1
]

sf_high = shortfall_vs_dark_diversity(comm_high; method = :beals)
sf_sparse = shortfall_vs_dark_diversity(comm_sparse; method = :beals)
dd_hyp = dark_diversity(comm_high; method = :hypergeometric)

md_table(
    ["site", "S_obs", "Chao1 undet. (high)", "Chao1 undet. (sparse)",
     "Beals dark", "Hypergeom. dark", "completeness (Beals)"],
    [
        [
            "Site $i", sf_high.observed_richness_site[i],
            sf_high.chao1_undetected_site[i], sf_sparse.chao1_undetected_site[i],
            sf_high.dark_richness_site[i], dd_hyp.dark_richness[i],
            sf_high.completeness_site[i],
        ] for i in 1:6
    ];
    digits = 3
)
```

| site | S_obs | Chao1 undet. (high) | Chao1 undet. (sparse) | Beals dark | Hypergeom. dark | completeness (Beals) |
|:---|---:|---:|---:|---:|---:|---:|
| Site 1 | 4 | 0.0 | 0.947 | 1.5 | 1.096 | 0.981 |
| Site 2 | 4 | 0.0 | 0.471 | 1.521 | 1.367 | 0.967 |
| Site 3 | 4 | 0.0 | 0.471 | 1.458 | 1.222 | 1.009 |
| Site 4 | 4 | 0.0 | 0.944 | 1.5 | 1.222 | 0.981 |
| Site 5 | 5 | 0.0 | 0.952 | 0.983 | 0.851 | 1.626 |
| Site 6 | 5 | 0.0 | 0.947 | 1.117 | 0.831 | 1.499 |

In the high-effort survey, every site achieves sample coverage
$\hat{C} = 1.0$ and zero Chao1 epistemic shortfall (`0.0` undetected
present species), yet both Beals smoothing and Carmona–Pärtel
hypergeometric indication identify 0.98–1.52 (Beals) and 0.83–1.37
(hypergeometric) expected dark-diversity species locally absent per
site.

We can also assemble a pluralistic multi-facet `biodiversity_dashboard`
combining taxonomic Hill numbers, functional diversity, phylogenetic
diversity, and dark diversity into a single `Tables.jl` summary:

``` julia
tree8 = parse_newick(
    "(((sp1:1.0,sp2:1.0):2.0,(sp3:1.5,sp4:1.5):1.5):2.0,((sp5:1.0,sp6:1.0):2.0,(sp7:1.2,sp8:1.2):1.8):2.0);"
)
traits8 = [
    0.0 0.1; 0.3 0.9; 0.9 0.2; 1.2 1.1;
    1.8 0.4; 2.1 1.3; 0.6 1.7; 1.6 1.9
]
dash = biodiversity_dashboard(
    comm_high;
    traits = traits8,
    tree = tree8,
    q_orders = [0.0, 1.0, 2.0],
    dark_method = :beals,
    species_names = Symbol.("sp" .* string.(1:8)),
    site_names = Symbol.("site_" .* string.(1:6))
)
drows = Tables.rows(dash)
md_table(
    ["site", "q=0", "q=1", "q=2", "FDis", "Faith PD", "dark", "completeness"],
    [
        [r.site, r.hill_q0, r.hill_q1, r.hill_q2, r.fdis, r.faith_pd,
         r.dark_richness, r.completeness] for r in drows
    ];
    digits = 3
)
```

| site     | q=0 |   q=1 |   q=2 |  FDis | Faith PD |  dark | completeness |
|:---------|----:|------:|------:|------:|---------:|------:|-------------:|
| `site_1` | 4.0 | 3.741 | 3.528 | 0.879 |     14.0 |   1.5 |        0.981 |
| `site_2` | 4.0 |  3.88 | 3.762 | 0.965 |     14.0 | 1.521 |        0.967 |
| `site_3` | 4.0 | 3.823 | 3.672 | 0.836 |     14.5 | 1.458 |        1.009 |
| `site_4` | 4.0 | 3.928 | 3.863 | 0.872 |     12.5 |   1.5 |        0.981 |
| `site_5` | 5.0 | 4.794 | 4.611 | 1.007 |     15.2 | 0.983 |        1.626 |
| `site_6` | 5.0 | 4.945 | 4.891 | 1.431 |     15.2 | 1.117 |        1.499 |

``` julia
sites_x = collect(1:6)
p_sf = plot(
    ;
    xlabel = "Site", ylabel = "Expected missing species",
    title = "Epistemic shortfall vs. normative dark diversity",
    xticks = (sites_x, ["S$i" for i in sites_x]),
    legend = :topright, ylims = (0.0, 2.45),
    titlefontsize = 10, guidefontsize = 9, tickfontsize = 8, legendfontsize = 7
)
bar!(p_sf, sites_x .- 0.27, sf_sparse.chao1_undetected_site; bar_width = 0.24, color = :goldenrod, label = "Epistemic Chao1 (sparse)")
bar!(p_sf, sites_x, sf_high.dark_richness_site; bar_width = 0.24, color = :steelblue, label = "Normative dark (Beals)")
bar!(p_sf, sites_x .+ 0.27, dd_hyp.dark_richness; bar_width = 0.24, color = :darkslateblue, label = "Normative dark (Hypergeom.)")

p_comp = bar(
    ["S$i" for i in sites_x], community_completeness(sf_high.dark_diversity_result);
    color = :teal, legend = false,
    xlabel = "Site", ylabel = "ln(observed / dark)",
    title = "Community completeness (Beals)",
    ylims = (0.0, 1.9),
    titlefontsize = 10, guidefontsize = 9, tickfontsize = 8
)
hline!(p_comp, [0.0]; color = :black, linestyle = :dash, linewidth = 1, label = "")

plt_fig4 = plot(
    p_sf, p_comp;
    layout = (1, 2), size = (780, 340), dpi = 200,
    left_margin = 5Plots.mm, bottom_margin = 5Plots.mm
)
png_figure(plt_fig4)
```

![](04_contested_biodiversity_trolley_and_dark_diversity_files/figure-commonmark/cell-11-output-1.png)

## 5. Dual epistemic–normative decision auditing & representational curvature (`DecisionAnalysis.jl`)

A single `biodiversity_decision_problem` optimises one fixed utility (by
default `:hill_q1`). Using `biodiversity_conception_suite`, we evaluate
the exact same `CommunityScenarioProblem` simultaneously across
substantive Hill orders ($q = 0, 1, 2$), representational transforms
(`:shannon_entropy`, `:gini_simpson`), and
phylogenetic/functional/spatial facets (`:faith_pd`, `:fdis`,
`:beta_q1`) inside a `DecisionAnalysis.ConceptionSet`.

Here a manager compares three actions on a two-site community with four
species on a deep-branched phylogeny:

- `:status_quo`: no intervention; rare phylogenetically distinct species
  decline when `rare_surv` is low.
- `:rare_corridor`: establishes dispersal corridors for rare distinct
  specialists (high richness $q = 0$, high Faith’s PD and functional
  dispersion, moderate evenness).
- `:even_management`: reduces the dominant competitor and equalises core
  species (highest $q = 2$ inverse Simpson evenness, lower rare-species
  rescue).

``` julia
comm_mgmt = [
    48.0 24.0  4.0  2.0;
    40.0 20.0  2.0  1.0
]
tree_mgmt = parse_newick("((sp1:1.0,sp2:1.0):1.0,(sp3:4.5,sp4:4.5):3.0);")
traits_mgmt = [
    0.0 0.0;
    0.2 0.1;
    2.5 0.2;
    0.1 2.8
]

mgmt_effect(M, θ, act) = begin
    if act === no_intervention
        [M[:, 1] .* 1.0 M[:, 2] .* 0.9 M[:, 3] .* θ.rare_surv M[:, 4] .* θ.rare_surv]
    elseif act === :rare_corridor
        # Rescues rare phylogenetically/functionally distinct species (sp3, sp4),
        # while dominant sp1 remains abundant.
        [M[:, 1] .* 1.15 M[:, 2] .* 0.85 M[:, 3] .* (1.0 + 1.8 * θ.corridor_gain) M[:, 4] .* (1.0 + 1.8 * θ.corridor_gain)]
    else # :even_management
        # Strongly evens core species sp1 & sp2, boosts moderate abundances,
        # but leaves sp4 near extirpation under poor survival.
        sp4_mult = θ.rare_surv < 0.45 ? 0.0 : 0.4
        [M[:, 1] .* 0.55 M[:, 2] .* 1.15 M[:, 3] .* 2.2 M[:, 4] .* sp4_mult]
    end
end

prob_mgmt = CommunityScenarioProblem(
    comm_mgmt, (; rare_surv = 0.5, corridor_gain = 0.8);
    action_effect = mgmt_effect, tree = tree_mgmt, traits = traits_mgmt
)

rng = Xoshiro(2026)
n_draws = 30
draws_mgmt = (;
    rare_surv = 0.15 .+ 0.70 .* rand(rng, n_draws),
    corridor_gain = 0.30 .+ 1.10 .* rand(rng, n_draws),
)
belief_mgmt = SampleBelief(draws_mgmt)

suite = biodiversity_conception_suite(
    prob_mgmt,
    [
        :status_quo => no_intervention,
        :rare_corridor => :rare_corridor,
        :even_management => :even_management,
    ];
    draws = belief_mgmt,
    q_orders = [0.0, 1.0, 2.0],
    include_representations = true,
    include_facets = true,
    seed = 42
)

aud = conception_audit(suite, belief_mgmt; baseline = :status_quo)
adm = decide(suite, belief_mgmt, ConceptionAdmissible())
mmr = decide(suite, belief_mgmt, ConceptionMinimaxRegret(; normalize = :range))
gaud = conception_guardrail_audit(
    suite, FiniteBelief(belief_mgmt);
    primary = :hill_q2, min_retention = 0.80, alpha = 0.80
)

fmt_syms(v) = isempty(v) ? "none" : join(["`" * String(a) * "`" for a in v], ", ")

md_table(
    ["conception", "layer", "optimal action", "EVPI"],
    [
        [
            suite.names[k], suite.layers[k],
            fmt_syms(aud.optimal_by_conception[k]),
            aud.frame_voi.evpi[k],
        ] for k in eachindex(suite.names)
    ];
    digits = 4
)
```

| conception        |              layer |                optimal action |   EVPI |
|:------------------|-------------------:|------------------------------:|-------:|
| `hill_q0`         |      `substantive` | `status_quo`, `rare_corridor` |    0.0 |
| `hill_q1`         |      `substantive` |             `even_management` | 0.0312 |
| `hill_q2`         |      `substantive` |             `even_management` |    0.0 |
| `shannon_entropy` | `representational` |             `even_management` | 0.0113 |
| `gini_simpson`    | `representational` |             `even_management` |    0.0 |
| `faith_pd`        |      `substantive` | `status_quo`, `rare_corridor` |    0.0 |
| `fdis`            |      `substantive` |               `rare_corridor` | 0.0256 |
| `beta_q1`         |      `substantive` |               `rare_corridor` | 0.0001 |

``` julia
md_table(
    ["audit diagnostic", "value"],
    [
        ["contestation regime", aud.contestation_regime],
        ["unanimous actions", fmt_syms(aud.unanimous_actions)],
        ["ConceptionAdmissible set", fmt_syms(adm.chosen)],
        ["ConceptionMinimaxRegret choice", fmt_syms(mmr.chosen)],
        ["post-information consensus prob.", aud.post_info_consensus_prob],
        ["residual normative conflict", aud.residual_normative_conflict],
        ["guardrail divergence (primary :hill_q2)", gaud.divergence_class],
    ];
    digits = 4
)
```

| audit diagnostic | value |
|:---|---:|
| contestation regime | `coupled_epistemic_normative` |
| unanimous actions | none |
| ConceptionAdmissible set | `status_quo`, `rare_corridor`, `even_management` |
| ConceptionMinimaxRegret choice | `rare_corridor` |
| post-information consensus prob. | 0.3333 |
| residual normative conflict | 0.6667 |
| guardrail divergence (primary :hill_q2) | `guardrail_shortfall` |

Next, we isolate **representational curvature normativity** under
empirical uncertainty using
`DecisionAnalysis.representational_curvature_audit`: comparing a
reliable four-species restoration (`:safe_moderate`, guaranteed
$H = \ln 4$, ${}^1 D = 4.0$) against a high-variance boom-or-bust
restoration (`:risky_boom`, achieving $S = 10$ even species in a
favourable climate state but collapsing to a single species in drought).
Because ${}^1 D = \exp(H)$ is strictly convex in $H$, Jensen’s
inequality reverses the expected-utility optimum even though
$\exp(\cdot)$ is strictly increasing!

``` julia
prob_curv = CommunityScenarioProblem(
    [10.0 10.0 10.0 10.0],
    (; climate = 1);
    action_effect = (_, θ, act) -> begin
        if act === :safe_moderate
            [25.0 25.0 25.0 25.0 0.0 0.0 0.0 0.0 0.0 0.0]
        else
            θ.climate == 1 ? fill(10.0, 1, 10) : [100.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
        end
    end
)
suite_curv = biodiversity_conception_suite(
    prob_curv,
    [:safe_moderate => :safe_moderate, :risky_boom => :risky_boom];
    draws = (; climate = [1, 2]),
    q_orders = [1.0],
    include_representations = true,
    include_facets = false
)
bel_curv = FiniteBelief(suite_curv.states, [0.5, 0.5])
curv_rep = representational_curvature_audit(
    suite_curv[:shannon_entropy],
    bel_curv,
    (; shannon_H = identity, hill_expH = exp)
)

md_table(
    ["representation", "E[safe_moderate]", "E[risky_boom]", "optimal action", "norm. EVPI"],
    [
        [
            curv_rep.representations[k],
            mean(curv_rep.conceptions[k].Q[1, :]),
            mean(curv_rep.conceptions[k].Q[2, :]),
            curv_rep.optimal_actions[k],
            curv_rep.normalized_evpi[k],
        ] for k in eachindex(curv_rep.representations)
    ];
    digits = 4
)
```

| representation | E\[safe_moderate\] | E\[risky_boom\] |  optimal action | norm. EVPI |
|:---------------|-------------------:|----------------:|----------------:|-----------:|
| `shannon_H`    |             1.3863 |          1.1513 | `safe_moderate` |      0.199 |
| `hill_expH`    |                4.0 |             5.5 |    `risky_boom` |     0.1667 |

``` julia
# Figure 5: left = normalised expected utility across conceptions; right = curvature flip
E_mat = mmr.details.expected_utilities
K_c = length(suite.names)
E_norm = similar(E_mat)
for k in 1:K_c
    col = E_mat[:, k]
    span = maximum(col) - minimum(col)
    E_norm[:, k] = span > 0 ? (col .- minimum(col)) ./ span : fill(0.5, length(col))
end

short_c = [replace(String(nm), "_" => "\n") for nm in suite.names]
p_conc = plot(
    ;
    xlabel = "Conception", ylabel = "Range-normalised E[U]",
    title = "Action ranking across conceptions",
    xticks = (1:K_c, short_c), ylims = (-0.08, 1.32),
    legend = :top, legend_columns = 3,
    titlefontsize = 10, guidefontsize = 9, tickfontsize = 7, legendfontsize = 7
)
act_cols = [:grey45, :forestgreen, :steelblue]
act_mk = [:circle, :square, :diamond]
act_lbls = ["status quo", "rare corridor", "even mgmt"]
for (a_i, a_lbl) in enumerate(act_lbls)
    plot!(
        p_conc, 1:K_c, E_norm[a_i, :];
        color = act_cols[a_i], marker = act_mk[a_i], markersize = 4,
        linewidth = 2, label = a_lbl
    )
end

h_vals = collect(range(0.0, log(10.0); length = 150))
p_curv = plot(
    h_vals, exp.(h_vals);
    color = :black, linewidth = 2, label = "^1 D = exp(H)",
    xlabel = "Shannon entropy H (nats)", ylabel = "Hill number ^1 D = exp(H)",
    title = "Representational curvature flip (Jensen)",
    legend = :topleft, titlefontsize = 10, guidefontsize = 9,
    tickfontsize = 8, legendfontsize = 8
)
# Chord connecting boom (H=log 10, D=10) and bust (H=0, D=1)
plot!(p_curv, [0.0, log(10.0)], [1.0, 10.0]; color = :firebrick, linestyle = :dash, linewidth = 2, label = "Risky lottery chord")
scatter!(p_curv, [0.5 * log(10.0)], [5.5]; color = :firebrick, markersize = 6, label = "E[Risky]: H=1.15, D=5.5")
scatter!(p_curv, [log(4.0)], [4.0]; color = :steelblue, marker = :diamond, markersize = 6, label = "Safe: H=1.39, D=4.0")

plt_fig5 = plot(
    p_conc, p_curv;
    layout = (1, 2), size = (820, 360), dpi = 200,
    left_margin = 5Plots.mm, bottom_margin = 7Plots.mm
)
png_figure(plt_fig5)
```

![](04_contested_biodiversity_trolley_and_dark_diversity_files/figure-commonmark/cell-15-output-1.png)

## 6. Box 4 normative commitment ledger (`ModelProvenance.jl`)

Finally, `biodiversity_commitment_ledger` records every substantive,
representational, and technical commitment across all nine contestation
dimensions of Newman & Peres-Neto (2026, Table 4 & Box 4), verifies the
ledger fail-closed via `ModelProvenance.verify_commitments`, and
automatically annotates decision consequentiality directly from our live
`ConceptionAudit`:

``` julia
ledger = biodiversity_commitment_ledger(;
    model_name = "Two-Site Reserve Management Audit",
    q_chosen = "q = 1 (exponential Shannon) audited across q in {0, 1, 2}",
    partitioning = "multiplicative (Jost 2007) contrasted with Lande (1996) additive",
    dimension = "pluralistic multi-facet dashboard (taxonomic, functional, phylogenetic)",
    dark_diversity_included = true,
    temporal_baseline = "present observed assemblage",
    citations = ["NewmanPeresNeto2026", "Jost2007", "Partel2011"],
    notes = "Consequentiality flags populated directly from DecisionAnalysis.conception_audit.",
    audit = aud
)

Markdown.parse(render_commitments_markdown(ledger; pandoc_citations = false))
```

## Conceptual & Normative Commitments (Box 4 Disclosure): Two-Site Reserve Management Audit

- **Model:** Two-Site Reserve Management Audit
- **Commitments:** 10 (`:substantive` = 6, `:representational` = 3,
  `:technical` = 1)
- **Epistemic vs normative split:** data-resolvable = 1, normative
  judgement = 9 (90.0%)
- **Decision consequentiality:** consequential = 9, non-consequential =
  0, unassessed = 1
- **Notes:** Consequentiality flags populated directly from
  DecisionAnalysis.conception_audit.

### Substantive Commitments (Normative — What Matters)

*Normative and conceptual judgements specifying what ecological
properties, boundaries, and assessment purposes matter; not resolvable
by empirical data alone.*

| ID | Concept | Dimension | Chosen | Alternatives | Justification | Consequential | Data-resolvable | Citations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `biological_dimension` | `:biodiversity` | `:biological_dimension` | pluralistic multi-facet dashboard (taxonomic, functional, phylogenetic) | taxonomic; functional (FRic, FEve, FDiv, FDis, Rao Q, functional Hill); phylogenetic (Faith PD, phylogenetic Hill); pluralistic multi-facet biodiversity dashboard | Specifies which biological facet (taxonomic, functional, phylogenetic, or multi-facet) constitutes the focal conservation value. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `membership_scope` | `:biodiversity` | `:membership_scope` | observed assemblage plus locally absent dark diversity species pool | observed present assemblage only (dark diversity excluded); native-only observed assemblage excluding non-native and transient species | Determines whether locally absent pool-eligible species (dark diversity) count alongside observed local richness when evaluating site intactness. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `spatial_scale` | `:biodiversity` | `:spatial_scale` | site-to-landscape survey extent | fine-grain local plot scale; bioregional or catchment extent | Defines the spatial grain and landscape extent over which local alpha and regional gamma assemblages are delineated. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `unit_boundary` | `:biodiversity` | `:unit_boundary` | sampled plot or management site | ecological habitat patch or watershed boundary; administrative reserve or jurisdictional boundary | Fixes the ecological unit boundary separating within-unit alpha diversity from between-unit beta differentiation. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `temporal_frame` | `:biodiversity` | `:temporal_frame` | present observed assemblage | pre-industrial or historical intact reference; projected future climate-adjusted reference | Sets the temporal reference state against which biodiversity gain, depletion, or intactness is judged. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `assessment_purpose` | `:biodiversity` | `:assessment_purpose` | comparative biodiversity assessment and management prioritisation | statutory threat or Red List status compliance; ecosystem functioning and service provisioning valuation | Clarifies the overarching scientific or conservation governance purpose guiding metric selection and decision criteria. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |

### Representational Commitments (Operationalisation & Formalisation)

*Mathematical formalisations, weighting schemes, scaling rules, and
utility-curvature choices linking substantive concepts to model
quantities; require explicit disclosure and sensitivity auditing rather
than data collection alone.*

| ID | Concept | Dimension | Chosen | Alternatives | Justification | Consequential | Data-resolvable | Citations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `element_weighting` | `:biodiversity` | `:element_weighting` | q = 1 (exponential Shannon) audited across q in {0, 1, 2} | q = 0 (species richness); q = 1 (exponential Shannon); q = 2 (inverse Simpson); full Hill profile across q \>= 0 | Sets the relative weighting of rare versus common species along the Hill-number continuum q \>= 0, which can reverse rankings when diversity profiles cross. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `scale_representation` | `:biodiversity` | `:scale_representation` | multiplicative (Jost 2007) contrasted with Lande (1996) additive | additive (Lande 1996); multiplicative (Jost 2007); Baselga turnover and nestedness (Baselga 2010, 2017); Jurasinski proportional versus differentiation beta diversity | Fixes the mathematical rule decomposing regional diversity into local alpha and spatial beta components (additive, multiplicative, or turnover/nestedness). | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |
| `utility_curvature` | `:biodiversity` | `:utility_curvature` | effective species number (linear Hill scale) | Shannon entropy (concave logarithmic scale); Gini-Simpson diversity (bounded concave scale); probabilistic safe minimum standard guardrail | Specifies the representational scale under uncertainty (linear effective species versus concave entropy or Gini-Simpson), affecting expected-utility rankings and VOI. | Yes | No | NewmanPeresNeto2026, Jost2007, Partel2011 |

### Technical Commitments (Data-Resolvable Implementation)

*Statistical, computational, and estimation choices conditional on fixed
substantive and representational commitments; resolvable in principle
through empirical data or value-of-information analysis.*

| ID | Concept | Dimension | Chosen | Alternatives | Justification | Consequential | Data-resolvable | Citations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sampling_standardisation` | `:biodiversity` | `:membership_scope` | sample-coverage rarefaction and Chao1/Chao2 shortfall estimation | unstandardised raw survey counts; equal-effort size-based rarefaction | Accounts for epistemic sampling shortfalls (undetected present species) conditional on fixed substantive and representational commitments; resolvable in principle via additional sampling. | Unassessed | Yes | NewmanPeresNeto2026, Jost2007, Partel2011 |

## References

- Carmona, C. P., & Pärtel, M. (2021). Estimating probabilistic
  site-specific species pools and dark diversity from co-occurrence
  data. *Methods in Ecology and Evolution*, 12, 1466–1472.
- Jost, L. (2007). Partitioning diversity into independent alpha and
  beta components. *Ecology*, 88, 2427–2439.
- Jurasinski, G., Retzer, V., & Beierkuhnlein, C. (2009). Inventory,
  differentiation, and proportional diversity: a consistent terminology
  for quantifying species diversity. *Oecologia*, 159, 15–26.
- Lande, R. (1996). Statistics and partitioning of species diversity,
  and similarity among multiple communities. *Oikos*, 76, 5–13.
- Newman, E. A., & Peres-Neto, P. R. (2026). Biodiversity as an
  essentially contested concept. *Ecological Monographs*, e70098.
  `10.1002/ecm.70098`.
- Pärtel, M., Szava-Kovats, R., & Zobel, M. (2011). Dark diversity:
  shedding light on absent species. *Trends in Ecology & Evolution*, 26,
  124–128.
- Pärtel, M., Szava-Kovats, R., & Zobel, M. (2013). Community
  completeness: linking local and dark diversity within the species pool
  concept. *Folia Geobotanica*, 48, 307–317.
- Patil, G. P., & Taillie, C. (1982). Diversity as a concept and its
  measurement. *Journal of the American Statistical Association*, 77,
  548–561.
