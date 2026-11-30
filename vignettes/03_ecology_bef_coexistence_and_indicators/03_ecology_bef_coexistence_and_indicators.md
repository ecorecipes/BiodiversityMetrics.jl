# Biodiversity-ecosystem functioning, Modern Coexistence Theory, and conservation indicators
Simon Frost

- [About this case study](#about-this-case-study)
- [1. Loreau & Hector (2001) BEF additive
  partitioning](#1-loreau--hector-2001-bef-additive-partitioning)
- [2. Chesson (2000) and Godoy & Levine (2014) Modern Coexistence
  Theory](#2-chesson-2000-and-godoy--levine-2014-modern-coexistence-theory)
- [3. Conservation indicators wired into
  `DecisionAnalysis.jl`](#3-conservation-indicators-wired-into-decisionanalysisjl)
  - [Live conservation decision analysis
    (`DecisionAnalysis.jl`)](#live-conservation-decision-analysis-decisionanalysisjl)

## About this case study

Part 1 demonstrates the Loreau & Hector (2001, *Nature* 412:72–76)
additive partitioning of net biodiversity effects
($\Delta Y = \text{Complementarity} + \text{Selection}$) on illustrative
grassland polyculture experiments patterned on the pan-European BIODEPTH
design. Part 2 reproduces the Chesson (2000, *Annual Review of Ecology
and Systematics* 31:343–366) and Godoy & Levine (2014, *Ecology*
95:726–736) Modern Coexistence Theory niche-versus-fitness phase diagram
across annual-plant Beverton–Holt and continuous Lotka–Volterra
competition pairs. Part 3 combines the Living Planet Index (Collen et
al. 2009; McRae et al. 2017), IUCN Red List v3.1 quantitative Criteria A
& B, and the Biodiversity Intactness Index (Scholes & Biggs 2005) with
live decision analysis under uncertainty through `DecisionAnalysis.jl`.

``` julia
using BiodiversityMetrics
using DecisionAnalysis
using EcologicalInterfaces: no_intervention
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Loreau & Hector (2001) BEF additive partitioning

In Loreau & Hector (2001), the net biodiversity effect
$\Delta Y = Y_O - Y_E$ in an $N$-species polyculture is partitioned
identically into a **complementarity effect**
$CE = N \overline{\Delta RY}\,\bar{M}$ (resource partitioning /
facilitation) and a **selection effect**
$SE = N \operatorname{cov}_N(\Delta RY, M)$ (dominance by high- or
low-yielding monoculture species). Across the eight European BIODEPTH
sites, Loreau & Hector (2001, Table 1) found a positive average net
effect driven primarily by positive complementarity alongside a slightly
negative overall mean selection effect, with positive selection at
individual sites where a single productive species dominated.

We evaluate four clearly labelled illustrative 4-species grassland
mixtures spanning the canonical ecological mechanisms (forb, legume,
tall grass, and short grass monoculture yields
$M = [220, 340, 520, 180]\;\mathrm{g\,m^{-2}}$):

``` julia
mono = [220.0, 340.0, 520.0, 180.0] # forb, legume, tall grass, short grass (g / m^2)
mixtures = [
    ("Complementarity (legume-forb-grass)", [95.0, 140.0, 180.0, 75.0]),
    ("Positive selection (tall-grass dominant)", [35.0, 55.0, 340.0, 20.0]),
    ("Negative selection (short-grass dominant)", [65.0, 70.0, 75.0, 125.0]),
    ("Transgressive facilitation", [120.0, 185.0, 210.0, 95.0]),
]

lh_results = [(name, loreau_hector_partition(mono, y)) for (name, y) in mixtures]
md_table(["mixture scenario", "Y_O", "Y_E", "Delta Y", "Complementarity (CE)",
          "Selection (SE)", "RYT", "D_max"],
         [[name, r.observed_yield, r.expected_yield, r.net_effect, r.complementarity,
           r.selection, r.relative_yield_total, r.transgressive_overyielding]
          for (name, r) in lh_results]; digits=2)
```

| mixture scenario | Y_O | Y_E | Delta Y | Complementarity (CE) | Selection (SE) | RYT | D_max |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Complementarity (legume-forb-grass) | 490 | 315 | 175 | 191.02 | -16.02 | 1.61 | -0.06 |
| Positive selection (tall-grass dominant) | 450 | 315 | 135 | 27.03 | 107.97 | 1.09 | -0.13 |
| Negative selection (short-grass dominant) | 335 | 315 | 20 | 107.1 | -87.1 | 1.34 | -0.36 |
| Transgressive facilitation | 610 | 315 | 295 | 321.68 | -26.68 | 2.02 | 0.17 |

Every row satisfies $\Delta Y = CE + SE$ to machine precision, and only
the transgressive facilitation mixture achieves $D_{\max} > 0$
(exceeding the best monoculture yield of $520\;\mathrm{g\,m^{-2}}$).

``` julia
labels_short = ["Compl.", "Pos. sel.", "Neg. sel.", "Transgr."]
ce_vals = [r.complementarity for (_, r) in lh_results]
se_vals = [r.selection for (_, r) in lh_results]
net_vals = [r.net_effect for (_, r) in lh_results]

plt_lh = bar((1:4) .- 0.25, ce_vals; bar_width=0.22, color=:steelblue,
             label="Complementarity (CE)", xticks=(1:4, labels_short),
             ylabel="Biomass effect (g / m^2)",
             title="Loreau & Hector (2001) BEF partitioning")
bar!(plt_lh, 1:4, se_vals; bar_width=0.22, color=:darkorange, label="Selection (SE)")
bar!(plt_lh, (1:4) .+ 0.25, net_vals; bar_width=0.22, color=:forestgreen,
     label="Net effect (Delta Y)")
hline!(plt_lh, [0.0]; color=:black, linewidth=1, label="")
png_figure(plt_lh)
```

![](03_ecology_bef_coexistence_and_indicators_files/figure-commonmark/cell-4-output-1.png)

## 2. Chesson (2000) and Godoy & Levine (2014) Modern Coexistence Theory

Under Chesson’s Modern Coexistence Theory, stable coexistence requires
stabilising niche differences $1 - \rho > 0$ strong enough to overcome
average fitness differences $\kappa_2 / \kappa_1$:

$$\rho < \frac{\kappa_2}{\kappa_1} < \frac{1}{\rho}.$$

We evaluate five illustrative species pairs covering both annual-plant
Beverton–Holt dynamics with seed banks (Godoy & Levine 2014) and
continuous Lotka–Volterra competition, and plot them on the exact
analytical phase diagram:

``` julia
mct_pairs = [
    ("Annual pair A (coexistence)", :beverton_holt, (9.0, 7.5), [0.08 0.02; 0.025 0.09],
     (0.7, 0.65), (0.4, 0.45)),
    ("Annual pair B (sp1 wins)", :beverton_holt, (12.0, 3.2), [0.06 0.035; 0.04 0.07],
     (0.8, 0.6), (0.3, 0.3)),
    ("Annual pair C (priority)", :beverton_holt, (6.0, 6.1), [0.05 0.085; 0.09 0.05],
     (1.0, 1.0), (0.0, 0.0)),
    ("LV pair D (coexistence)", :lotka_volterra, (1.4, 1.1), [0.04 0.014; 0.016 0.038],
     (1.0, 1.0), (0.0, 0.0)),
    ("LV pair E (sp2 wins)", :lotka_volterra, (0.7, 1.9), [0.05 0.04; 0.025 0.035],
     (1.0, 1.0), (0.0, 0.0)),
]

mct_res = map(mct_pairs) do (nm, mod, gr, A, germ, surv)
    r = mod === :beverton_holt ?
        chesson_coexistence(gr, A; model=mod, germination=germ, seed_survival=surv) :
        chesson_coexistence(gr, A; model=mod)
    return (nm, r)
end

md_table(["pair", "model", "1 - rho", "kappa2 / kappa1", "r_{1->2}", "r_{2->1}", "outcome"],
         [[nm, r.model, r.niche_difference, r.fitness_ratio, r.invasion_rate_1,
           r.invasion_rate_2, r.outcome] for (nm, r) in mct_res]; digits=3)
```

| pair | model | 1 - rho | kappa2 / kappa1 | r\_{1-\>2} | r\_{2-\>1} | outcome |
|:---|---:|---:|---:|---:|---:|---:|
| Annual pair A (coexistence) | `beverton_holt` | 0.736 | 0.655 | 1.155 | 0.601 | `coexistence` |
| Annual pair B (sp1 wins) | `beverton_holt` | 0.423 | 0.111 | 1.807 | -0.945 | `species1_wins` |
| Annual pair C (priority) | `beverton_holt` | -0.749 | 0.991 | -0.477 | -0.494 | `priority_effect` |
| LV pair D (coexistence) | `lotka_volterra` | 0.616 | 0.754 | 0.995 | 0.54 | `coexistence` |
| LV pair E (sp2 wins) | `lotka_volterra` | 0.244 | 4.104 | -1.471 | 1.55 | `species2_wins` |

``` julia
nd_coex = collect(range(0.01, 0.90; length=120))
rho_c = 1.0 .- nd_coex
nd_prio = collect(range(-0.90, -0.01; length=120))
rho_p = 1.0 .- nd_prio

plt_mct = plot(; xlabel="Stabilising niche difference (1 - rho)",
               ylabel="Fitness ratio (kappa2 / kappa1)",
               title="Chesson (2000) coexistence phase diagram",
               xlims=(-0.95, 0.95), ylims=(0.15, 6.0), yscale=:log10,
               legend=:outertopright)
plot!(plt_mct, nd_coex, 1.0 ./ rho_c; color=:forestgreen, linewidth=2,
      label="Coexistence boundary (1/rho, rho)")
plot!(plt_mct, nd_coex, rho_c; color=:forestgreen, linewidth=2, label="")
plot!(plt_mct, nd_prio, rho_p; color=:firebrick, linestyle=:dash, linewidth=2,
      label="Priority-effect boundary")
plot!(plt_mct, nd_prio, 1.0 ./ rho_p; color=:firebrick, linestyle=:dash, linewidth=2,
      label="")
vline!(plt_mct, [0.0]; color=:gray60, linestyle=:dot, label="")
hline!(plt_mct, [1.0]; color=:gray60, linestyle=:dot, label="")

out_cols = Dict(:coexistence => :forestgreen, :priority_effect => :firebrick,
                :species1_wins => :steelblue, :species2_wins => :darkorange)
for (nm, r) in mct_res
    scatter!(plt_mct, [r.niche_difference], [r.fitness_ratio];
             color=out_cols[r.outcome], markersize=6, label=nm)
end
png_figure(plt_mct)
```

![](03_ecology_bef_coexistence_and_indicators_files/figure-commonmark/cell-6-output-1.png)

## 3. Conservation indicators wired into `DecisionAnalysis.jl`

We now evaluate three macro-ecological conservation indicators on
illustrative regional monitoring data: the diversity-weighted Living
Planet Index (`living_planet_index`), IUCN Red List Criteria A & B
(`iucn_criterion_a`, `iucn_criterion_b`), and the Biodiversity
Intactness Index (`biodiversity_intactness_index`):

``` julia
years = collect(2014:2023)
lpi_mat = Union{Missing,Float64}[
    120 112 106 missing  95  88  84  80  76  72;
     85  80  78      74  70  66  60  56  52  48;
    200 198 195     190 185 182 180 176 174 170;
     60  52  44      38  32  26  22  18  16  14;
     90  82  76      70  65  60 missing  54  50  45;
    150 155 152     148 144 140 138 135 130 128;
     45  38  30      24  18  14  10   8   6   5;
     70  64  58      50  42  36  30  26  22  18
]
groups = [:bird, :bird, :bird, :mammal, :mammal, :mammal, :amphibian, :amphibian]
gweights = (; bird=0.40, mammal=0.35, amphibian=0.25)

lpi_unw = living_planet_index(lpi_mat; years, n_boot=200, seed=77)
lpi_w = living_planet_index(lpi_mat; years, groups, group_weights=gweights, n_boot=200,
                            seed=77)

# IUCN Criterion A on the declining amphibian clade (10-year change) & Criterion B on range
amp_decline = 100.0 * (1.0 - (5 + 18) / (45 + 70))
iucn_a = iucn_criterion_a(amp_decline; subcriterion=:A2)
occ_km = [0.0 0.0; 18.0 2.0; 22.0 14.0; 8.0 20.0; -4.0 10.0; 9.0 9.0]
eoo = extent_of_occurrence(occ_km)
aoo = area_of_occupancy(occ_km; cell_size=2.0)
iucn_b = iucn_criterion_b(; eoo_km2=eoo, aoo_km2=aoo, n_locations=4,
                          continuing_decline=true)

# Scholes & Biggs (2005) Biodiversity Intactness Index across 4 land-use classes
bii_res = biodiversity_intactness_index([1.0 0.85 0.50 0.15;
                                         1.0 0.80 0.45 0.10;
                                         1.0 0.70 0.30 0.05],
                                        [350.0, 250.0, 250.0, 150.0],
                                        [140.0, 90.0, 55.0];
                                        group_labels=[:birds, :mammals, :amphibians],
                                        landuse_labels=[:protected, :secondary, :pasture, :urban])

md_table(["indicator", "estimate", "interpretation"],
         [["Unweighted LPI (2023)", lpi_unw.index[end],
           "95% CI [$(fmt(lpi_unw.lower[end])), $(fmt(lpi_unw.upper[end]))]"],
          ["Diversity-weighted LPI (2023)", lpi_w.index[end],
           "95% CI [$(fmt(lpi_w.lower[end])), $(fmt(lpi_w.upper[end]))]"],
          ["IUCN Criterion A (amphibians)", amp_decline,
           "$(iucn_a.category) ($(iucn_a.criteria_string), % decline)"],
          ["IUCN Criterion B (range)", eoo,
           "$(iucn_b.category) ($(iucn_b.criteria_string); EOO=$(fmt(eoo)) km^2, AOO=$(fmt(aoo)) km^2)"],
          ["Regional BII", bii_res.bii,
           "intactness relative to pristine reference (1.0)"]]; digits=3)
```

| indicator | estimate | interpretation |
|:---|---:|---:|
| Unweighted LPI (2023) | 0.411 | 95% CI \[0.236, 0.643\] |
| Diversity-weighted LPI (2023) | 0.415 | 95% CI \[0.308, 0.536\] |
| IUCN Criterion A (amphibians) | 80.0 | CR (A2, % decline) |
| IUCN Criterion B (range) | 348.0 | EN (B1ab+2ab; EOO=348.0 km^2, AOO=24.0 km^2) |
| Regional BII | 0.68 | intactness relative to pristine reference (1.0) |

``` julia
plt_lpi = plot(years, lpi_unw.index; ribbon=(lpi_unw.index .- lpi_unw.lower,
                                             lpi_unw.upper .- lpi_unw.index),
               fillalpha=0.2, color=:steelblue, label="Unweighted LPI (95% CI)",
               xlabel="Year", ylabel="Living Planet Index (2014 = 1.0)",
               title="Living Planet Index trajectory (illustrative regional panel)",
               ylims=(0.0, 1.15))
plot!(plt_lpi, years, lpi_w.index; ribbon=(lpi_w.index .- lpi_w.lower,
                                           lpi_w.upper .- lpi_w.index),
      fillalpha=0.2, color=:firebrick, label="Diversity-weighted LPI (95% CI)")
hline!(plt_lpi, [1.0]; color=:gray50, linestyle=:dot, label="")
png_figure(plt_lpi)
```

![](03_ecology_bef_coexistence_and_indicators_files/figure-commonmark/cell-8-output-1.png)

### Live conservation decision analysis (`DecisionAnalysis.jl`)

Finally, we wrap a 4-species community conservation problem in
`CommunityScenarioProblem` and solve it directly in
`DecisionAnalysis.jl` using `biodiversity_utility` and
`biodiversity_decision_problem`. Every action is compared against the
`status_quo` (`no_intervention`) baseline under parametric uncertainty
in rare-species recovery and restoration effectiveness:

``` julia
base_comm = [35.0 22.0 6.0 3.0;
             28.0 20.0 5.0 2.0;
             12.0 18.0 8.0 4.0]
phylo = parse_newick("((sp1:2.0,sp2:2.0):3.0,(sp3:1.5,sp4:1.5):3.5);")

function management_effect(M, θ, act)
    if act === no_intervention
        return M .* [1.0 1.0 θ.baseline_surv θ.baseline_surv]
    elseif act === :habitat_restore
        return M .* [1.0 1.05 (1.0 + θ.restore_boost) (1.0 + θ.restore_boost)]
    elseif act === :corridor_link
        return M .* [1.05 1.05 (0.85 + 0.7 * θ.corridor_boost) (0.85 + 0.7 * θ.corridor_boost)]
    else
        return M .* [1.20 1.15 0.65 0.55]
    end
end

prob = CommunityScenarioProblem(base_comm,
                                (; baseline_surv=0.6, restore_boost=0.9,
                                 corridor_boost=0.8);
                                action_effect=management_effect, tree=phylo, noise_sd=0.05)

rng = Xoshiro(2026)
n_draws = 120
draws = (; baseline_surv=0.35 .+ 0.45 .* rand(rng, n_draws),
         restore_boost=0.15 .+ 1.40 .* rand(rng, n_draws),
         corridor_boost=0.40 .+ 0.80 .* rand(rng, n_draws))

actions = [:status_quo => no_intervention,
           :habitat_restore => :habitat_restore,
           :corridor_link => :corridor_link,
           :intensive_use => :intensive_use]

# Weighted objective combining Hill diversity (^1D) and phylogenetic diversity (Faith PD)
u_bio = biodiversity_utility(:weighted; weights=(; hill_q1=1.0, faith_pd=0.25))
dp = biodiversity_decision_problem(prob, actions; draws, utility=u_bio,
                                   baseline=:status_quo, seed=2026)

dec_meu = decide(dp, MaxExpectedUtility())
dec_mmr = decide(dp, MinimaxRegret())
evpi_est = evpi(dp, SampleAverage())
gains = expected_gain_over_baseline(dp)

md_table(["action", "expected biodiversity utility", "gain over status_quo", "optimal rule"],
         [[String(a), dec_meu.scores[i], gains[i],
           (a == first_choice(dec_meu) ? "MEU" : "") *
           (a == first_choice(dec_mmr) ? (a == first_choice(dec_meu) ? " + MMR" : "MMR") : "")]
          for (i, a) in enumerate(dec_meu.actions)]; digits=3)
```

| action | expected biodiversity utility | gain over status_quo | optimal rule |
|:---|---:|---:|---:|
| status_quo | 6.153 | 0.0 |  |
| habitat_restore | 6.875 | 0.722 | MEU + MMR |
| corridor_link | 6.691 | 0.538 |  |
| intensive_use | 6.089 | -0.064 |  |

Under the combined Hill + phylogenetic utility, `habitat_restore` is
optimal under Maximum Expected Utility (EVPI = 0.017 ± 0.004 utility
units), quantifying directly how much resolving uncertainty in
`restore_boost` and `corridor_boost` is worth before committing
conservation resources.
