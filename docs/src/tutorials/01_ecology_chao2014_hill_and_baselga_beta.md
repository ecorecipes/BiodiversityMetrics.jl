# Hill-number rarefaction, sample coverage, and Baselga beta-diversity partitioning
Simon Frost

- [About this case study](#about-this-case-study)
- [1. The 1975 Dutch hunting spider
  community](#1-the-1975-dutch-hunting-spider-community)
- [2. Chao et al. (2014) rarefaction, extrapolation, and coverage
  standardisation](#2-chao-et-al-2014-rarefaction-extrapolation-and-coverage-standardisation)
  - [Coverage-deficit fidelity certificates
    (`ResilienceCore.jl`)](#coverage-deficit-fidelity-certificates-resiliencecorejl)
- [3. Jost (2007) multiplicative partitioning and Baselga (2010, 2013)
  beta
  diversity](#3-jost-2007-multiplicative-partitioning-and-baselga-2010-2013-beta-diversity)

## About this case study

Part 1 demonstrates the unified Hill-number rarefaction, extrapolation,
and sample-coverage standardisation framework of Chao et al. (2014,
*Ecological Monographs* 84:45–67) on the classic 1975 Dutch coastal-dune
hunting spider dataset published by van der Aart & Smeenk-Enserink
(1975, *Netherlands Journal of Zoology* 25:1–45, Table 1; 28
pitfall-trap sites, 12 lycosid and miturgid species, $3{,}337$
individuals across four dune habitats). Part 2 partitions beta diversity
across the same 28 sites using both Jost (2007, *Ecology* 88:2427–2439)
multiplicative $\alpha$–$\beta$–$\gamma$ Hill numbers and Baselga (2010,
*Global Ecology and Biogeography* 19:134–143; 2013, *Methods in Ecology
and Evolution* 4:552–557) turnover versus nestedness and
abundance-gradient decompositions, and exports the sample-coverage
deficit as a `ResilienceCore.CoarseningBound` provenance certificate.

``` julia
using BiodiversityMetrics
using Plots
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. The 1975 Dutch hunting spider community

We transcribe the exact 28-site $\times$ 12-species pitfall-trap
abundance table from van der Aart & Smeenk-Enserink (1975, Table 1) and
group sites into the four dune habitat zones identified by the authors
(wet/grassy depressions, wooded fallen-leaf stands, moss-dominated open
dunes, and bare-sand dunes):

``` julia
species = [:Alopacce, :Alopcune, :Alopfabr, :Arctlute, :Arctperi, :Auloalbi,
           :Pardlugu, :Pardmont, :Pardnigr, :Pardpull, :Trocterr, :Zoraspin]

spider = [25 10  0  0  0  4  0 60  12  45  57  4;
           0  2  0  0  0 30  1  1  15  37  65  9;
          15 20  2  2  0  9  1 29  18  45  66  1;
           2  6  0  1  0 24  1  7  29  94  86 25;
           1 20  0  2  0  9  1  2 135  76  91 17;
           0  6  0  6  0  6  0 11  27  24  63 34;
           2  7  0 12  0 16  1 30  89 105 118 16;
           0 11  0  0  0  7 55  2   2   1  30  3;
           1  1  0  0  0  0  0 26   1   1   2  0;
           3  0  1  0  0  0  0 22   0   0   1  0;
          15  1  2  0  0  1  0 95   0   1   4  0;
          16 13  0  0  0  0  0 96   1   8  13  0;
           3 43  1  2  0 18  1 24  53  72  97 22;
           0  2  0  1  0  4  3 14  15  72  94 32;
           0  0  0  0  0  0  6  0   0   0  25  3;
           0  3  0  0  0  0  6  0   2   0  28  4;
           0  0  0  0  0  0  2  0   0   0  23  2;
           0  1  0  0  0  0  5  0   0   0  25  0;
           0  1  0  0  0  0 12  0   1   0  22  3;
           0  2  0  0  0  0 13  0   0   0  22  2;
           0  1  0  0  0  0 16  1   0   1  18  2;
           7  0 16  0  4  0  0  2   0   0   1  0;
          17  0 15  0  7  0  2  6   0   0   1  0;
          11  0 20  0  5  0  0  3   0   0   0  0;
           9  1  9  0  0  2  1 11   6   0  16  6;
           3  0  6  0 18  0  0  0   0   0   1  0;
          29  0 11  0  4  0  0  1   0   0   0  0;
          15  0 14  0  1  0  0  6   0   0   2  0]

habitats = [:wet, :wet, :wet, :wet, :wet, :wet, :wet, :wood, :moss, :moss, :moss, :moss,
            :wet, :wet, :wood, :wood, :wood, :wood, :wood, :wood, :wood, :sand, :sand,
            :sand, :sand, :sand, :sand, :sand]

hab_order = [:wet, :wood, :moss, :sand]
hab_counts = Dict(h => vec(sum(spider[habitats .== h, :]; dims=1)) for h in hab_order)

summary_rows = map(hab_order) do h
    c = hab_counts[h]
    c1 = chao1(c)
    return Any[String(h), count(==(h), habitats), sum(c), c1.observed, c1.estimate,
               sample_coverage(c), hill_number(c, 1.0), hill_number(c, 2.0)]
end
md_table(["habitat", "sites", "n", "S_obs", "Chao1", "SC(n)", "q=1 (^1D)", "q=2 (^2D)"],
         summary_rows; digits=3)
```

| habitat | sites |    n | S_obs |  Chao1 | SC(n) | q=1 (^1D) | q=2 (^2D) |
|:--------|------:|-----:|------:|-------:|------:|----------:|----------:|
| wet     |     9 | 2360 |    11 |   11.0 |   1.0 |     6.301 |     5.014 |
| wood    |     8 |  363 |     8 |    8.0 |   1.0 |     3.361 |     2.569 |
| moss    |     4 |  325 |     8 |  8.498 | 0.997 |     2.662 |     1.788 |
| sand    |     7 |  289 |    10 | 10.498 | 0.997 |     5.374 |     4.294 |

Notice the massive imbalance in sampling effort across habitats: `wet`
depressions yield $2{,}360$ individuals whereas `sand`, `moss`, and
`wood` yield $289$–$363$ individuals. Observed richness (`S_obs`) and
raw diversity cannot be compared fairly without either sample-size or
sample-coverage standardisation (Chao & Jost 2012; Chao et al. 2014).

## 2. Chao et al. (2014) rarefaction, extrapolation, and coverage standardisation

We compute exact analytical rarefaction and extrapolation curves
(`n_boot = 60` seeded bootstrap replicates) for each habitat across
$q \in \{0, 1, 2\}$, then compare all four habitats at a common sample
coverage of $C^* = 0.985$:

``` julia
size_grid = Float64[10, 25, 50, 100, 150, 250, 350, 500]
re_by_hab = Dict(h => rarefaction_extrapolation(hab_counts[h]; sizes=size_grid,
                                                qs=[0.0, 1.0, 2.0], n_boot=60, seed=2014)
                 for h in hab_order)

cov_rows = map(hab_order) do h
    cs = coverage_standardized_diversity(hab_counts[h], 0.985; qs=[0.0, 1.0, 2.0])
    return Any[String(h), cs.method, cs.effective_size, cs.diversity[1], cs.diversity[2],
               cs.diversity[3]]
end
md_table(["habitat", "method at C*=0.985", "m*", "^0D(0.985)", "^1D(0.985)", "^2D(0.985)"],
         cov_rows; digits=3)
```

| habitat | method at C\*=0.985 |     m\* | ^0D(0.985) | ^1D(0.985) | ^2D(0.985) |
|:--------|--------------------:|--------:|-----------:|-----------:|-----------:|
| wet     |       `rarefaction` |  78.546 |      8.714 |      5.929 |      4.778 |
| wood    |       `rarefaction` | 100.313 |      6.798 |      3.266 |      2.541 |
| moss    |       `rarefaction` |  86.631 |      6.283 |      2.577 |      1.776 |
| sand    |       `rarefaction` | 112.124 |      8.685 |      5.226 |      4.218 |

Even after standardising every habitat to $98.5\%$ sample coverage,
`wet` depressions maintain the highest effective Shannon diversity
(${}^1 D = 5.929$) and `moss` dunes the lowest (${}^1 D = 2.577$),
reflecting strong dominance by *Pardosa monticola* on moss-covered open
dunes.

``` julia
p1 = plot(; xlabel="Sample size (individuals, m)", ylabel="Effective species (^1D)",
          title="Chao et al. (2014) size-based R/E (q = 1)", legend=:bottomright)
p2 = plot(; xlabel="Sample coverage C(m)", ylabel="Effective species (^1D)",
          title="Coverage-based R/E (q = 1)", xlims=(0.80, 1.005), legend=:topleft)
colours = [:steelblue, :forestgreen, :darkorange, :firebrick]
for (col, h) in zip(colours, hab_order)
    r = re_by_hab[h]
    interp = r.sizes .<= r.observed_n
    extrap = r.sizes .>= r.observed_n
    plot!(p1, r.sizes[interp], r.diversity[interp, 2]; color=col, linestyle=:solid,
          label=String(h))
    plot!(p1, r.sizes[extrap], r.diversity[extrap, 2]; color=col, linestyle=:dash, label="")
    scatter!(p1, [Float64(r.observed_n)], [hill_number(hab_counts[h], 1.0)]; color=col,
             markersize=4, label="")
    plot!(p2, r.coverage[interp], r.diversity[interp, 2]; color=col, linestyle=:solid,
          label=String(h))
    plot!(p2, r.coverage[extrap], r.diversity[extrap, 2]; color=col, linestyle=:dash,
          label="")
end
vline!(p2, [0.985]; color=:gray40, linestyle=:dot, label="C* = 0.985")
png_figure(plot(p1, p2; layout=(1, 2), size=(820, 360)))
```

![](01_ecology_chao2014_hill_and_baselga_beta_files/figure-commonmark/cell-5-output-1.png)

### Coverage-deficit fidelity certificates (`ResilienceCore.jl`)

Because undetected species carry total-variation mass $1 - \hat{C}(n)$,
loading `ResilienceCore` lets `coarsening_bound` emit a
`CoarseningBound` TV fidelity certificate and an auditable `ModelLedger`
directly from any `RarefactionExtrapolationResult`:

``` julia
cb_sand = coarsening_bound(re_by_hab[:sand]; fine_model=:sand_dune_assemblage,
                           coarse_model=:sand_pitfall_sample)
led_sand = derivation_ledger(re_by_hab[:sand]; model_name=:sand_re_2014)
md_table(["habitat", "observed n", "SC(n)", "TV coverage deficit (1 - SC)", "ledger events"],
         [[String(h), re_by_hab[h].observed_n, re_by_hab[h].observed_coverage,
           coarsening_bound(re_by_hab[h]).error_bound,
           length(derivation_ledger(re_by_hab[h]).events)] for h in hab_order]; digits=4)
```

| habitat | observed n |  SC(n) | TV coverage deficit (1 - SC) | ledger events |
|:--------|-----------:|-------:|-----------------------------:|--------------:|
| wet     |       2360 |    1.0 |                          0.0 |             2 |
| wood    |        363 |    1.0 |                          0.0 |             2 |
| moss    |        325 | 0.9969 |                       0.0031 |             2 |
| sand    |        289 | 0.9966 |                       0.0034 |             2 |

## 3. Jost (2007) multiplicative partitioning and Baselga (2010, 2013) beta diversity

Across all 28 sites, Jost (2007) multiplicative partitioning satisfies
${}^q D_\gamma = {}^q D_\alpha \times {}^q D_\beta$ identically for both
equal site weights and abundance weights:

``` julia
jost_rows = Any[]
for q in (0.0, 1.0, 2.0), w in (:equal, :abundance)
    abg = alpha_beta_gamma(spider, q; weights=w)
    push!(jost_rows,
          Any[q, String(w), abg.alpha, abg.beta, abg.gamma,
              abs(abg.alpha * abg.beta - abg.gamma)])
end
md_table(["q", "weights", "alpha", "beta", "gamma", "abs(alpha*beta - gamma)"], jost_rows;
         digits=4)
```

| q   |   weights |  alpha |   beta |  gamma | abs(alpha\*beta - gamma) |
|:----|----------:|-------:|-------:|-------:|-------------------------:|
| 0.0 |     equal |    6.5 | 1.8462 |   12.0 |                      0.0 |
| 0.0 | abundance |    6.5 | 1.8462 |   12.0 |                      0.0 |
| 1.0 |     equal | 3.4984 | 2.4149 | 8.4482 |                      0.0 |
| 1.0 | abundance | 4.5632 | 1.7681 |  8.068 |                      0.0 |
| 2.0 |     equal | 2.5504 | 2.5487 | 6.5002 |                      0.0 |
| 2.0 | abundance | 3.9995 | 1.5642 | 6.2562 |                      0.0 |

Finally, we partition beta diversity into species turnover versus
nestedness (Sørensen and Jaccard incidence families, Baselga 2010/2012)
and balanced abundance variation versus abundance gradient (Bray–Curtis
abundance family, Baselga 2013/2017) across the full landscape and
within each habitat:

``` julia
bm_all = [baselga_multisite(spider; family=f) for f in (:sorensen, :jaccard, :bray_curtis)]
md_table(["family (28 sites)", "total beta", "turnover / balanced", "nestedness / gradient",
          "turnover share (%)"],
         [[String(r.family), r.total, r.turnover, r.nestedness,
           100.0 * r.turnover / r.total] for r in bm_all]; digits=3)
```

| family (28 sites) | total beta | turnover / balanced | nestedness / gradient | turnover share (%) |
|:---|---:|---:|---:|---:|
| sorensen | 0.853 | 0.717 | 0.137 | 83.973 |
| jaccard | 0.921 | 0.835 | 0.086 | 90.664 |
| bray_curtis | 0.924 | 0.785 | 0.14 | 84.901 |

Comparing within-habitat multi-site Sørensen beta partitioning reveals a
striking ecological contrast between dune habitats:

``` julia
hab_bm = [baselga_multisite(spider[habitats .== h, :]; family=:sorensen) for h in hab_order]
turns = [r.turnover for r in hab_bm]
nests = [r.nestedness for r in hab_bm]

plt_b = bar(1:4, turns; bar_width=0.55, color=:steelblue,
            label="Turnover (beta_SIM)", xticks=(1:4, String.(hab_order)),
            ylabel="Multi-site Sørensen beta",
            title="Within-habitat Baselga (2010) partitioning", ylims=(0.0, 0.75))
bar!(plt_b, 1:4, turns .+ nests; fillrange=turns, bar_width=0.55, color=:darkorange,
     label="Nestedness (beta_SNE)")
png_figure(plt_b)
```

![](01_ecology_chao2014_hill_and_baselga_beta_files/figure-commonmark/cell-9-output-1.png)

Across the entire dune landscape, 84% of multi-site Sørensen
dissimilarity is pure species turnover ($\beta_{\text{SIM}} =$ 0.717
vs. $\beta_{\text{SNE}} =$ 0.137), because open-sand specialists
(*Arctosa perita*, *Alopecosa fabrilis*) and woodland specialists
(*Pardosa lugubris*) almost never co-occur. Inside individual habitats,
nestedness accounts for a much larger share of total dissimilarity as
rarer species drop out from poorer pitfall stations—dominating `wet`
(82.2%) and `wood` (77.1%) and forming a slight majority in `sand`
(55.1%), whereas `moss` retains a modest turnover majority (58.2%
turnover vs. 41.8% nestedness).
