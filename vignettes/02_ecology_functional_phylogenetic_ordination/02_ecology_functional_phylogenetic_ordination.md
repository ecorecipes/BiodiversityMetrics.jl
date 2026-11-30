# Functional diversity, phylogenetic community structure, and multivariate ordination
Simon Frost

- [About this case study](#about-this-case-study)
- [1. Constrained ordination and PERMANOVA on the 1975 Dutch spider
  community](#1-constrained-ordination-and-permanova-on-the-1975-dutch-spider-community)
- [2. Functional diversity (Villéger et al. 2008; Laliberté & Legendre
  2010)](#2-functional-diversity-villéger-et-al-2008-laliberté--legendre-2010)
- [3. Phylogenetic community structure (Faith 1992; Webb et al. 2002;
  Chao et
  al. 2010)](#3-phylogenetic-community-structure-faith-1992-webb-et-al-2002-chao-et-al-2010)
- [4. Spatial diversity mapping from
  `EcologicalDistributionModels.jl`](#4-spatial-diversity-mapping-from-ecologicaldistributionmodelsjl)

## About this case study

Part 1 replicates the classic constrained and unconstrained multivariate
ordination of the 1975 Dutch hunting spider community (van der Aart &
Smeenk-Enserink 1975, *Netherlands Journal of Zoology* 25:1–45; ter
Braak 1986, *Ecology* 67:1167–1179) using Redundancy Analysis
(`fit_rda`), Canonical Correspondence Analysis (`fit_cca`), multi-start
NMDS (`fit_nmds`), Lingoes-corrected PCoA (`fit_pcoa`), and Anderson
(2001) PERMANOVA (`permanova`). Part 2 illustrates multidimensional
functional diversity (Villéger et al. 2008; Laliberté & Legendre 2010;
Chao et al. 2019) and phylogenetic community structure (Faith 1992; Webb
et al. 2002; Chao et al. 2010) on clearly labelled illustrative spider
functional traits and genus-level phylogeny, and demonstrates spatial
diversity mapping from `EcologicalDistributionModels.jl` prediction
surfaces.

``` julia
using BiodiversityMetrics
using EcologicalDistributionModels: EnvironmentalGrid, SpatialPrediction
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Constrained ordination and PERMANOVA on the 1975 Dutch spider community

We load the exact published 28-site $\times$ 12-species spider
abundances and six $\log(x+1)$-transformed dune habitat covariates
(`soil_dry`, `bare_sand`, `fallen_leaves`, `moss`, `herb_layer`,
`reflection`) from van der Aart & Smeenk-Enserink (1975, Tables 1–2):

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

env_names = [:soil_dry, :bare_sand, :fallen_leaves, :moss, :herb_layer, :reflection]
env_raw = [ 9.3  0   0 20  85 49;
           20.1  0   5  2  95  4;
           11.9  0   0 10  99 39;
           13.5  0   0 10 100 19;
           19.4  0   0  0 100  9;
           28.4 10  30 10  30  1;
           23.0  0   0  1 100  9;
           12.8  0  70  2  30  1;
           11.0  0   0 75  25 29;
            8.0 50   0 30  20 39;
            8.2  0   0 60  40 39;
            8.9  0   0 45  55 39;
           32.7  5   5  1  90 29;
           20.9  0   0  5  95  2;
           25.3  0  80  1  20  1;
           19.7  0  99  1   1  0;
           27.0  0  85  1  20  2;
           21.7  0  80  0  20  2;
           17.6  0  90  4   4  0;
           21.4  0  98  1   1  0;
           18.6  0  95  1   5  0;
            2.5 25   0 75   1 49;
            2.3 20   0 55  25 59;
            4.2 25   0 55  20 54;
            5.2 35   0  2  60  9;
            1.7 90   0  5   5 79;
            1.6 10   0 45  30 39;
            1.6 30   0 40  30 39]
env = log1p.(env_raw)

habitats = [:wet, :wet, :wet, :wet, :wet, :wet, :wet, :wood, :moss, :moss, :moss, :moss,
            :wet, :wet, :wood, :wood, :wood, :wood, :wood, :wood, :wood, :sand, :sand,
            :sand, :sand, :sand, :sand, :sand]

rda_fit = fit_rda(spider, env; n_perm=999, seed=1986)
cca_fit = fit_cca(spider, env; n_perm=999, seed=1986)
D_bc = dissimilarity_matrix(spider; metric=:bray_curtis)
pm = permanova(D_bc, habitats; n_perm=999, seed=1986)
nmds_fit = fit_nmds(D_bc; k=2, n_starts=20, seed=1986)
pcoa_ling = fit_pcoa(D_bc; correction=:lingoes)

md_table(["method", "total inertia / SS", "constrained / model", "R2 (adj R2)", "pseudo-F",
          "p-value"],
         [["RDA (6 env covariates)", rda_fit.total_inertia, rda_fit.constrained_inertia,
           "$(fmt(rda_fit.r_squared)) ($(fmt(rda_fit.adj_r_squared)))", rda_fit.pseudo_f,
           rda_fit.p_value],
          ["CCA (6 env covariates)", cca_fit.total_inertia, cca_fit.constrained_inertia,
           fmt(cca_fit.proportion_constrained), cca_fit.pseudo_f, cca_fit.p_value],
          ["PERMANOVA (4 habitats)", pm.ss_total, pm.ss_model, fmt(pm.r_squared),
           pm.pseudo_f, pm.p_value]]; digits=4)
```

| method | total inertia / SS | constrained / model | R2 (adj R2) | pseudo-F | p-value |
|:---|---:|---:|---:|---:|---:|
| RDA (6 env covariates) | 4553.0278 | 3095.2802 | 0.68 (0.588) | 7.4317 | 0.001 |
| CCA (6 env covariates) | 1.923 | 1.2361 | 0.643 | 6.298 | 0.001 |
| PERMANOVA (4 habitats) | 8.1636 | 6.2361 | 0.764 | 25.882 | 0.001 |

All three multivariate tests confirm overwhelming environmental sorting
($p = 0.001$): CCA matches ter Braak (1986) and `vegan::cca` to machine
precision (total inertia $1.9230$, constrained inertia $1.2361$, first
two canonical eigenvalues $\lambda_1 = 0.6362$ and
$\lambda_2 = 0.3144$), while PERMANOVA shows the four dune habitats
explain $76.4\%$ of Bray–Curtis community dissimilarity
($F_{3,24} = 25.882$). Multi-start NMDS converges cleanly with Kruskal
stress-1 = 0.099, and Lingoes correction eliminates all negative
Bray–Curtis PCoA eigenvalues ($c_1 =$ 0.063).

``` julia
hab_order = [:wet, :wood, :moss, :sand]
colours = Dict(:wet => :steelblue, :wood => :forestgreen, :moss => :darkorange,
               :sand => :firebrick)

p_cca = plot(; xlabel="CCA1 (eig = $(fmt(cca_fit.constrained_eigenvalues[1])))",
             ylabel="CCA2 (eig = $(fmt(cca_fit.constrained_eigenvalues[2])))",
             title="CCA of 1975 Dutch spiders", legend=:topright)
for h in hab_order
    idx = findall(==(h), habitats)
    scatter!(p_cca, cca_fit.site_scores_lc[idx, 1], cca_fit.site_scores_lc[idx, 2];
             color=colours[h], markersize=5, label=String(h))
end
# Overlay scaled environmental biplot arrows
for (j, nm) in enumerate(env_names)
    bx = 2.2 * cca_fit.biplot_scores[j, 1]
    by = 2.2 * cca_fit.biplot_scores[j, 2]
    plot!(p_cca, [0.0, bx], [0.0, by]; color=:gray30, arrow=true, linewidth=1.2, label="")
    annotate!(p_cca, 1.12 * bx, 1.12 * by, text(String(nm), 7, :gray20))
end

p_nmds = plot(; xlabel="NMDS1", ylabel="NMDS2",
              title="NMDS (Bray-Curtis, stress = $(fmt(nmds_fit.stress)))",
              legend=:topright)
for h in hab_order
    idx = findall(==(h), habitats)
    scatter!(p_nmds, nmds_fit.coordinates[idx, 1], nmds_fit.coordinates[idx, 2];
             color=colours[h], markersize=5, label=String(h))
end
png_figure(plot(p_cca, p_nmds; layout=(1, 2), size=(840, 380)))
```

![](02_ecology_functional_phylogenetic_ordination_files/figure-commonmark/cell-4-output-1.png)

## 2. Functional diversity (Villéger et al. 2008; Laliberté & Legendre 2010)

To demonstrate multidimensional functional diversity (`FRic`, `FEve`,
`FDiv`, `FDis`, `rao_q`, and `functional_hill_number`) on the same 12
spider species, we construct an **illustrative** 3-trait table
reflecting body length (mm), relative leg length index (cursoriality),
and thermal/desiccation tolerance (standardised to zero mean and unit
SD):

``` julia
# Illustrative 12 x 3 functional traits: [body_length_mm, cursoriality, xerophily]
spider_traits = [9.5 0.65 0.70;   # Alopacce
                 7.8 0.60 0.55;   # Alopcune
                 11.0 0.72 0.90;  # Alopfabr
                 8.5 0.45 0.15;   # Arctlute
                 7.5 0.50 0.95;   # Arctperi
                 4.5 0.55 0.25;   # Auloalbi
                 5.8 0.80 0.35;   # Pardlugu
                 6.0 0.78 0.75;   # Pardmont
                 5.4 0.75 0.30;   # Pardnigr
                 5.2 0.74 0.20;   # Pardpull
                 10.5 0.40 0.30;  # Trocterr
                 5.5 0.62 0.40]   # Zoraspin

hab_comm = vcat([sum(spider[habitats .== h, :]; dims=1) for h in hab_order]...)
fd_hab = functional_diversity(hab_comm, spider_traits; stand=true, labels=hab_order,
                              rao_convention=:linear)

md_table(["habitat", "S", "FRic (3D hull)", "FEve", "FDiv", "FDis", "Rao Q", "CWM xerophily"],
         [[String(fd_hab.labels[i]), fd_hab.richness[i], fd_hab.fric[i], fd_hab.feve[i],
           fd_hab.fdiv[i], fd_hab.fdis[i], fd_hab.rao_q[i], fd_hab.cwm[i, 3]]
          for i in eachindex(hab_order)]; digits=3)
```

| habitat |   S | FRic (3D hull) |  FEve |  FDiv |  FDis | Rao Q | CWM xerophily |
|:--------|----:|---------------:|------:|------:|------:|------:|--------------:|
| wet     |  11 |          3.801 | 0.556 | 0.866 | 1.621 | 1.939 |         0.334 |
| wood    |   8 |           1.95 | 0.662 | 0.916 | 1.713 | 1.853 |         0.336 |
| moss    |   8 |          3.086 | 0.549 | 0.865 | 0.904 | 1.026 |         0.688 |
| sand    |  10 |          7.049 | 0.655 | 0.859 | 1.136 |  1.58 |         0.751 |

Community-weighted mean xerophily tracks the dune microclimate cleanly
from `wet` ($0.334$) and `wood` ($0.336$) up to `moss` ($0.688$) and
open `sand` ($0.751$), while `sand` dunes enclose the largest 3D
functional convex-hull volume (`FRic = 7.049`) because they combine
small cursorial species with large open-dune xerophiles (*Alopecosa
fabrilis* and *Arctosa perita*).

## 3. Phylogenetic community structure (Faith 1992; Webb et al. 2002; Chao et al. 2010)

Using an **illustrative** ultrametric genus-level phylogeny separating
Miturgidae (*Zora spinimana*) from the five Lycosidae genera
(*Alopecosa*, *Arctosa*, *Aulonia*, *Pardosa*, *Trochosa*), we compute
Faith’s PD, phylogenetic Hill numbers ${}^q \mathrm{PD}$, and null-model
standardised effect sizes (`ses_mpd`, `ses_mntd`, 499 seeded
permutations):

``` julia
# Miturgidae (Zoraspin) as outgroup to the five Lycosidae genera (root depth 18.0)
spider_nwk = "(((((Alopacce:2.0,Alopcune:2.0):1.0,Alopfabr:3.0):5.0," *
             "(Arctlute:2.5,Arctperi:2.5):5.5):4.0," *
             "(((Pardlugu:1.5,Pardmont:1.5):1.0,(Pardnigr:1.2,Pardpull:1.2):1.3):4.5," *
             "(Auloalbi:5.0,Trocterr:5.0):2.0):5.0):6.0,Zoraspin:18.0);"
tree = parse_newick(spider_nwk)

pds = faith_pd(hab_comm, tree; species=species)
pd_q1 = phylogenetic_hill_number(hab_comm, tree, 1.0; species=species)
pd_q2 = phylogenetic_hill_number(hab_comm, tree, 2.0; species=species)
s_mpd = ses_mpd(hab_comm, tree; species=species, null_model=:taxa_labels, n_runs=499,
                seed=42, labels=hab_order)
s_mntd = ses_mntd(hab_comm, tree; species=species, null_model=:taxa_labels, n_runs=499,
                  seed=42, labels=hab_order)

md_table(["habitat", "Faith PD (^0PD)", "^1PD", "^2PD", "NRI (-z_MPD)", "p (MPD)",
          "NTI (-z_MNTD)"],
         [[String(hab_order[i]), pds[i], pd_q1[i], pd_q2[i], s_mpd.index_values[i],
           s_mpd.p_value[i], s_mntd.index_values[i]] for i in eachindex(hab_order)];
         digits=3)
```

| habitat | Faith PD (^0PD) |   ^1PD |   ^2PD | NRI (-z_MPD) | p (MPD) | NTI (-z_MNTD) |
|:--------|----------------:|-------:|-------:|-------------:|--------:|--------------:|
| wet     |            78.2 | 38.837 | 29.075 |        0.065 |    0.24 |        -0.982 |
| wood    |            65.2 | 33.122 |  26.36 |        0.609 |   0.368 |        -0.925 |
| moss    |            50.7 | 27.573 | 23.378 |        1.569 |   0.074 |         1.647 |
| sand    |            77.0 |  37.99 | 28.832 |       -0.569 |    0.61 |        -1.035 |

## 4. Spatial diversity mapping from `EcologicalDistributionModels.jl`

Finally, loading `EcologicalDistributionModels` activates
`BiodiversityMetricsEDMExt`, allowing us to stack single-species
`SpatialPrediction` surfaces directly into a spatial Hill-number map
(`community_diversity_map`) and spatial Baselga beta-diversity summary
(`beta_diversity_from_sdm`) over an illustrative coastal
moisture-and-sand gradient:

``` julia
xs = collect(range(0.0, 10.0; length=12))
ys = collect(range(0.0, 10.0; length=12))
moisture = [exp(-0.25 * x) for _ in ys, x in xs]
canopy = [exp(-0.2 * (y - 5.0)^2) for y in ys, _ in xs]
grid = EnvironmentalGrid(xs, ys, (; moisture, canopy))

# Illustrative habitat-suitability surfaces for 4 contrasting dune guilds
preds = [SpatialPrediction(grid, clamp.(0.85 .* moisture, 0.02, 0.98)),
         SpatialPrediction(grid, clamp.(0.90 .* (1.0 .- moisture), 0.02, 0.98)),
         SpatialPrediction(grid, clamp.(0.85 .* canopy, 0.02, 0.98)),
         SpatialPrediction(grid, clamp.(0.55 .* (1.0 .- canopy) .+ 0.25 .* moisture, 0.02, 0.98))]

dmap = community_diversity_map(preds; q=1.0)
bsdm = beta_diversity_from_sdm(preds; family=:sorensen, threshold=0.5, sample_cells=40,
                               seed=11)

p_map = heatmap(xs, ys, dmap.alpha_map; xlabel="Distance inland (km)",
                ylabel="Alongshore (km)", color=:viridis,
                title="SDM spatial ^1D (alpha=$(fmt(dmap.mean_alpha)), beta=$(fmt(dmap.beta)), gamma=$(fmt(dmap.gamma)))")
png_figure(p_map)
```

![](02_ecology_functional_phylogenetic_ordination_files/figure-commonmark/cell-7-output-1.png)

The stacked SDM landscape satisfies Jost’s exact multiplicative
partition ($\gamma = \alpha \times \beta =$ 3.858) and decomposes
thresholded spatial incidence dissimilarity into turnover
$\beta_{\text{SIM}} =$ 0.892 plus nestedness $\beta_{\text{SNE}} =$
0.016.
