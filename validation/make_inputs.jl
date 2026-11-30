# Deterministic shared validation inputs for BiodiversityMetrics.jl cross-language tests.
# Writes test/fixtures/validation/shared_inputs.json using seeded Random.Xoshiro draws plus
# the classic published 1975 Dutch hunting spider community table (van der Aart &
# Smeenk-Enserink 1975, Netherlands Journal of Zoology 25:1-45, Tables 1-2).

using JSON: JSON
using Random: Xoshiro

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT_PATH = joinpath(ROOT, "test", "fixtures", "validation", "shared_inputs.json")

# Classic published 28 x 12 hunting spider pitfall-trap community (van der Aart &
# Smeenk-Enserink 1975, Netherlands Journal of Zoology 25:1-45, Table 1)
const SPIDER_SPECIES = ["Alopacce", "Alopcune", "Alopfabr", "Arctlute", "Arctperi",
                        "Auloalbi", "Pardlugu", "Pardmont", "Pardnigr", "Pardpull",
                        "Trocterr", "Zoraspin"]

const SPIDER_ABUND = [25 10 0 0 0 4 0 60 12 45 57 4;
                      0 2 0 0 0 30 1 1 15 37 65 9;
                      15 20 2 2 0 9 1 29 18 45 66 1;
                      2 6 0 1 0 24 1 7 29 94 86 25;
                      1 20 0 2 0 9 1 2 135 76 91 17;
                      0 6 0 6 0 6 0 11 27 24 63 34;
                      2 7 0 12 0 16 1 30 89 105 118 16;
                      0 11 0 0 0 7 55 2 2 1 30 3;
                      1 1 0 0 0 0 0 26 1 1 2 0;
                      3 0 1 0 0 0 0 22 0 0 1 0;
                      15 1 2 0 0 1 0 95 0 1 4 0;
                      16 13 0 0 0 0 0 96 1 8 13 0;
                      3 43 1 2 0 18 1 24 53 72 97 22;
                      0 2 0 1 0 4 3 14 15 72 94 32;
                      0 0 0 0 0 0 6 0 0 0 25 3;
                      0 3 0 0 0 0 6 0 2 0 28 4;
                      0 0 0 0 0 0 2 0 0 0 23 2;
                      0 1 0 0 0 0 5 0 0 0 25 0;
                      0 1 0 0 0 0 12 0 1 0 22 3;
                      0 2 0 0 0 0 13 0 0 0 22 2;
                      0 1 0 0 0 0 16 1 0 1 18 2;
                      7 0 16 0 4 0 0 2 0 0 1 0;
                      17 0 15 0 7 0 2 6 0 0 1 0;
                      11 0 20 0 5 0 0 3 0 0 0 0;
                      9 1 9 0 0 2 1 11 6 0 16 6;
                      3 0 6 0 18 0 0 0 0 0 1 0;
                      29 0 11 0 4 0 0 1 0 0 0 0;
                      15 0 14 0 1 0 0 6 0 0 2 0]

# Original environmental covariates (Table 2, log1p-transformed as in Ter Braak 1986)
const SPIDER_ENV_NAMES = ["soil_dry", "bare_sand", "fallen_leaves", "moss", "herb_layer",
                          "reflection"]
const SPIDER_ENV_RAW = [9.3 0 0 20 85 49;
                        20.1 0 5 2 95 4;
                        11.9 0 0 10 99 39;
                        13.5 0 0 10 100 19;
                        19.4 0 0 0 100 9;
                        28.4 10 30 10 30 1;
                        23.0 0 0 1 100 9;
                        12.8 0 70 2 30 1;
                        11.0 0 0 75 25 29;
                        8.0 50 0 30 20 39;
                        8.2 0 0 60 40 39;
                        8.9 0 0 45 55 39;
                        32.7 5 5 1 90 29;
                        20.9 0 0 5 95 2;
                        25.3 0 80 1 20 1;
                        19.7 0 99 1 1 0;
                        27.0 0 85 1 20 2;
                        21.7 0 80 0 20 2;
                        17.6 0 90 4 4 0;
                        21.4 0 98 1 1 0;
                        18.6 0 95 1 5 0;
                        2.5 25 0 75 1 49;
                        2.3 20 0 55 25 59;
                        4.2 25 0 55 20 54;
                        5.2 35 0 2 60 9;
                        1.7 90 0 5 5 79;
                        1.6 10 0 45 30 39;
                        1.6 30 0 40 30 39]
const SPIDER_ENV = log1p.(SPIDER_ENV_RAW)

const SPIDER_HABITATS = ["wet", "wet", "wet", "wet", "wet", "wet", "wet", "wood", "moss",
                         "moss", "moss", "moss", "wet", "wet", "wood", "wood", "wood",
                         "wood", "wood", "wood", "wood", "sand", "sand", "sand", "sand",
                         "sand", "sand", "sand"]

function mat_to_rows(M::AbstractMatrix)
    return [collect(M[i, :]) for i in axes(M, 1)]
end

function build_inputs()
    # 1. Abundance count vector with singletons & doubletons (Chao1, SC, iNEXT, vegan::rarefy)
    abund_vec = [48, 31, 19, 14, 11, 8, 6, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0]

    # 2. 8 sites x 10 species community + 8 x 3 env covariates (beta, RDA, CCA, PERMANOVA, FD, phylo)
    comm8 = [24 18 10 6 2 0 1 0 3 0;
             19 14 12 4 3 1 0 0 2 0;
             15 11 8 9 5 2 1 0 0 0;
             8 6 14 12 7 4 2 1 0 0;
             2 4 6 15 11 9 5 3 1 0;
             0 1 3 10 14 12 8 6 2 1;
             0 0 2 5 9 16 14 11 4 3;
             0 0 0 2 6 11 18 15 9 7]
    rng = Xoshiro(20261101)
    env8 = hcat(collect(range(-1.5, 1.5; length=8)),
                round.(randn(rng, 8); digits=4),
                round.(cos.(range(0.0, pi; length=8)) .+ 0.2 .* randn(rng, 8); digits=4))
    groups8 = ["A", "A", "A", "A", "B", "B", "B", "B"]

    # 3. 10 species x 3D & 4D continuous traits (exact convex hull FRic, FEve, FDiv, FDis, RaoQ)
    rng_t = Xoshiro(20261102)
    traits3d = round.(randn(rng_t, 10, 3) .* [1.2 0.8 1.5] .+ [2.0 -1.0 0.5]; digits=4)
    traits4d = round.(randn(rng_t, 10, 4) .* [1.0 1.4 0.7 1.1] .+ [0.5 0.0 -0.5 1.0];
                      digits=4)
    # 3 sites with >= 6 species each for both 3D and 4D FRic testing
    fd_comm = [24 18 10 6 2 1 3 0 5 2;
               10 2 15 8 12 9 0 7 4 6;
               0 9 4 14 7 16 11 13 8 1]

    # 4. Mixed trait table with continuous, binary, categorical, ordinal + missing (Gower)
    mixed_traits = Dict("cont1" => Any[1.2, 2.5, 3.8, nothing, 5.0, 2.1, 4.4, 3.0],
                        "cont2" => Any[10.0, 15.0, nothing, 20.0, 25.0, 12.0, 18.0, 22.0],
                        "bin1" => Any[1, 0, 1, 1, 0, 0, 1, nothing],
                        "cat1" => Any["herb", "shrub", "tree", "herb", "tree", "shrub",
                                      nothing, "herb"],
                        "ord1" => Any[1, 2, 2, 3, 4, 1, 3, 2])

    # 5. Ultrametric 10-tip phylogenetic tree + non-ultrametric 6-tip tree
    phylo_newick = "((((sp1:1.5,sp2:1.5):2.0,sp3:3.5):2.5,(sp4:2.0,sp5:2.0):4.0):4.0," *
                   "(((sp6:1.0,sp7:1.0):3.0,(sp8:2.5,sp9:2.5):1.5):3.0,sp10:7.0):3.0);"
    phylo_nonultra = "((sp1:1.2,sp2:2.8):1.5,((sp3:0.9,sp4:2.1):1.1,(sp5:3.0,sp6:1.4):0.8):2.0);"
    phylo_comm6 = [12 8 0 5 2 0;
                   0 4 11 7 0 9;
                   6 3 2 0 14 5]

    # 6. Leinster-Cobbold & Jost unequal weights
    lc_abund = [35.0, 20.0, 15.0, 10.0, 8.0, 5.0, 4.0, 3.0]
    lc_dist = [0.0 0.2 0.8 1.5 1.6 2.1 2.5 3.0;
               0.2 0.0 0.7 1.4 1.5 2.0 2.4 2.9;
               0.8 0.7 0.0 0.9 1.1 1.6 2.0 2.5;
               1.5 1.4 0.9 0.0 0.3 1.0 1.5 2.0;
               1.6 1.5 1.1 0.3 0.0 0.9 1.4 1.9;
               2.1 2.0 1.6 1.0 0.9 0.0 0.6 1.1;
               2.5 2.4 2.0 1.5 1.4 0.6 0.0 0.5;
               3.0 2.9 2.5 2.0 1.9 1.1 0.5 0.0]
    jost_weights = [0.10, 0.25, 0.15, 0.05, 0.20, 0.10, 0.10, 0.05]

    # 7. Loreau & Hector (2001) BEF cases
    lh_mono = [220.0, 480.0, 150.0, 360.0, 290.0]
    lh_mix_comp = [72.0, 130.0, 60.0, 110.0, 95.0]    # strong complementarity
    lh_mix_sel = [20.0, 290.0, 12.0, 95.0, 38.0]      # strong positive selection
    lh_props = [0.15, 0.30, 0.10, 0.25, 0.20]

    # 8. Chesson (2000) / Godoy & Levine (2014) MCT cases
    mct_cases = [Dict("name" => "bh_coexist", "model" => "beverton_holt",
                      "growth" => [8.0, 6.5], "alpha" => [[0.08, 0.02], [0.03, 0.09]],
                      "germination" => [0.7, 0.6], "seed_survival" => [0.4, 0.5]),
                 Dict("name" => "bh_priority", "model" => "beverton_holt",
                      "growth" => [5.0, 5.2], "alpha" => [[0.05, 0.10], [0.11, 0.05]],
                      "germination" => [1.0, 1.0], "seed_survival" => [0.0, 0.0]),
                 Dict("name" => "bh_sp1_wins", "model" => "beverton_holt",
                      "growth" => [12.0, 3.0], "alpha" => [[0.05, 0.03], [0.04, 0.06]],
                      "germination" => [1.0, 1.0], "seed_survival" => [0.0, 0.0]),
                 Dict("name" => "lv_coexist", "model" => "lotka_volterra",
                      "growth" => [1.2, 0.9], "alpha" => [[0.04, 0.012], [0.015, 0.035]]),
                 Dict("name" => "lv_sp2_wins", "model" => "lotka_volterra",
                      "growth" => [0.6, 1.8], "alpha" => [[0.05, 0.04], [0.02, 0.03]])]

    # 9. Living Planet Index series (10 populations x 8 years, with internal gap & zero)
    lpi_years = collect(2015:2022)
    lpi_series = Any[[100.0, 95.0, 90.0, 82.0, 78.0, 75.0, 70.0, 68.0],
                     [200.0, 180.0, nothing, 140.0, 130.0, 125.0, 120.0, 110.0],
                     [50.0, 52.0, 55.0, 58.0, 60.0, 62.0, 65.0, 66.0],
                     [80.0, 70.0, 60.0, 50.0, 45.0, 40.0, 35.0, 30.0],
                     [120.0, 115.0, 110.0, nothing, nothing, 90.0, 85.0, 80.0],
                     [40.0, 30.0, 20.0, 10.0, 0.0, 5.0, 8.0, 10.0],
                     [300.0, 310.0, 295.0, 280.0, 270.0, 260.0, 250.0, 240.0],
                     [nothing, 60.0, 58.0, 55.0, 52.0, 48.0, 45.0, 42.0],
                     [90.0, 88.0, 85.0, 80.0, 79.0, 77.0, nothing, 72.0],
                     [150.0, 160.0, 170.0, 165.0, 160.0, 155.0, 150.0, 148.0]]
    lpi_groups = ["birds", "birds", "birds", "birds", "mammals", "mammals", "mammals",
                  "amphibians", "amphibians", "amphibians"]
    lpi_group_weights = Dict("birds" => 0.45, "mammals" => 0.35, "amphibians" => 0.20)

    # 10. IUCN & BII inputs
    eoo_coords = [0.0 0.0; 12.0 0.0; 15.0 8.0; 6.0 14.0; -2.0 7.0; 5.0 5.0; 8.0 4.0]
    bii_impacts = [1.0 0.85 0.55 0.25 0.10;
                   1.0 0.90 0.65 0.35 0.15;
                   1.0 0.75 0.40 0.20 0.05;
                   1.0 0.95 0.70 0.45 0.20]
    bii_areas = [400.0, 300.0, 200.0, 150.0, 50.0]
    bii_richness = [120.0, 85.0, 40.0, 250.0]

    payload = Dict("provenance" => Dict("generator" => "validation/make_inputs.jl",
                                        "seeds" => [20261101, 20261102],
                                        "published_source" => "van der Aart & Smeenk-Enserink (1975), Netherlands Journal of Zoology 25:1-45"),
                   "abundance_vector" => abund_vec,
                   "rarefaction_sizes" => [10, 25, 50, 100, 161, 220, 300],
                   "coverage_targets" => [0.85, 0.92, 0.96, 0.985],
                   "community_8x10" => mat_to_rows(comm8),
                   "env_8x3" => mat_to_rows(env8),
                   "groups_8" => groups8,
                   "fd_comm_3x10" => mat_to_rows(fd_comm),
                   "traits_3d" => mat_to_rows(traits3d),
                   "traits_4d" => mat_to_rows(traits4d),
                   "mixed_traits" => mixed_traits,
                   "phylo_newick" => phylo_newick,
                   "phylo_nonultra" => phylo_nonultra,
                   "phylo_comm_3x6" => mat_to_rows(phylo_comm6),
                   "spider_1975" => Dict("species" => SPIDER_SPECIES,
                                         "env_names" => SPIDER_ENV_NAMES,
                                         "abund" => mat_to_rows(SPIDER_ABUND),
                                         "env" => mat_to_rows(SPIDER_ENV),
                                         "habitats" => SPIDER_HABITATS),
                   "leinster_cobbold" => Dict("abund" => lc_abund,
                                              "dist" => mat_to_rows(lc_dist),
                                              "scales" => [0.5, 1.0, 2.0]),
                   "jost_weights" => jost_weights,
                   "loreau_hector" => Dict("monoculture" => lh_mono,
                                           "mixture_comp" => lh_mix_comp,
                                           "mixture_sel" => lh_mix_sel,
                                           "planted_proportions" => lh_props),
                   "chesson_mct" => mct_cases,
                   "lpi" => Dict("years" => lpi_years, "series" => lpi_series,
                                 "groups" => lpi_groups,
                                 "group_weights" => lpi_group_weights),
                   "eoo_coords" => mat_to_rows(eoo_coords),
                   "bii" => Dict("impacts" => mat_to_rows(bii_impacts),
                                 "areas" => bii_areas, "richness" => bii_richness))
    mkpath(dirname(OUT_PATH))
    open(OUT_PATH, "w") do io
        return JSON.print(io, payload, 2)
    end
    println("Wrote ", OUT_PATH)
    return nothing
end

build_inputs()
