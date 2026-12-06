@testset "Cross-language validation against R (vegan, FD, hillR, iNEXT, ape, picante, betapart) and Python (numpy, scipy)" begin
    fixdir = joinpath(@__DIR__, "fixtures", "validation")
    inp = JSON.parsefile(joinpath(fixdir, "shared_inputs.json"))
    rref = JSON.parsefile(joinpath(fixdir, "r_biodiversity_reference.json"))
    pyref = JSON.parsefile(joinpath(fixdir, "py_biodiversity_reference.json"))

    function rows_to_mat(rows)
        n = length(rows)
        m = length(rows[1])
        M = Matrix{Float64}(undef, n, m)
        for i in 1:n, j in 1:m
            v = rows[i][j]
            M[i, j] = v === nothing ? NaN : Float64(v)
        end
        return M
    end

    # --- 1. Hill numbers, Chao1, Sample Coverage, vegan::rarefy, iNEXT ---
    x_ab = Float64.(inp["abundance_vector"])
    hi = rref["hill_and_inext"]
    qs = Float64.(hi["qs"])
    @test maximum(abs.([hill_number(x_ab, q) for q in qs] .- Float64.(hi["hill_taxa"]))) <
        1.0e-10
    @test round(sample_coverage(x_ab); digits = 4) ≈ hi["sample_coverage"] atol = 1.0e-4

    ch1 = chao1(x_ab)
    @test round(ch1.estimate; digits = 3) == hi["chao1"]["estimate"]
    @test round(ch1.se; digits = 3) == hi["chao1"]["se"]
    @test round(ch1.lower; digits = 3) == hi["chao1"]["lower"]
    @test round(ch1.upper; digits = 3) == hi["chao1"]["upper"]

    sizes = Float64.(inp["rarefaction_sizes"])
    re = rarefaction_extrapolation(x_ab; sizes, qs = [0.0, 1.0, 2.0])
    n_obs = Int(sum(x_ab))
    interp_idx = findall(<=(n_obs), sizes)
    @test maximum(abs.(re.diversity[interp_idx, 1] .- Float64.(hi["vegan_rarefy"]))) < 1.0e-10

    inext_m = Float64.(hi["inext_size"]["m"])
    inext_q = Float64.(hi["inext_size"]["q"])
    inext_sc = Float64.(hi["inext_size"]["SC"])
    inext_qd = Float64.(hi["inext_size"]["qD"])
    for (q_idx, qv) in enumerate((0.0, 1.0, 2.0))
        sub = findall(==(qv), inext_q)
        ref_v = [inext_qd[sub[findfirst(==(m), inext_m[sub])]] for m in sizes]
        @test maximum(abs.(re.diversity[:, q_idx] .- ref_v)) < 1.0e-10
    end
    sub0 = findall(==(0.0), inext_q)
    ref_sc = [inext_sc[sub0[findfirst(==(m), inext_m[sub0])]] for m in sizes]
    @test maximum(abs.(re.coverage .- ref_sc)) < 1.0e-10

    cov_targets = Float64.(inp["coverage_targets"])
    ic_sc = Float64.(hi["inext_coverage"]["target_SC"])
    ic_m = Float64.(hi["inext_coverage"]["m"])
    ic_q = Float64.(hi["inext_coverage"]["q"])
    ic_qd = Float64.(hi["inext_coverage"]["qD"])
    for tc in cov_targets
        cr = coverage_standardized_diversity(x_ab, tc; qs = [0.0, 1.0, 2.0])
        for (q_idx, qv) in enumerate((0.0, 1.0, 2.0))
            sub = findall(==(qv), ic_q)
            k = sub[findfirst(s -> abs(s - tc) < 1.0e-5, ic_sc[sub])]
            @test abs(cr.diversity[q_idx] - ic_qd[k]) < 5.0e-4
            q_idx == 1 && @test abs(cr.effective_size - ic_m[k]) < 1.0e-4
        end
    end

    # --- 2. vegan::diversity, vegan::vegdist, betapart ---
    comm8 = rows_to_mat(inp["community_8x10"])
    vd = rref["vegan_diversity_comm8"]
    @test maximum(abs.(shannon_entropy(comm8) .- Float64.(vd["shannon"]))) < 1.0e-10
    @test maximum(abs.(simpson_index(comm8; kind = :gini_simpson) .- Float64.(vd["simpson"]))) <
        1.0e-10
    @test maximum(abs.(simpson_index(comm8; kind = :inverse) .- Float64.(vd["invsimpson"]))) <
        1.0e-10

    dm = rref["dissimilarities_comm8"]
    for (key, met, bin) in (
            ("bray_curtis", :bray_curtis, false),
            ("sorensen", :sorensen, false),
            ("jaccard_bin", :jaccard, true),
            ("jaccard_qty", :jaccard, false),
            ("horn", :horn, false), ("morisita", :morisita, false),
            ("hellinger", :hellinger, false), ("chord", :chord, false),
            ("euclidean", :euclidean, false),
        )
        D_o = dissimilarity_matrix(comm8; metric = met, binary = bin).values
        @test maximum(abs.(D_o .- rows_to_mat(dm[key]))) < 1.0e-10
    end

    bp = rref["betapart_comm8"]
    for (fam, pkey, mkey) in (
            (:sorensen, "sorensen_pair", "sorensen_multi"),
            (:jaccard, "jaccard_pair", "jaccard_multi"),
            (:bray_curtis, "bray_pair", "bray_multi"),
        )
        rp = baselga_beta(comm8; family = fam)
        @test maximum(abs.(rp.total .- rows_to_mat(bp[pkey]["total"]))) < 1.0e-10
        @test maximum(abs.(rp.turnover .- rows_to_mat(bp[pkey]["turnover"]))) < 1.0e-10
        @test maximum(abs.(rp.nestedness .- rows_to_mat(bp[pkey]["nestedness"]))) < 1.0e-10
        rm = baselga_multisite(comm8; family = fam)
        @test abs(rm.total - bp[mkey]["total"]) < 1.0e-10
        @test abs(rm.turnover - bp[mkey]["turnover"]) < 1.0e-10
        @test abs(rm.nestedness - bp[mkey]["nestedness"]) < 1.0e-10
    end

    # --- 3. FD::dbFD (3D raw, 3D std, 4D raw) & FD::gowdis ---
    fd_comm = rows_to_mat(inp["fd_comm_3x10"])
    tr3 = rows_to_mat(inp["traits_3d"])
    tr4 = rows_to_mat(inp["traits_4d"])
    fdr = rref["functional_diversity"]
    for (tr, st, key) in (
            (tr3, false, "fd3_raw"), (tr3, true, "fd3_std"),
            (tr4, false, "fd4_raw"),
        )
        res = functional_diversity(fd_comm, tr; stand = st, rao_convention = :half_squared)
        @test maximum(abs.(res.fric .- Float64.(fdr[key]["FRic"]))) < 1.0e-10
        @test maximum(abs.(res.feve .- Float64.(fdr[key]["FEve"]))) < 1.0e-10
        @test maximum(abs.(res.fdiv .- Float64.(fdr[key]["FDiv"]))) < 1.0e-10
        @test maximum(abs.(res.fdis .- Float64.(fdr[key]["FDis"]))) < 1.0e-10
        @test maximum(abs.(res.rao_q .- Float64.(fdr[key]["RaoQ"]))) < 1.0e-10
    end

    mt = inp["mixed_traits"]
    mt_nt = (;
        cont1 = [v === nothing ? missing : Float64(v) for v in mt["cont1"]],
        cont2 = [v === nothing ? missing : Float64(v) for v in mt["cont2"]],
        bin1 = [v === nothing ? missing : Int(v) for v in mt["bin1"]],
        cat1 = [v === nothing ? missing : String(v) for v in mt["cat1"]],
        ord1 = [v === nothing ? missing : Int(v) for v in mt["ord1"]],
    )
    gow_o = gower_distance(
        mt_nt;
        trait_types = [
            :continuous, :continuous, :binary, :categorical,
            :ordinal,
        ]
    ).values
    @test maximum(abs.(gow_o .- rows_to_mat(fdr["gower_mixed"]))) < 1.0e-10

    # --- 4. ape, picante, hillR::hill_phylo ---
    pr = rref["phylogenetic"]
    t10 = parse_newick(inp["phylo_newick"])
    sp10 = Symbol.(["sp$i" for i in 1:10])
    coph10_o = cophenetic_matrix(t10)
    perm10 = [findfirst(==(s), coph10_o.labels) for s in sp10]
    @test maximum(abs.(coph10_o.values[perm10, perm10] .- rows_to_mat(pr["cophenetic_10"]))) <
        1.0e-12
    @test maximum(
        abs.(
            faith_pd(comm8, t10; species = sp10, include_root = true) .-
                Float64.(pr["pd10_root"])
        )
    ) < 1.0e-10
    @test maximum(
        abs.(
            faith_pd(comm8, t10; species = sp10, include_root = false) .-
                Float64.(pr["pd10_noroot"])
        )
    ) < 1.0e-10
    @test maximum(
        abs.(
            mean_pairwise_distance(
                comm8, t10; species = sp10,
                abundance_weighted = false
            ) .-
                Float64.(pr["mpd10_unweighted"])
        )
    ) < 1.0e-10
    @test maximum(
        abs.(
            mean_pairwise_distance(
                comm8, t10; species = sp10,
                abundance_weighted = true
            ) .-
                Float64.(pr["mpd10_weighted"])
        )
    ) < 1.0e-10
    @test maximum(
        abs.(
            mean_nearest_taxon_distance(
                comm8, t10; species = sp10,
                abundance_weighted = false
            ) .-
                Float64.(pr["mntd10_unweighted"])
        )
    ) < 1.0e-10
    @test maximum(
        abs.(
            mean_nearest_taxon_distance(
                comm8, t10; species = sp10,
                abundance_weighted = true
            ) .-
                Float64.(pr["mntd10_weighted"])
        )
    ) < 1.0e-10
    for (qk, qv) in (("q0", 0.0), ("q1", 1.0), ("q2", 2.0))
        @test maximum(
            abs.(
                phylogenetic_hill_number(comm8, t10, qv; species = sp10) .-
                    Float64.(pr["hill_phylo_10"][qk])
            )
        ) < 1.0e-10
    end
    t6 = parse_newick(inp["phylo_nonultra"])
    sp6 = Symbol.(["sp$i" for i in 1:6])
    pcomm6 = rows_to_mat(inp["phylo_comm_3x6"])
    for (qk, qv) in (("q0", 0.0), ("q1", 1.0), ("q2", 2.0))
        @test maximum(
            abs.(
                phylogenetic_hill_number(pcomm6, t6, qv; species = sp6) .-
                    Float64.(pr["hill_phylo_6"][qk])
            )
        ) < 1.0e-10
    end

    # --- 5. vegan RDA, CCA, adonis2, ape::pcoa ---
    ord = rref["ordination"]
    sp_ab = rows_to_mat(inp["spider_1975"]["abund"])
    sp_env = rows_to_mat(inp["spider_1975"]["env"])
    sp_hab = String.(inp["spider_1975"]["habitats"])
    rda_sp = fit_rda(sp_ab, sp_env)
    @test abs(rda_sp.total_inertia - ord["rda_spider"]["total"]) < 1.0e-9
    @test abs(rda_sp.constrained_inertia - ord["rda_spider"]["constrained"]) < 1.0e-9
    @test abs(rda_sp.adj_r_squared - ord["rda_spider"]["adj_r2"]) < 1.0e-10
    cca_sp = fit_cca(sp_ab, sp_env)
    @test abs(cca_sp.total_inertia - ord["cca_spider"]["total"]) < 1.0e-10
    @test abs(cca_sp.constrained_inertia - ord["cca_spider"]["constrained"]) < 1.0e-10
    @test maximum(
        abs.(
            cca_sp.constrained_eigenvalues .-
                Float64.(ord["cca_spider"]["con_eig"])
        )
    ) < 1.0e-10
    sp_d = dissimilarity_matrix(sp_ab; metric = :bray_curtis)
    ad_sp = permanova(sp_d, sp_hab; n_perm = 19, seed = 1)
    @test abs(ad_sp.pseudo_f - ord["adonis_spider"]["F"]) < 1.0e-10
    @test abs(ad_sp.r_squared - ord["adonis_spider"]["r2"]) < 1.0e-10
    pc_ling = fit_pcoa(sp_d; correction = :lingoes)
    pc_cail = fit_pcoa(sp_d; correction = :cailliez)
    @test maximum(
        abs.(
            pc_ling.eigenvalues[1:5] .-
                Float64.(ord["pcoa_spider_lingoes_top5"])
        )
    ) < 1.0e-10
    @test maximum(
        abs.(
            pc_cail.eigenvalues[1:5] .-
                Float64.(ord["pcoa_spider_cailliez_top5"])
        )
    ) < 1.0e-10

    # --- 6. Independent Python (numpy/scipy) reference checks ---
    lc_ab = Float64.(inp["leinster_cobbold"]["abund"])
    lc_D = rows_to_mat(inp["leinster_cobbold"]["dist"])
    for sc in inp["leinster_cobbold"]["scales"]
        key = "exp_scale_$sc"
        Z = similarity_from_distance(lc_D; scale = sc, transform = :exponential)
        qs_p = Float64.(pyref["leinster_cobbold"][key]["qs"])
        @test maximum(
            abs.(
                [leinster_cobbold_diversity(lc_ab, Z, q) for q in qs_p] .-
                    Float64.(pyref["leinster_cobbold"][key]["values"])
            )
        ) < 1.0e-12
        @test abs(
            leinster_cobbold_diversity(lc_ab, Z, Inf) -
                pyref["leinster_cobbold"][key]["q_inf"]
        ) < 1.0e-12
    end
    @test maximum(
        abs.(
            [functional_hill_number(lc_ab, lc_D, q) for q in (0.0, 1.0, 2.0)] .-
                Float64.(pyref["functional_hill"]["values"])
        )
    ) < 1.0e-12

    jw = Float64.(inp["jost_weights"])
    for q in (0.0, 0.5, 1.0, 2.0, 3.0)
        for (tag, w) in (("equal", :equal), ("abund", :abundance), ("custom", jw))
            r = alpha_beta_gamma(comm8, q; weights = w)
            ref = pyref["jost_abg"]["$(tag)_q$(q)"]
            @test abs(r.alpha - ref["alpha"]) < 1.0e-12
            @test abs(r.beta - ref["beta"]) < 1.0e-12
            @test abs(r.gamma - ref["gamma"]) < 1.0e-12
        end
    end

    # SciPy 3D & 4D ConvexHull volumes
    @test maximum(
        abs.(
            [convex_hull_volume(tr3[fd_comm[i, :] .> 0, :]).volume for i in 1:3] .-
                Float64.(pyref["scipy_convex_hull"]["vol_3d"])
        )
    ) < 1.0e-12
    @test maximum(
        abs.(
            [convex_hull_volume(tr4[fd_comm[i, :] .> 0, :]).volume for i in 1:3] .-
                Float64.(pyref["scipy_convex_hull"]["vol_4d"])
        )
    ) < 1.0e-12

    # Loreau-Hector
    lh_in = inp["loreau_hector"]
    for (res, key) in (
            (
                loreau_hector_partition(
                    Float64.(lh_in["monoculture"]),
                    Float64.(lh_in["mixture_comp"])
                ),
                "comp_equal",
            ),
            (
                loreau_hector_partition(
                    Float64.(lh_in["monoculture"]),
                    Float64.(lh_in["mixture_sel"])
                ),
                "sel_equal",
            ),
            (
                loreau_hector_partition(
                    Float64.(lh_in["monoculture"]),
                    Float64.(lh_in["mixture_comp"]);
                    planted_proportions = Float64.(lh_in["planted_proportions"])
                ),
                "comp_unequal",
            ),
        )
        ref = pyref["loreau_hector"][key]
        @test abs(res.net_effect - ref["net_effect"]) < 1.0e-12
        @test abs(res.complementarity - ref["complementarity"]) < 1.0e-12
        @test abs(res.selection - ref["selection"]) < 1.0e-12
    end

    # Chesson MCT
    for (c_in, c_ref) in zip(inp["chesson_mct"], pyref["chesson_mct"])
        A = rows_to_mat(c_in["alpha"])
        g = Float64.(c_in["growth"])
        mod = Symbol(c_in["model"])
        res = mod === :beverton_holt ?
            chesson_coexistence(
                g, A; model = mod,
                germination = Tuple(Float64.(c_in["germination"])),
                seed_survival = Tuple(Float64.(c_in["seed_survival"]))
            ) :
            chesson_coexistence(g, A; model = mod)
        @test String(res.outcome) == c_ref["outcome"]
        @test abs(res.niche_overlap - c_ref["niche_overlap"]) < 1.0e-12
        @test abs(res.fitness_ratio - c_ref["fitness_ratio"]) < 1.0e-12
        @test abs(res.invasion_rate_1 - c_ref["invasion_rate_1"]) < 1.0e-12
        @test abs(res.invasion_rate_2 - c_ref["invasion_rate_2"]) < 1.0e-12
    end

    # LPI, EOO, AOO, BII
    lpi_in = inp["lpi"]
    S_lpi = Matrix{Union{Missing, Float64}}(
        missing, length(lpi_in["series"]),
        length(lpi_in["years"])
    )
    for i in axes(S_lpi, 1), t in axes(S_lpi, 2)
        v = lpi_in["series"][i][t]
        v === nothing || (S_lpi[i, t] = Float64(v))
    end
    @test maximum(
        abs.(
            living_planet_index(S_lpi; years = Int.(lpi_in["years"])).index .-
                Float64.(pyref["living_planet_index"]["unweighted"]["index"])
        )
    ) <
        1.0e-12
    @test maximum(
        abs.(
            living_planet_index(
                S_lpi; years = Int.(lpi_in["years"]),
                groups = String.(lpi_in["groups"]),
                group_weights = lpi_in["group_weights"]
            ).index .-
                Float64.(pyref["living_planet_index"]["weighted"]["index"])
        )
    ) < 1.0e-12
    @test abs(
        extent_of_occurrence(rows_to_mat(inp["eoo_coords"])) -
            pyref["indicators"]["eoo_km2"]
    ) < 1.0e-12
    @test abs(
        area_of_occupancy(rows_to_mat(inp["eoo_coords"]); cell_size = 2.0) -
            pyref["indicators"]["aoo_km2"]
    ) < 1.0e-12
    bii_res = biodiversity_intactness_index(
        rows_to_mat(inp["bii"]["impacts"]),
        Float64.(inp["bii"]["areas"]),
        Float64.(inp["bii"]["richness"])
    )
    @test abs(bii_res.bii - pyref["indicators"]["bii"]) < 1.0e-12

    # --- 7. Contested-concept & dark diversity CRAN R parity (vegan::beals, vegan::adipart, hillR) ---
    cref = JSON.parsefile(joinpath(fixdir, "r_contested_reference.json"))
    comm_sp = rows_to_mat(cref["comm_sparse"])
    for (tag, mat) in (("comm8", comm8), ("sparse", comm_sp), ("spider", sp_ab))
        br = cref["beals"][tag]
        dd_excl = dark_diversity(mat; method = :beals, include_self = false)
        dd_incl = dark_diversity(mat; method = :beals, include_self = true)
        @test maximum(abs.(dd_excl.site_pool_prob .- rows_to_mat(br["beals_excl"]))) < 1.0e-11
        @test maximum(abs.(dd_incl.site_pool_prob .- rows_to_mat(br["beals_incl"]))) < 1.0e-11
        @test maximum(abs.(dd_excl.dark_prob .- rows_to_mat(br["dark_prob_excl"]))) < 1.0e-11
        @test maximum(abs.(dd_excl.dark_richness .- Float64.(br["dark_richness_prob"]))) < 1.0e-11
        dd_m = dark_diversity(mat; method = :beals, threshold = :mean, include_self = false)
        dd_q = dark_diversity(
            mat; method = :beals, threshold = :quantile, q_prob = 0.05, include_self = false
        )
        @test maximum(abs.(dd_m.dark_richness .- Float64.(br["dark_richness_mean"]))) < 1.0e-12
        @test maximum(abs.(dd_q.dark_richness .- Float64.(br["dark_richness_q05"]))) < 1.0e-12

        # Exact hypergeometric Carmona & Pärtel (2021) reference
        hr = cref["hypergeometric"][tag]
        dd_hyp = dark_diversity(mat; method = :hypergeometric, include_self = false)
        @test maximum(abs.(dd_hyp.site_pool_prob .- rows_to_mat(hr["pool"]))) < 1.0e-11
        @test maximum(abs.(dd_hyp.dark_prob .- rows_to_mat(hr["dark_prob"]))) < 1.0e-11
        @test maximum(abs.(dd_hyp.dark_richness .- Float64.(hr["dark_richness"]))) < 1.0e-11

        # Lande (1996) additive partitioning vs vegan::adipart & exact R formulas
        ar = cref["adipart"][tag]
        ap_ru = additive_alpha_beta_gamma(mat; metric = :richness, weights = :equal)
        @test abs(ap_ru.alpha - ar["richness_unif"]["alpha"]) < 1.0e-11
        @test abs(ap_ru.beta - ar["richness_unif"]["beta"]) < 1.0e-11
        @test abs(ap_ru.gamma - ar["richness_unif"]["gamma"]) < 1.0e-11
        ap_rp = additive_alpha_beta_gamma(mat; metric = :richness, weights = :abundance)
        @test abs(ap_rp.alpha - ar["richness_prop"]["alpha"]) < 1.0e-11
        @test abs(ap_rp.beta - ar["richness_prop"]["beta"]) < 1.0e-11
        @test abs(ap_rp.gamma - ar["richness_prop"]["gamma"]) < 1.0e-11
        ap_hp = additive_alpha_beta_gamma(mat; metric = :shannon, weights = :abundance)
        @test abs(ap_hp.alpha - ar["shannon_prop"]["alpha"]) < 1.0e-11
        @test abs(ap_hp.beta - ar["shannon_prop"]["beta"]) < 1.0e-11
        @test abs(ap_hp.gamma - ar["shannon_prop"]["gamma"]) < 1.0e-11
        ap_sp = additive_alpha_beta_gamma(mat; metric = :gini_simpson, weights = :abundance)
        @test abs(ap_sp.alpha - ar["simpson_prop"]["alpha"]) < 1.0e-11
        @test abs(ap_sp.beta - ar["simpson_prop"]["beta"]) < 1.0e-11
        @test abs(ap_sp.gamma - ar["simpson_prop"]["gamma"]) < 1.0e-11
        ap_he = additive_alpha_beta_gamma(mat; metric = :shannon, weights = :equal)
        @test abs(ap_he.alpha - ar["shannon_equal"]["alpha"]) < 1.0e-11
        @test abs(ap_he.beta - ar["shannon_equal"]["beta"]) < 1.0e-11
        @test abs(ap_he.gamma - ar["shannon_equal"]["gamma"]) < 1.0e-11
        ap_se = additive_alpha_beta_gamma(mat; metric = :gini_simpson, weights = :equal)
        @test abs(ap_se.alpha - ar["simpson_equal"]["alpha"]) < 1.0e-11
        @test abs(ap_se.beta - ar["simpson_equal"]["beta"]) < 1.0e-11
        @test abs(ap_se.gamma - ar["simpson_equal"]["gamma"]) < 1.0e-11
    end

    # Species contributions & Hill-profile crossing q* vs hillR + uniroot
    scr = cref["species_contributions"]
    p_sh_v = species_contributions(x_ab; metric = :shannon)
    @test maximum(abs.(p_sh_v.contributions .- Float64.(scr["shannon_contrib"]))) < 1.0e-11
    @test maximum(abs.(p_sh_v.cumulative_proportion .- Float64.(scr["shannon_cum"]))) < 1.0e-11
    p_si_v = species_contributions(x_ab; metric = :simpson)
    @test maximum(abs.(p_si_v.contributions .- Float64.(scr["simpson_contrib"]))) < 1.0e-11
    p_gs_v = species_contributions(x_ab; metric = :gini_simpson)
    @test maximum(abs.(p_gs_v.contributions .- Float64.(scr["gini_simpson_contrib"]))) < 1.0e-11
    p_h05_v = species_contributions(x_ab; metric = :hill, q = 0.5)
    @test maximum(abs.(p_h05_v.contributions .- Float64.(scr["hill_q05_contrib"]))) < 1.0e-11

    tcr = cref["trolley_crossing"]
    pc_r = profile_crossings(Float64.(tcr["site_a"]), Float64.(tcr["site_b"]); tol = 1.0e-12)
    @test length(pc_r.q_crossings) == 1
    @test abs(pc_r.q_crossings[1] - Float64(tcr["q_star"])) < 1.0e-10
    @test abs(hill_number(Float64.(tcr["site_a"]), pc_r.q_crossings[1]) - Float64(tcr["diversity_at_q_star"])) <
        1.0e-10
end
