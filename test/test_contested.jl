@testset "Contested-concept biodiversity diagnostics & dark diversity (Newman & Peres-Neto 2026)" begin
    rng = Xoshiro(20261206)

    # ------------------------------------------------------------------
    # 1. Species-weighting & cumulative contribution curves (Fig. 2)
    # ------------------------------------------------------------------
    ab_skew = [100.0, 20.0, 10.0, 4.0, 2.0, 1.0, 0.0, 0.0]
    p_rich = species_contributions(ab_skew; metric = :richness)
    p_shan = species_contributions(ab_skew; metric = :shannon)
    p_simp = species_contributions(ab_skew; metric = :simpson)
    p_gs = species_contributions(ab_skew; metric = :gini_simpson)
    p_h0 = species_contributions(ab_skew; metric = :hill, q = 0.0)
    p_h05 = species_contributions(ab_skew; metric = :hill, q = 0.5)
    p_h1 = species_contributions(ab_skew; metric = :hill, q = 1.0)
    p_h2 = species_contributions(ab_skew; metric = :hill, q = 2.0)
    p_hinf = species_contributions(ab_skew; metric = :hill, q = Inf)

    @test length(p_rich.species_indices) == 6
    @test p_rich.species_indices == [6, 5, 4, 3, 2, 1]
    @test issorted(p_rich.relative_abundances)
    @test p_rich.total_value ≈ 6.0 atol = 1.0e-12
    @test p_rich.rarity_half_share ≈ 0.5 atol = 1.0e-12
    @test p_h0.contributions == p_rich.contributions

    @test p_shan.total_value ≈ shannon_entropy(ab_skew) atol = 1.0e-12
    @test p_shan.contributions ≈ p_h1.contributions atol = 1.0e-12
    @test p_simp.total_value ≈ simpson_index(ab_skew; kind = :concentration) atol = 1.0e-12
    @test p_simp.contributions ≈ p_h2.contributions atol = 1.0e-12
    @test p_gs.total_value ≈ simpson_index(ab_skew; kind = :gini_simpson) atol = 1.0e-12
    @test p_hinf.contributions == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    @test p_hinf.rarity_half_share == 0.0

    # Rarer-half contribution decreases from richness -> Shannon -> Simpson -> Berger-Parker
    # and strictly monotonically along the escort power sum p_i^q (q = 0, 0.5, 1.5, 2, Inf)
    p_h15 = species_contributions(ab_skew; metric = :hill, q = 1.5)
    @test p_rich.rarity_half_share > p_shan.rarity_half_share >
        p_simp.rarity_half_share > p_hinf.rarity_half_share
    @test p_rich.rarity_half_share > p_h05.rarity_half_share >
        p_h15.rarity_half_share > p_h2.rarity_half_share > p_hinf.rarity_half_share

    for prof in (p_rich, p_shan, p_simp, p_gs, p_h05, p_h2, p_hinf)
        @test sum(prof.contributions) ≈ prof.total_value atol = 1.0e-12
        @test prof.cumulative_proportion[end] ≈ 1.0 atol = 1.0e-12
        @test issorted(prof.cumulative_proportion)
        @test Tables.istable(typeof(prof))
        @test length(Tables.rows(prof)) == 6
    end

    # Uniform community (both even and odd S): rarity_half_share == 0.5 exactly
    for s in (1, 3, 4, 5, 6)
        u = fill(5.0, s)
        @test species_contributions(u; metric = :richness).rarity_half_share ≈ 0.5 atol = 1.0e-12
        @test species_contributions(u; metric = :simpson).rarity_half_share ≈ 0.5 atol = 1.0e-12
        if s >= 2
            @test species_contributions(u; metric = :shannon).rarity_half_share ≈ 0.5 atol = 1.0e-12
            @test species_contributions(u; metric = :gini_simpson).rarity_half_share ≈ 0.5 atol = 1.0e-12
        end
    end

    # Empty & single-species edge cases
    p_empty = species_contributions([0.0, 0.0, 0.0]; metric = :shannon)
    @test isempty(p_empty.species_indices) && p_empty.total_value == 0.0 && p_empty.rarity_half_share == 0.0
    p_single = species_contributions([10.0, 0.0]; metric = :shannon)
    @test p_single.cumulative_proportion == [1.0] && p_single.rarity_half_share == 0.5

    @test_throws ArgumentError species_contributions(ab_skew; metric = :bogus)
    @test_throws CommunityDomainError species_contributions(ab_skew; metric = :hill, q = -1.0)

    # ------------------------------------------------------------------
    # 2. Hill-profile crossings & Lorenz/majorisation dominance (Fig. 1)
    # ------------------------------------------------------------------
    # Classic conservation trolley crossing:
    # Site A: richer (S = 6) but dominated by one species
    # Site B: poorer (S = 4) but perfectly even
    site_a = [65.0, 12.0, 9.0, 7.0, 4.0, 3.0]
    site_b = [25.0, 25.0, 25.0, 25.0]
    pc = profile_crossings(site_a, site_b; q_min = 0.0, q_max = 4.0, n_grid = 200, tol = 1.0e-11)
    @test length(pc.q_crossings) == 1
    q_star = pc.q_crossings[1]
    @test 0.0 < q_star < 1.5
    @test abs(hill_number(site_a, q_star) - hill_number(site_b, q_star)) < 1.0e-10
    @test pc.dominant_low_q === :a
    @test pc.dominant_high_q === :b
    @test pc.strictly_dominates === :neither
    @test !lorenz_dominates(site_a, site_b)
    @test !lorenz_dominates(site_b, site_a)
    @test !profile_dominates(site_a, site_b)
    @test !profile_dominates(site_b, site_a)
    @test Tables.istable(typeof(pc)) && length(Tables.rows(pc)) == 200

    # Strict Lorenz dominance implies non-crossing Hill dominance for all q >= 0
    dom_hi = [25.0, 25.0, 25.0, 25.0]
    dom_lo = [50.0, 25.0, 25.0]
    @test lorenz_dominates(dom_hi, dom_lo)
    @test !lorenz_dominates(dom_lo, dom_hi)
    @test profile_dominates(dom_hi, dom_lo)
    @test !profile_dominates(dom_lo, dom_hi)
    pc_dom = profile_crossings(dom_hi, dom_lo)
    @test isempty(pc_dom.q_crossings)
    @test pc_dom.dominant_low_q === :a
    @test pc_dom.dominant_high_q === :a
    @test pc_dom.strictly_dominates === :a

    # Identical (up to permutation and scaling) communities
    @test !lorenz_dominates(site_a, 3.5 .* reverse(site_a))
    @test !profile_dominates(site_a, 3.5 .* reverse(site_a))
    pc_tie = profile_crossings(site_a, 3.5 .* reverse(site_a))
    @test isempty(pc_tie.q_crossings)
    @test pc_tie.dominant_low_q === :tie
    @test pc_tie.dominant_high_q === :tie
    @test pc_tie.strictly_dominates === :neither

    # Property check: Hardy-Littlewood-Polya Schur-concavity theorem across random pairs
    for _ in 1:60
        va = rand(rng, 0:25, 7)
        vb = rand(rng, 0:25, 7)
        (sum(va) == 0 || sum(vb) == 0) && continue
        if lorenz_dominates(va, vb)
            @test !lorenz_dominates(vb, va)
            @test profile_dominates(va, vb)
            for q in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 10.0, Inf)
                @test hill_number(va, q) >= hill_number(vb, q) - 1.0e-11
            end
        end
    end

    @test_throws CommunityDomainError profile_crossings(site_a, site_b; q_min = 2.0, q_max = 1.0)
    @test_throws CommunityDomainError profile_crossings(site_a, site_b; n_grid = 1)
    @test_throws CommunityDomainError lorenz_dominates(site_a, site_b; atol = -1.0)

    # ------------------------------------------------------------------
    # 3. Additive vs. multiplicative alpha-beta-gamma partitioning (Box 3)
    # ------------------------------------------------------------------
    comm_p = [
        20.0 10.0 5.0 0.0 0.0 0.0;
        0.0 12.0 8.0 15.0 0.0 0.0;
        0.0 0.0 6.0 10.0 14.0 4.0;
        5.0 0.0 0.0 0.0 12.0 18.0
    ]
    for met in (:richness, :shannon, :gini_simpson, :hill)
        for w in (nothing, :equal, :abundance, [0.1, 0.2, 0.3, 0.4])
            ap = additive_alpha_beta_gamma(comm_p; metric = met, q = 1.5, weights = w)
            @test ap.alpha + ap.beta ≈ ap.gamma atol = 1.0e-12
            @test ap.alpha_share + ap.beta_share ≈ 1.0 atol = 1.0e-12
            @test sum(ap.site_weights) ≈ 1.0 atol = 1.0e-12
            if met !== :hill
                @test ap.beta >= -1.0e-12
            end
        end
    end

    # Exact exponential link between Lande Shannon additive and Jost q=1 multiplicative
    ap_sh = additive_alpha_beta_gamma(comm_p; metric = :shannon, weights = :equal)
    jm_q1 = alpha_beta_gamma(comm_p, 1.0; weights = :equal)
    @test exp(ap_sh.alpha) ≈ jm_q1.alpha atol = 1.0e-12
    @test exp(ap_sh.beta) ≈ jm_q1.beta atol = 1.0e-12
    @test exp(ap_sh.gamma) ≈ jm_q1.gamma atol = 1.0e-12

    # Concavity guarantee beta >= 0 across random communities
    for _ in 1:25
        M_rand = Float64.(rand(rng, 0:15, 5, 8) .+ (rand(rng, 5, 8) .< 0.5))
        all(>(0.0), vec(sum(M_rand; dims = 2))) || continue
        for met in (:richness, :shannon, :gini_simpson)
            @test additive_alpha_beta_gamma(M_rand; metric = met).beta >= -1.0e-12
        end
    end

    # Box 3 ranking flip: Lande additive beta vs Jost multiplicative beta on two 2-site landscapes
    # Landscape 1: rich sites (S=8 each), 4 shared, 4 unique per site -> gamma=12, alpha=8, beta_add=4, beta_mult=1.5
    L1 = [
        1 1 1 1 1 1 1 1 0 0 0 0;
        1 1 1 1 0 0 0 0 1 1 1 1
    ]
    # Landscape 2: poorer sites (S=3 each), 0 shared, 3 unique per site -> gamma=6, alpha=3, beta_add=3, beta_mult=2.0
    L2 = [
        1 1 1 0 0 0;
        0 0 0 1 1 1
    ]
    cp1 = compare_partitioning(L1; q = 0.0)
    cp2 = compare_partitioning(L2; q = 0.0)
    @test cp1.additive.beta == 4.0 && cp2.additive.beta == 3.0
    @test cp1.additive.beta > cp2.additive.beta          # Lande additive ranks L1 > L2
    @test cp1.multiplicative.beta < cp2.multiplicative.beta # Jost multiplicative ranks L2 > L1
    @test cp1.jurasinski_differentiation_beta < cp2.jurasinski_differentiation_beta
    @test cp2.baselga_sorensen.total ≈ 1.0 atol = 1.0e-12
    @test cp2.baselga_sorensen.turnover ≈ 1.0 atol = 1.0e-12
    @test Tables.istable(typeof(cp1)) && length(Tables.rows(cp1)) == 5

    # ------------------------------------------------------------------
    # 4. Dark diversity, community completeness & shortfall separation
    # ------------------------------------------------------------------
    # Hand-verifiable 4-site x 4-species community
    comm_dd = [
        10 10 10  0;
        10 10  0 10;
        10  0 10 10;
        0 10 10 10
    ]
    # Symmetry: every species occurs at 3 sites, every pair co-occurs at 2 sites
    # For Beals (include_self = false):
    #   absent species at site i: average over 3 present species of (2/3) = 2/3
    #   present species at site i: average over 2 other present species of (2/3) = 2/3
    dd_beals = dark_diversity(comm_dd; method = :beals, include_self = false)
    @test all(x -> abs(x - 2.0 / 3.0) < 1.0e-12, dd_beals.site_pool_prob)
    @test dd_beals.dark_richness ≈ fill(2.0 / 3.0, 4) atol = 1.0e-12
    @test dd_beals.observed_richness == [3, 3, 3, 3]
    @test community_completeness(dd_beals) ≈ fill(log(3.0 / (2.0 / 3.0)), 4) atol = 1.0e-12
    # Zero dark_prob wherever species is present
    for i in 1:4, j in 1:4
        comm_dd[i, j] > 0 && @test dd_beals.dark_prob[i, j] == 0.0
    end

    # Beals with include_self = true:
    #   present species: (1 + 2/3 + 2/3) / 3 = 7/9; absent species: 2/3
    dd_beals_self = dark_diversity(comm_dd; method = :beals, include_self = true)
    @test dd_beals_self.site_pool_prob[1, 1] ≈ 7.0 / 9.0 atol = 1.0e-12
    @test dd_beals_self.site_pool_prob[1, 4] ≈ 2.0 / 3.0 atol = 1.0e-12

    # Hypergeometric exact check on comm_dd:
    # N = 4, n_j = n_k = 3, M_{jk} = 2 (j != k)
    # mu = 9/4 = 2.25, var = (3*3*1*1)/(16*3) = 3/16, sd = sqrt(3)/4
    # SES = (2 - 2.25) / (sqrt(3)/4) = -1 / sqrt(3)
    dd_hyp = dark_diversity(comm_dd; method = :hypergeometric, include_self = false)
    expected_ind = cdf_normal_ref(-1.0 / sqrt(3.0))
    @test all(x -> abs(x - expected_ind) < 1.0e-12, dd_hyp.site_pool_prob)
    @test dd_hyp.dark_richness ≈ fill(expected_ind, 4) atol = 1.0e-12

    # Thresholding modes (:mean and :quantile)
    dd_mean = dark_diversity(comm_p; method = :beals, threshold = :mean)
    dd_q05 = dark_diversity(comm_p; method = :beals, threshold = :quantile, q_prob = 0.05)
    @test dd_mean.threshold === :mean && dd_q05.threshold === :quantile
    @test all(r -> r == round(r) && r >= 0.0, dd_mean.dark_richness)
    @test all(r -> r == round(r) && r >= 0.0, dd_q05.dark_richness)
    @test Tables.istable(typeof(dd_beals)) && length(Tables.rows(dd_beals)) == 4

    # Edge-case completeness guards (all-present site -> Inf, all-absent site -> NaN/-Inf)
    comm_edge = [5 5 5; 5 5 0; 0 0 0]
    dd_edge = dark_diversity(comm_edge; method = :beals)
    @test dd_edge.completeness[1] == Inf
    @test isfinite(dd_edge.completeness[2])
    @test isnan(dd_edge.completeness[3])

    @test_throws CommunityDomainError dark_diversity([1 2 0]; method = :hypergeometric)
    @test_throws ArgumentError dark_diversity(comm_dd; method = :invalid)
    @test_throws ArgumentError dark_diversity(comm_dd; threshold = :invalid)
    @test_throws CommunityDomainError dark_diversity(comm_dd; threshold = :quantile, q_prob = 1.5)

    # Epistemic shortfall vs. normative dark diversity
    # High counts (>= 10 everywhere present, zero singletons) => epistemic shortfall == 0,
    # yet locally absent pool species give positive dark diversity!
    sf = shortfall_vs_dark_diversity(comm_dd; method = :beals)
    @test all(==(0.0), sf.chao1_undetected_site)
    @test all(==(0.0), sf.coverage_deficit_site)
    @test sf.mean_epistemic_undetected == 0.0
    @test sf.mean_dark_richness ≈ 2.0 / 3.0 atol = 1.0e-12
    @test sf.epistemic_vs_normative_ratio == 0.0
    @test Tables.istable(typeof(sf)) && length(Tables.rows(sf)) == 4

    # Non-integer abundances degrade Chao1/coverage gracefully to NaN while dark & Chao2 stay finite
    sf_float = shortfall_vs_dark_diversity(comm_dd .* 0.15; method = :beals)
    @test all(isnan, sf_float.chao1_undetected_site)
    @test isfinite(sf_float.mean_dark_richness) && sf_float.mean_dark_richness > 0.0

    # ------------------------------------------------------------------
    # 5. Pluralistic multi-facet biodiversity dashboard
    # ------------------------------------------------------------------
    tree6 = parse_newick("(((sp1:1.0,sp2:1.0):2.0,sp3:3.0):2.0,((sp4:1.5,sp5:1.5):1.5,sp6:3.0):2.0);")
    traits6 = [
        0.0 0.0;
        0.2 0.8;
        1.0 0.1;
        1.2 1.0;
        0.5 1.5;
        2.0 0.5
    ]
    sp_names = [:sp1, :sp2, :sp3, :sp4, :sp5, :sp6]
    site_names = [:plot_a, :plot_b, :plot_c, :plot_d]
    dash = biodiversity_dashboard(
        comm_p;
        traits = traits6,
        tree = tree6,
        q_orders = [0.0, 1.0, 2.0],
        dark_method = :hypergeometric,
        species_names = sp_names,
        site_names = site_names
    )
    @test dash.site_names == site_names
    @test dash.species_names == sp_names
    @test size(dash.site_hill) == (4, 3)
    @test dash.site_hill[:, 2] ≈ hill_number(comm_p, 1.0) atol = 1.0e-12
    @test dash.functional !== nothing && size(dash.functional_hill) == (4, 3)
    @test dash.phylogenetic_pd ≈ faith_pd(comm_p, tree6; species = sp_names) atol = 1.0e-12
    @test size(dash.phylogenetic_hill) == (4, 3)
    @test dash.dark_diversity !== nothing && dash.dark_diversity.method === :hypergeometric
    @test Tables.istable(typeof(dash))
    drows = Tables.rows(dash)
    @test length(drows) == 4
    @test drows[1].site === :plot_a
    @test drows[1].hill_q1 ≈ dash.site_hill[1, 2] atol = 1.0e-12
    @test haskey(drows[1], :fdis) && haskey(drows[1], :faith_pd) && haskey(drows[1], :dark_richness)

    # Taxonomic-only dashboard
    dash_min = biodiversity_dashboard(comm_p)
    @test dash_min.functional === nothing && dash_min.phylogenetic_pd === nothing
    @test length(Tables.rows(dash_min)) == 4

    # Plain-text Base.show smoke checks on all new result types
    for obj in (p_shan, pc, ap_sh, cp1, dd_beals, sf, dash)
        txt = sprint(show, MIME("text/plain"), obj)
        @test !isempty(txt)
    end
end
