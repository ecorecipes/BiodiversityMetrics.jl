using DecisionAnalysis: DecisionAnalysis, ConceptionAdmissible, ConceptionAudit,
    ConceptionGuardrailAudit, ConceptionMinimaxRegret, ConceptionSet, DecisionProblem,
    FiniteBelief, MaxExpectedUtility, RepresentationalCurvatureReport, SampleAverage,
    SampleBelief, conception_audit, conception_guardrail_audit, decide, evpi, first_choice,
    representational_curvature_audit
using EcologicalDistributionModels: EnvironmentalGrid, SpatialPrediction
using ModelProvenance: CommitmentLedger, VALID_CONTESTATION_DIMENSIONS,
    annotate_consequential_commitments, commitment_summary, dimension_counts, layer_counts,
    render_commitments_markdown, verify_commitments
using ResilienceCore: ResilienceCore, CoarseningBound, ModelLedger, coarsening_bound,
    derivation_events, derivation_ledger, total_error_bound

@testset "Weak-dependency extensions (ResilienceCore, DecisionAnalysis, EcologicalDistributionModels, ModelProvenance)" begin
    # --- 1. BiodiversityMetricsResilienceCoreExt ---
    cnt = [40, 22, 14, 8, 5, 3, 2, 2, 1, 1, 1, 1]
    re = rarefaction_extrapolation(cnt; sizes = [20, 50, 100, 150], qs = [0.0, 1.0, 2.0])
    cb = coarsening_bound(re)
    @test cb isa CoarseningBound
    @test cb.metric === :tv && cb.method === :truncation
    @test cb.error_bound ≈ 1.0 - re.observed_coverage atol = 1.0e-12

    cs = coverage_standardized_diversity(cnt, 0.95)
    cb_cs = coarsening_bound(cs)
    @test cb_cs.error_bound ≈ 0.05 atol = 1.0e-12

    led_re = derivation_ledger(re)
    @test led_re isa ModelLedger
    @test length(led_re.events) == 2
    @test total_error_bound(led_re) ≈ 1.0 - re.observed_coverage atol = 1.0e-12

    comm = [20 10 5 2; 15 12 8 1; 2 8 15 10]
    abg = alpha_beta_gamma(comm, 1.0)
    @test length(derivation_events(abg)) == 1
    @test total_error_bound(derivation_ledger(abg)) < 1.0e-12

    bm = baselga_multisite(comm; family = :sorensen)
    @test total_error_bound(derivation_ledger(bm)) < 1.0e-12

    lh = loreau_hector_partition([100.0, 200.0, 300.0], [40.0, 80.0, 110.0])
    @test total_error_bound(derivation_ledger(lh)) < 1.0e-12

    fd = functional_diversity(comm, [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0]; stand = false)
    @test derivation_ledger(fd) isa ModelLedger

    pm = permanova(
        dissimilarity_matrix(comm; metric = :bray_curtis), ["A", "A", "B"];
        n_perm = 19
    )
    @test derivation_ledger(pm) isa ModelLedger

    lpi = living_planet_index([100.0 90.0 80.0; 50.0 45.0 42.0])
    @test derivation_ledger(lpi) isa ModelLedger

    # --- 2. BiodiversityMetricsDecisionAnalysisExt & EcologicalInterfaces ---
    tree = parse_newick("((sp1:2.0,sp2:2.0):3.0,(sp3:1.5,sp4:1.5):3.5);")
    traits = [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0]
    effect(M, θ, act) = begin
        if act === no_intervention
            M .* [1.0 1.0 θ.rare_surv θ.rare_surv]
        elseif act === :restore
            M .* [1.0 1.0 (1.0 + θ.restore_gain) (1.0 + θ.restore_gain)]
        else
            M .* [1.3 1.2 0.8 0.7]
        end
    end
    prob = CommunityScenarioProblem(
        comm, (; rare_surv = 0.5, restore_gain = 0.8);
        action_effect = effect, tree, traits, noise_sd = 0.05
    )
    p2 = with_parameters(prob, (; rare_surv = 0.4))
    @test p2.parameters.rare_surv == 0.4
    p3 = apply_action(p2, :restore)
    sol = simulate(p3; rng = Xoshiro(1))
    out = outcome(p3, sol)
    @test haskey(out, :hill_q1) && haskey(out, :faith_pd) && haskey(out, :fdis)

    u_hill = biodiversity_utility(:hill_q1)
    @test u_hill isa AbstractUtility
    @test u_hill(out) ≈ out.hill_q1
    u_w = biodiversity_utility(:weighted; weights = (; hill_q1 = 0.6, faith_pd = 0.4))
    @test u_w(out) ≈ 0.6 * out.hill_q1 + 0.4 * out.faith_pd
    u_c = biodiversity_utility(:custom; fn = o -> o.hill_q2 + o.fdis)
    @test u_c(out) ≈ out.hill_q2 + out.fdis

    rng = Xoshiro(99)
    draws = (;
        rare_surv = 0.2 .+ 0.6 .* rand(rng, 25),
        restore_gain = 0.2 .+ 1.2 .* rand(rng, 25),
    )
    dp = biodiversity_decision_problem(
        prob,
        [
            :status_quo => no_intervention,
            :restore => :restore,
            :intensify => :intensify,
        ];
        draws, utility = u_hill, baseline = :status_quo, seed = 7
    )
    @test dp isa DecisionProblem
    dec = decide(dp, MaxExpectedUtility())
    @test first_choice(dec) === :restore
    @test evpi(dp) >= -1.0e-12
    @test evpi(dp, SampleAverage()).value >= -1.0e-12

    # ConceptionSet suite & dual epistemic-normative decision auditing
    suite = biodiversity_conception_suite(
        prob,
        [
            :status_quo => no_intervention,
            :restore => :restore,
            :intensify => :intensify,
        ];
        draws, q_orders = [0.0, 0.5, 1.0, 2.0], include_representations = true,
        include_facets = true, seed = 7,
        extra_utilities = (; weighted_combo = biodiversity_utility(:weighted; weights = (; hill_q1 = 0.5, faith_pd = 0.5)))
    )
    @test suite isa ConceptionSet
    @test haskey(suite, :hill_q0) && haskey(suite, :hill_q0_5) &&
        haskey(suite, :hill_q1) && haskey(suite, :hill_q2)
    @test haskey(suite, :shannon_entropy) && haskey(suite, :gini_simpson)
    @test haskey(suite, :faith_pd) && haskey(suite, :fdis) && haskey(suite, :beta_q1)
    @test haskey(suite, :weighted_combo)
    @test suite.layers[findfirst(==(:shannon_entropy), suite.names)] === :representational
    @test suite.layers[findfirst(==(:hill_q1), suite.names)] === :substantive

    sb = SampleBelief(draws)
    aud = conception_audit(suite, sb; baseline = :status_quo)
    @test aud isa ConceptionAudit
    @test 0.0 <= aud.post_info_consensus_prob <= 1.0
    @test aud.post_info_consensus_prob + aud.residual_normative_conflict ≈ 1.0 atol = 1.0e-12
    @test !isempty(decide(suite, sb, ConceptionAdmissible()).chosen)
    @test !isempty(decide(suite, sb, ConceptionMinimaxRegret()).chosen)

    gaud = conception_guardrail_audit(
        suite, FiniteBelief(sb); primary = :hill_q1, min_retention = 0.85, alpha = 0.8
    )
    @test gaud isa ConceptionGuardrailAudit

    # Representational curvature audit: H vs exp(H) = ^1 D under uncertainty can flip optimal choice!
    curv_prob = CommunityScenarioProblem(
        [10.0 10.0 10.0 10.0],
        (; state = 1);
        action_effect = (M, θ, act) -> begin
            if act === :safe_moderate
                # H = log(4) = 1.3863 in both states -> ^1 D = 4.0
                [25.0 25.0 25.0 25.0 0.0 0.0 0.0 0.0 0.0 0.0]
            else
                # Boom/bust: S=10 even in boom (H = log(10) = 2.3026, ^1 D = 10) vs S=1 in bust (H = 0, ^1 D = 1)
                # E[H] = 1.1513 < 1.3863 (safe wins on Shannon H), while E[^1 D] = 5.5 > 4.0 (risky wins on Hill ^1 D)!
                θ.state == 1 ? fill(10.0, 1, 10) : [100.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
            end
        end
    )
    curv_draws = (; state = [1, 2])
    curv_suite = biodiversity_conception_suite(
        curv_prob, [:safe_moderate => :safe_moderate, :risky_boom => :risky_boom];
        draws = curv_draws, q_orders = [1.0], include_representations = true,
        include_facets = false
    )
    curv_rep = representational_curvature_audit(
        curv_suite[:shannon_entropy],
        FiniteBelief(curv_suite.states, [0.5, 0.5]),
        (; shannon_H = identity, hill_expH = exp)
    )
    @test curv_rep isa RepresentationalCurvatureReport
    @test curv_rep.action_flipped
    @test curv_rep.optimal_actions == [:safe_moderate, :risky_boom]

    # --- 3. BiodiversityMetricsEDMExt ---
    xs = collect(1.0:4.0)
    ys = collect(1.0:4.0)
    grad_x = [Float64(x) for _ in ys, x in xs]
    grid = EnvironmentalGrid(xs, ys, (; elev = grad_x))
    sp1_vals = clamp.(1.0 .- 0.22 .* grad_x, 0.05, 0.95)
    sp2_vals = clamp.(0.15 .+ 0.22 .* grad_x, 0.05, 0.95)
    sp3_vals = fill(0.6, 4, 4)
    preds = [
        SpatialPrediction(grid, sp1_vals),
        SpatialPrediction(grid, sp2_vals),
        SpatialPrediction(grid, sp3_vals),
    ]
    dmap = community_diversity_map(preds; q = 1.0)
    @test dmap.n_species == 3 && dmap.n_valid_cells == 16
    @test dmap.mean_alpha * dmap.beta ≈ dmap.gamma atol = 1.0e-12
    @test all(isfinite, dmap.alpha_map)

    b_sdm = beta_diversity_from_sdm(
        preds; family = :sorensen, threshold = 0.5, sample_cells = 10,
        seed = 3
    )
    @test size(b_sdm.pairwise.total) == (10, 10)
    @test b_sdm.multisite.turnover + b_sdm.multisite.nestedness ≈ b_sdm.multisite.total atol = 1.0e-12

    # SDM-based dark diversity (matrix suitability and SpatialPrediction stack)
    obs_mat = [1.0 0.0 1.0; 0.0 1.0 0.0; 1.0 1.0 1.0]
    suit_mat = [0.8 0.7 0.9; 0.6 0.85 0.3; 0.9 0.8 0.75]
    dd_sdm_fix = dark_diversity_from_sdm(obs_mat, suit_mat; threshold = 0.5)
    @test dd_sdm_fix isa DarkDiversityResult
    @test dd_sdm_fix.method === :sdm && dd_sdm_fix.threshold === :fixed
    @test dd_sdm_fix.dark_richness == [1.0, 1.0, 0.0]
    @test dd_sdm_fix.observed_richness == [2, 1, 3]
    @test dd_sdm_fix.completeness[3] == Inf

    dd_sdm_prob = dark_diversity_from_sdm(obs_mat, suit_mat; threshold = :probabilistic)
    @test dd_sdm_prob.dark_richness ≈ [0.7, 0.9, 0.0] atol = 1.0e-12

    obs_cells = zeros(Float64, 16, 3)
    obs_cells[:, 1] .= 1.0
    dd_sdm_sp = dark_diversity_from_sdm(obs_cells, preds; threshold = 0.5)
    @test size(dd_sdm_sp.site_pool_prob) == (16, 3)
    @test all(==(0.0), dd_sdm_sp.dark_prob[:, 1])
    @test all(>=(1.0), dd_sdm_sp.dark_richness)

    obs_sub = [1.0 0.0 0.0; 0.0 1.0 0.0]
    dd_sdm_idx = dark_diversity_from_sdm(
        obs_sub, preds; threshold = 0.5, cell_indices = [(1, 1), (4, 4)]
    )
    @test size(dd_sdm_idx.site_pool_prob) == (2, 3)

    # --- 4. BiodiversityMetricsModelProvenanceExt ---
    ledger = biodiversity_commitment_ledger(;
        model_name = "Grassland Reserve Prioritisation",
        q_chosen = "q = 1 (exponential Shannon)",
        partitioning = "multiplicative (Jost 2007)",
        dimension = "taxonomic + phylogenetic + functional",
        dark_diversity_included = true,
        temporal_baseline = "present observed assemblage",
        citations = ["NewmanPeresNeto2026", "Jost2007"]
    )
    @test ledger isa CommitmentLedger
    summ = verify_commitments(ledger; require_alternatives = true, require_citations = true)
    @test summ.n_commitments == 10
    lc = layer_counts(ledger)
    @test lc[:substantive] == 6 && lc[:representational] == 3 && lc[:technical] == 1
    dc = dimension_counts(ledger)
    for dim in VALID_CONTESTATION_DIMENSIONS
        @test dc[dim] >= 1
    end
    md_box4 = render_commitments_markdown(ledger)
    @test occursin("Grassland Reserve Prioritisation", md_box4)
    @test occursin("Substantive Commitments", md_box4)

    # Automatic consequentiality annotation from ConceptionAudit
    annotated = biodiversity_commitment_ledger(; audit = aud)
    @test annotated isa CommitmentLedger
    @test commitment_summary(annotated).n_unknown_consequential < summ.n_unknown_consequential

    # Plain-text show smoke tests (<= 80 chars check / non-empty)
    for obj in (
            re, abg, bm, fd, tree, pm, lh, lpi, dmap, u_hill,
            chao1(cnt), dissimilarity_matrix(comm),
            chesson_coexistence((5.0, 5.0), [0.1 0.02; 0.02 0.1]),
            iucn_criterion_a(55.0),
            biodiversity_intactness_index(ones(2, 2), [1.0, 1.0], [1.0, 1.0]),
        )
        txt = sprint(show, MIME("text/plain"), obj)
        @test !isempty(txt)
    end
end
