using DecisionAnalysis: DecisionAnalysis, DecisionProblem, MaxExpectedUtility,
                        SampleAverage, SampleBelief, decide, evpi, first_choice
using EcologicalDistributionModels: EnvironmentalGrid, SpatialPrediction
using ResilienceCore: ResilienceCore, CoarseningBound, ModelLedger, coarsening_bound,
                      derivation_events, derivation_ledger, total_error_bound

@testset "Weak-dependency extensions (ResilienceCore, DecisionAnalysis, EcologicalDistributionModels)" begin
    # --- 1. BiodiversityMetricsResilienceCoreExt ---
    cnt = [40, 22, 14, 8, 5, 3, 2, 2, 1, 1, 1, 1]
    re = rarefaction_extrapolation(cnt; sizes=[20, 50, 100, 150], qs=[0.0, 1.0, 2.0])
    cb = coarsening_bound(re)
    @test cb isa CoarseningBound
    @test cb.metric === :tv && cb.method === :truncation
    @test cb.error_bound ≈ 1.0 - re.observed_coverage atol = 1e-12

    cs = coverage_standardized_diversity(cnt, 0.95)
    cb_cs = coarsening_bound(cs)
    @test cb_cs.error_bound ≈ 0.05 atol = 1e-12

    led_re = derivation_ledger(re)
    @test led_re isa ModelLedger
    @test length(led_re.events) == 2
    @test total_error_bound(led_re) ≈ 1.0 - re.observed_coverage atol = 1e-12

    comm = [20 10 5 2; 15 12 8 1; 2 8 15 10]
    abg = alpha_beta_gamma(comm, 1.0)
    @test length(derivation_events(abg)) == 1
    @test total_error_bound(derivation_ledger(abg)) < 1e-12

    bm = baselga_multisite(comm; family=:sorensen)
    @test total_error_bound(derivation_ledger(bm)) < 1e-12

    lh = loreau_hector_partition([100.0, 200.0, 300.0], [40.0, 80.0, 110.0])
    @test total_error_bound(derivation_ledger(lh)) < 1e-12

    fd = functional_diversity(comm, [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0]; stand=false)
    @test derivation_ledger(fd) isa ModelLedger

    pm = permanova(dissimilarity_matrix(comm; metric=:bray_curtis), ["A", "A", "B"];
                   n_perm=19)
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
    prob = CommunityScenarioProblem(comm, (; rare_surv=0.5, restore_gain=0.8);
                                    action_effect=effect, tree, traits, noise_sd=0.05)
    p2 = with_parameters(prob, (; rare_surv=0.4))
    @test p2.parameters.rare_surv == 0.4
    p3 = apply_action(p2, :restore)
    sol = simulate(p3; rng=Xoshiro(1))
    out = outcome(p3, sol)
    @test haskey(out, :hill_q1) && haskey(out, :faith_pd) && haskey(out, :fdis)

    u_hill = biodiversity_utility(:hill_q1)
    @test u_hill isa AbstractUtility
    @test u_hill(out) ≈ out.hill_q1
    u_w = biodiversity_utility(:weighted; weights=(; hill_q1=0.6, faith_pd=0.4))
    @test u_w(out) ≈ 0.6 * out.hill_q1 + 0.4 * out.faith_pd
    u_c = biodiversity_utility(:custom; fn=o -> o.hill_q2 + o.fdis)
    @test u_c(out) ≈ out.hill_q2 + out.fdis

    rng = Xoshiro(99)
    draws = (; rare_surv=0.2 .+ 0.6 .* rand(rng, 25),
             restore_gain=0.2 .+ 1.2 .* rand(rng, 25))
    dp = biodiversity_decision_problem(prob,
                                       [:status_quo => no_intervention,
                                        :restore => :restore,
                                        :intensify => :intensify];
                                       draws, utility=u_hill, baseline=:status_quo, seed=7)
    @test dp isa DecisionProblem
    dec = decide(dp, MaxExpectedUtility())
    @test first_choice(dec) === :restore
    @test evpi(dp) >= -1e-12
    @test evpi(dp, SampleAverage()).value >= -1e-12

    # --- 3. BiodiversityMetricsEDMExt ---
    xs = collect(1.0:4.0)
    ys = collect(1.0:4.0)
    grad_x = [Float64(x) for _ in ys, x in xs]
    grid = EnvironmentalGrid(xs, ys, (; elev=grad_x))
    sp1_vals = clamp.(1.0 .- 0.22 .* grad_x, 0.05, 0.95)
    sp2_vals = clamp.(0.15 .+ 0.22 .* grad_x, 0.05, 0.95)
    sp3_vals = fill(0.6, 4, 4)
    preds = [SpatialPrediction(grid, sp1_vals),
             SpatialPrediction(grid, sp2_vals),
             SpatialPrediction(grid, sp3_vals)]
    dmap = community_diversity_map(preds; q=1.0)
    @test dmap.n_species == 3 && dmap.n_valid_cells == 16
    @test dmap.mean_alpha * dmap.beta ≈ dmap.gamma atol = 1e-12
    @test all(isfinite, dmap.alpha_map)

    b_sdm = beta_diversity_from_sdm(preds; family=:sorensen, threshold=0.5, sample_cells=10,
                                    seed=3)
    @test size(b_sdm.pairwise.total) == (10, 10)
    @test b_sdm.multisite.turnover + b_sdm.multisite.nestedness ≈ b_sdm.multisite.total atol = 1e-12

    # Plain-text show smoke tests (<= 80 chars check / non-empty)
    for obj in (re, abg, bm, fd, tree, pm, lh, lpi, dmap, u_hill,
                chao1(cnt), dissimilarity_matrix(comm),
                chesson_coexistence((5.0, 5.0), [0.1 0.02; 0.02 0.1]),
                iucn_criterion_a(55.0),
                biodiversity_intactness_index(ones(2, 2), [1.0, 1.0], [1.0, 1.0]))
        txt = sprint(show, MIME("text/plain"), obj)
        @test !isempty(txt)
    end
end
