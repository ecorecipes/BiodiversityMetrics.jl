@testset "Hill numbers, Leinster-Cobbold, Jost partitioning, and Chao rarefaction" begin
    # Uniform assemblage of S species has ^q D = S for all q >= 0
    u5 = fill(10.0, 5)
    for q in (0.0, 0.5, 1.0, 1.5, 2.0, 5.0, Inf)
        @test hill_number(u5, q) ≈ 5.0 atol = 1.0e-12
    end
    @test hill_number([0.0, 0.0, 0.0], 1.0) == 0.0
    @test shannon_entropy(u5) ≈ log(5.0) atol = 1.0e-12
    @test shannon_entropy(u5; base = 2.0) ≈ log2(5.0) atol = 1.0e-12
    @test simpson_index(u5; kind = :concentration) ≈ 0.2 atol = 1.0e-12
    @test simpson_index(u5; kind = :gini_simpson) ≈ 0.8 atol = 1.0e-12
    @test simpson_index(u5; kind = :inverse) ≈ 5.0 atol = 1.0e-12
    @test pielou_evenness(u5) ≈ 1.0 atol = 1.0e-12
    @test isnan(pielou_evenness([10.0, 0.0, 0.0]))

    # Matrix dispatch
    M = [10 10 10; 20 0 0; 15 5 0]
    @test hill_number(M, 0.0) == [3.0, 1.0, 2.0]
    @test length(shannon_entropy(M)) == 3
    @test length(simpson_index(M)) == 3
    @test isnan(pielou_evenness(M)[2])

    # Diversity profile and Tables.jl
    prof = diversity_profile([40, 20, 10, 5, 1]; qs = [0.0, 1.0, 2.0, Inf])
    @test !prof.similarity_sensitive
    @test issorted(prof.values; rev = true)
    @test Tables.istable(typeof(prof))
    @test length(Tables.rows(prof)) == 4

    # Similarity-sensitive Leinster-Cobbold diversity
    D = [0.0 0.5 2.0; 0.5 0.0 2.0; 2.0 2.0 0.0]
    Z_exp = similarity_from_distance(D; scale = 1.0, transform = :exponential)
    Z_lin = similarity_from_distance(D; scale = 1.0, transform = :linear)
    @test Z_exp[1, 1] == 1.0 && Z_lin[1, 3] == 0.0
    prof_z = diversity_profile([10, 10, 10]; qs = [0.0, 1.0, 2.0], Z = Z_exp)
    @test prof_z.similarity_sensitive
    @test all(prof_z.values .<= 3.0 + 1.0e-12)
    @test leinster_cobbold_diversity([10, 10, 10], ones(3, 3), 1.0) ≈ 1.0 atol = 1.0e-12

    # Jost (2007) alpha-beta-gamma
    disjoint = [10 10 0 0; 0 0 10 10]
    abg_disj = alpha_beta_gamma(disjoint, 1.0; weights = :equal)
    @test abg_disj.alpha ≈ 2.0 atol = 1.0e-12
    @test abg_disj.beta ≈ 2.0 atol = 1.0e-12
    @test abg_disj.gamma ≈ 4.0 atol = 1.0e-12
    ident = [10 5 2; 20 10 4]
    abg_id = alpha_beta_gamma(ident, 2.0; weights = :abundance)
    @test abg_id.beta ≈ 1.0 atol = 1.0e-12

    # Chao1, Chao2, sample coverage
    cnt = [50, 20, 10, 5, 3, 2, 2, 1, 1, 1, 1]
    c1 = chao1(cnt)
    @test c1.observed == 11
    @test c1.estimate ≈ 11.0 + (95 / 96) * 16 / 4 atol = 1.0e-12
    @test c1.lower >= c1.observed && c1.upper > c1.estimate
    # Zero doubletons bias-corrected form
    c1_bc = chao1([20, 10, 5, 1, 1, 1])
    @test c1_bc.bias_corrected
    @test c1_bc.estimate ≈ 6.0 + (37 / 38) * 3.0 atol = 1.0e-12

    inc_mat = [1 1 1 0 0; 1 1 0 1 0; 1 0 0 0 1; 1 1 0 0 0]
    c2 = chao2(inc_mat)
    @test c2.observed == 5 && c2.f1 == 3 && c2.f2 == 0 && c2.sample_size == 4
    @test sample_coverage([10, 10, 10]) == 1.0
    @test sample_coverage(cnt) ≈ 1.0 - (4 / 96) * (95 * 4 / (95 * 4 + 4)) atol = 1.0e-12

    # Rarefaction/extrapolation with bootstrap & reproducibility
    re1 = rarefaction_extrapolation(
        cnt; sizes = [20, 50, 96, 150], qs = [0.0, 1.0, 2.0],
        n_boot = 25, seed = 42
    )
    re2 = rarefaction_extrapolation(
        cnt; sizes = [20, 50, 96, 150], qs = [0.0, 1.0, 2.0],
        n_boot = 25, seed = 42
    )
    @test re1.diversity == re2.diversity
    @test re1.se == re2.se
    @test re1.method == [:rarefaction, :rarefaction, :observed, :extrapolation]
    @test all(re1.se .>= 0.0)
    @test Tables.istable(typeof(re1))
    @test length(Tables.rows(re1)) == 12
    # EcologicalInterfaces parameter_draws / draw_weights
    draws = parameter_draws(re1)
    @test length(draws.hill_q0_0) == 25
    @test sum(draw_weights(re1)) ≈ 1.0

    # Coverage standardisation
    cs = coverage_standardized_diversity(cnt, 0.9; qs = [0.0, 1.0, 2.0])
    @test cs.method === :rarefaction
    @test 25.0 < cs.effective_size < 35.0
    cs_ex = coverage_standardized_diversity(cnt, 0.98; qs = [0.0, 1.0, 2.0])
    @test cs_ex.method === :extrapolation
    @test cs_ex.effective_size > 96.0

    # Known-answer rarefaction/extrapolation checks for q outside {0, 1, 2} (ORG-013)
    qs_nonint = [0.5, 1.5, 3.0]
    re_q = rarefaction_extrapolation(cnt; sizes = [1, 20, sum(cnt)], qs = qs_nonint, n_boot = 0)
    for (j, q) in enumerate(qs_nonint)
        # At m = 1 individual, expected Hill diversity of any order q is identically 1.0
        @test isapprox(re_q.diversity[1, j], 1.0; atol = 1.0e-10)
        # At observed sample size n = sum(cnt), matches exact empirical Hill number
        @test isapprox(re_q.diversity[3, j], hill_number(cnt, q); rtol = 1.0e-6)
        # Monotone increasing with sample size m
        @test re_q.diversity[1, j] <= re_q.diversity[2, j] <= re_q.diversity[3, j] + 1.0e-10
    end
end
