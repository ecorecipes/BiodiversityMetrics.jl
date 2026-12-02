@testset "Algebraic and category-theoretic laws (Leinster 2021, Jost, Baselga, Faith, Loreau-Hector, Chesson)" begin
    rng = Xoshiro(202604)

    # 1. Leinster (2021) axioms for Hill numbers & similarity-sensitive diversity ^q D^Z
    p = [35.0, 20.0, 12.0, 8.0, 4.0, 1.0]
    S = length(p)
    D = [abs(i - j) * 0.4 for i in 1:S, j in 1:S]
    Z1 = similarity_from_distance(D; scale = 0.8, transform = :exponential)
    Z2 = similarity_from_distance(D; scale = 2.0, transform = :exponential)  # Z2 >= Z1 entrywise
    Id = Matrix{Float64}(I, S, S)

    # (a) Identity law: Z = I recovers exact Hill numbers for all q
    for q in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, Inf)
        @test leinster_cobbold_diversity(p, Id, q) ≈ hill_number(p, q) atol = 1.0e-12
    end

    # (b) Monotonicity in q: q1 <= q2 => ^q1 D^Z >= ^q2 D^Z
    qs = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, Inf]
    prof_std = [hill_number(p, q) for q in qs]
    prof_z1 = [leinster_cobbold_diversity(p, Z1, q) for q in qs]
    @test all(prof_std[i] >= prof_std[i + 1] - 1.0e-12 for i in 1:(length(qs) - 1))
    @test all(prof_z1[i] >= prof_z1[i + 1] - 1.0e-12 for i in 1:(length(qs) - 1))

    # (c) Similarity-dominance monotonicity (contravariance in Z): Z1 <= Z2 => ^q D^{Z1} >= ^q D^{Z2}
    for q in (0.0, 0.5, 1.0, 2.0, 3.0, Inf)
        @test leinster_cobbold_diversity(p, Id, q) >=
            leinster_cobbold_diversity(p, Z1, q) - 1.0e-12
        @test leinster_cobbold_diversity(p, Z1, q) >=
            leinster_cobbold_diversity(p, Z2, q) - 1.0e-12
        @test leinster_cobbold_diversity(p, Z2, q) >= 1.0 - 1.0e-12
    end

    # (d) Exact replication principle (Leinster 2021): ^q D(p ⊗ u_k) = k * ^q D(p)
    # and similarity-sensitive block-diagonal replication: ^q D^{I_k ⊗ Z}(p ⊗ u_k) = k * ^q D^Z(p)
    for k in (2, 3, 5)
        p_rep = repeat(p, k)
        Z_blk = kron(Matrix{Float64}(I, k, k), Z1)
        for q in (0.0, 0.5, 1.0, 2.0, 3.0, Inf)
            @test hill_number(p_rep, q) ≈ k * hill_number(p, q) atol = 1.0e-11
            @test leinster_cobbold_diversity(p_rep, Z_blk, q) ≈
                k * leinster_cobbold_diversity(p, Z1, q) atol = 1.0e-11
        end
    end

    # (e) Symmetry / permutation invariance & scale invariance
    perm = [4, 1, 6, 2, 5, 3]
    for q in (0.0, 1.0, 2.0, 2.5)
        @test hill_number(p[perm], q) ≈ hill_number(p, q) atol = 1.0e-12
        @test hill_number(7.3 .* p, q) ≈ hill_number(p, q) atol = 1.0e-12
        @test leinster_cobbold_diversity(p[perm], Z1[perm, perm], q) ≈
            leinster_cobbold_diversity(p, Z1, q) atol = 1.0e-12
    end

    # 2. Jost (2007) multiplicative chain rule & bounds for arbitrary site weights
    comm = rand(rng, 0:20, 6, 8) .+ 1
    custom_w = [0.05, 0.15, 0.25, 0.1, 0.3, 0.15]
    for q in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
        for w in (:equal, :abundance, custom_w)
            res = alpha_beta_gamma(comm, q; weights = w)
            @test res.alpha * res.beta ≈ res.gamma atol = 1.0e-12
            @test 1.0 - 1.0e-12 <= res.beta <= res.effective_n_sites + 1.0e-12
            @test res.alpha <= res.gamma + 1.0e-12
        end
    end

    # 3. Baselga exact additivity: total == turnover + nestedness (pairwise & multisite)
    comm_sparse = [12 5 0 3 0 0; 0 4 8 2 1 0; 6 0 0 1 9 4; 2 1 0 0 0 0]
    for fam in (:sorensen, :jaccard, :bray_curtis)
        bp = baselga_beta(comm_sparse; family = fam)
        @test maximum(abs.((bp.turnover .+ bp.nestedness) .- bp.total)) < 1.0e-14
        @test all(bp.turnover .>= 0.0) && all(bp.nestedness .>= 0.0)
        bm = baselga_multisite(comm_sparse; family = fam)
        @test bm.turnover + bm.nestedness ≈ bm.total atol = 1.0e-14
        @test 0.0 <= bm.turnover <= bm.total <= 1.0
    end

    # 4. Faith's PD functorial monotonicity & subadditivity over the powerset lattice (P(X), ⊆)
    tree = parse_newick("(((A:1.0,B:1.0):2.0,C:3.0):2.0,(D:1.5,E:1.5):3.5);")
    A_set = [1, 1, 0, 0, 0]
    B_set = [0, 1, 1, 1, 0]
    AB_union = [1, 1, 1, 1, 0]
    AB_inter = [0, 1, 0, 0, 0]
    # Monotonicity: A ⊆ A ∪ B => PD(A) <= PD(A ∪ B)
    @test faith_pd(A_set, tree; include_root = true) <=
        faith_pd(AB_union, tree; include_root = true) + 1.0e-12
    @test faith_pd(B_set, tree; include_root = true) <=
        faith_pd(AB_union, tree; include_root = true) + 1.0e-12
    # Submodularity (rooted Faith's PD is a polymatroid / submodular rank function!):
    # PD(A ∪ B) + PD(A ∩ B) <= PD(A) + PD(B)
    @test faith_pd(AB_union, tree; include_root = true) +
        faith_pd(AB_inter, tree; include_root = true) <=
        faith_pd(A_set, tree; include_root = true) +
        faith_pd(B_set, tree; include_root = true) + 1.0e-12

    # 5. Loreau-Hector exact additive identity Delta Y == CE + SE across random trials
    for _ in 1:25
        m_y = rand(rng, 6) .* 400.0 .+ 50.0
        mix_y = rand(rng, 6) .* 150.0
        props = rand(rng, 6) .+ 0.1
        lh = loreau_hector_partition(m_y, mix_y; planted_proportions = props)
        @test lh.complementarity + lh.selection ≈ lh.net_effect atol = 1.0e-11
    end

    # 6. Chesson MCT exact boundary equivalence between niche/fitness inequality and mutual invasion
    for _ in 1:30
        a11, a22 = 0.02 + 0.1 * rand(rng), 0.02 + 0.1 * rand(rng)
        a12, a21 = 0.005 + 0.12 * rand(rng), 0.005 + 0.12 * rand(rng)
        A = [a11 a12; a21 a22]
        r1, r2 = 0.5 + 3.0 * rand(rng), 0.5 + 3.0 * rand(rng)
        res = chesson_coexistence((r1, r2), A; model = :lotka_volterra)
        @test (res.invasion_rate_1 > 0.0) == (res.fitness_ratio < 1.0 / res.niche_overlap)
        @test (res.invasion_rate_2 > 0.0) == (res.fitness_ratio > res.niche_overlap)
    end

    # 7. Living Planet Index multiplicative chain cocycle: I(t2)/I(t0) == (I(t1)/I(t0))*(I(t2)/I(t1))
    S_lpi = rand(rng, 5, 6) .* 100.0 .+ 10.0
    lpi = living_planet_index(S_lpi)
    @test (lpi.index[6] / lpi.index[1]) ≈
        (lpi.index[3] / lpi.index[1]) * (lpi.index[6] / lpi.index[3]) atol = 1.0e-12
end
