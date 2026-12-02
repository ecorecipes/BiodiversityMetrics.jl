@testset "Ordination (PCA, PCoA, NMDS, RDA, CCA) and PERMANOVA" begin
    rng = Xoshiro(2026)
    X_pts = [0.0 0.0; 1.0 0.2; 2.1 0.1; 0.2 2.0; 1.1 2.2; 2.2 1.9; 3.0 3.0; 3.5 0.5]
    # PCA
    p_raw = fit_pca(X_pts; scale = false)
    p_std = fit_pca(X_pts; scale = true)
    @test nobs(p_raw) == 8
    @test sum(p_raw.proportion_explained) ≈ 1.0 atol = 1.0e-12
    @test p_std.total_inertia ≈ 2.0 atol = 1.0e-12
    @test p_raw.cumulative_explained[end] ≈ 1.0 atol = 1.0e-12

    # PCoA on Euclidean distances reproduces exact pairwise distances
    D_euc = dissimilarity_matrix(X_pts; metric = :euclidean)
    pc = fit_pcoa(D_euc; correction = :none)
    @test pc.n_negative == 0
    @test nobs(pc) == 8
    D_rec = [
        sqrt(sum(abs2, pc.coordinates[i, :] .- pc.coordinates[j, :]))
            for i in 1:8, j in 1:8
    ]
    @test maximum(abs.(D_rec .- D_euc.values)) < 1.0e-11

    # PCoA on non-Euclidean dissimilarity matrix with Lingoes & Cailliez corrections
    comm = [
        24 18 10 6 2 0 1 0;
        19 14 12 4 3 1 0 0;
        15 11 8 9 5 2 1 0;
        8 6 14 12 7 4 2 1;
        2 4 6 15 11 9 5 3;
        0 1 3 10 14 12 8 6;
        0 0 2 5 9 16 14 11;
        0 0 0 2 6 11 18 15
    ]
    D_bc = dissimilarity_matrix(comm; metric = :bray_curtis)
    pc_none = fit_pcoa(D_bc; correction = :none)
    pc_ling = fit_pcoa(D_bc; correction = :lingoes)
    pc_cail = fit_pcoa(D_bc; correction = :cailliez)
    @test pc_none.n_negative >= 1
    @test minimum(pc_ling.all_eigenvalues) >= -1.0e-10
    @test minimum(pc_cail.all_eigenvalues) >= -1.0e-10
    @test pc_ling.correction_constant > 0.0
    @test pc_cail.correction_constant > 0.0

    # NMDS recovers Euclidean geometry with near-zero stress and is reproducible
    nm1 = fit_nmds(D_euc; k = 2, n_starts = 10, seed = 13)
    nm2 = fit_nmds(D_euc; k = 2, n_starts = 10, seed = 13)
    @test nm1.stress < 1.0e-3
    @test nm1.coordinates == nm2.coordinates
    @test nobs(nm1) == 8
    nm_bc = fit_nmds(D_bc; k = 2, n_starts = 10, seed = 13)
    @test nm_bc.stress < 0.05

    # RDA & CCA with permutation tests
    env = hcat(collect(range(-1.5, 1.5; length = 8)), randn(rng, 8))
    rda_fit = fit_rda(comm, env; n_perm = 99, seed = 5)
    @test rda_fit.constrained_inertia + rda_fit.unconstrained_inertia ≈
        rda_fit.total_inertia atol = 1.0e-12
    @test r2(rda_fit) == rda_fit.r_squared
    @test adjr2(rda_fit) == rda_fit.adj_r_squared
    @test nobs(rda_fit) == 8
    @test rda_fit.p_value !== nothing && rda_fit.p_value <= 0.05

    cca_fit = fit_cca(comm, env; n_perm = 99, seed = 5)
    @test cca_fit.constrained_inertia + cca_fit.unconstrained_inertia ≈
        cca_fit.total_inertia atol = 1.0e-12
    @test r2(cca_fit) == cca_fit.proportion_constrained
    @test cca_fit.p_value !== nothing && cca_fit.p_value <= 0.05

    # PERMANOVA (factor and continuous design matrix)
    grp = ["A", "A", "A", "A", "B", "B", "B", "B"]
    pm_f = permanova(D_bc, grp; n_perm = 199, seed = 9)
    @test pm_f.ss_model + pm_f.ss_residual ≈ pm_f.ss_total atol = 1.0e-12
    @test pm_f.p_value <= 0.05
    @test Tables.istable(typeof(pm_f)) && length(Tables.rows(pm_f)) == 3

    pm_x = permanova(D_bc, env; n_perm = 99, seed = 9)
    @test pm_x.df_model == 2 && pm_x.df_residual == 5
    @test 0.0 < pm_x.r_squared < 1.0
end
