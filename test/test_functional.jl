@testset "Functional diversity: Gower, exact hulls, FRic/FEve/FDiv/FDis, Rao Q" begin
    # 1D, 2D, 3D, 4D exact convex hulls
    @test convex_hull_volume(reshape([1.0, 5.0, 2.5, -1.0], :, 1)).volume ≈ 6.0 atol = 1.0e-12
    sq = [0.0 0.0; 2.0 0.0; 2.0 3.0; 0.0 3.0; 1.0 1.0; 1.0 0.0]
    h2 = convex_hull_volume(sq)
    @test h2.volume ≈ 6.0 atol = 1.0e-12
    @test length(h2.vertices) == 4

    # Unit 3D cube (volume = 1.0) + interior point
    cube3 = [
        0.0 0.0 0.0; 1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0;
        1.0 1.0 0.0; 1.0 0.0 1.0; 0.0 1.0 1.0; 1.0 1.0 1.0;
        0.5 0.5 0.5
    ]
    h3 = convex_hull_volume(cube3)
    @test h3.volume ≈ 1.0 atol = 1.0e-12
    @test !(9 in h3.vertices)

    # Unit 4D hypercube (16 vertices + centre, volume = 1.0)
    verts4 = Matrix{Float64}(undef, 17, 4)
    row = 0
    for a in 0:1, b in 0:1, c in 0:1, d in 0:1
        row += 1
        verts4[row, :] .= (a, b, c, d)
    end
    verts4[17, :] .= 0.5
    h4 = convex_hull_volume(verts4)
    @test h4.volume ≈ 1.0 atol = 1.0e-11
    @test !(17 in h4.vertices)

    # Gower distance with continuous, binary, asymmetric binary, categorical, missing
    tbl = (;
        size = [1.0, 2.0, 5.0, missing],
        wings = [true, false, true, true],
        venom = [false, false, true, false],
        guild = [:pred, :herb, :pred, :omni],
    )
    Dg = gower_distance(
        tbl;
        trait_types = [
            :continuous, :binary, :asymmetric_binary,
            :categorical,
        ]
    )
    @test Dg.metric === :gower
    @test size(Dg) == (4, 4)
    @test all(0.0 <= Dg[i, j] <= 1.0 for i in 1:4, j in 1:4)
    # Pair (1, 2): venom is (false, false) so asymmetric binary is excluded (3 active traits)
    # cont: |1-2|/4 = 0.25 -> s=0.75; wings: s=0; guild: s=0 => mean s = 0.25 => d = 0.75
    @test Dg[1, 2] ≈ 0.75 atol = 1.0e-12

    # Functional diversity from numeric traits and from Gower DissimilarityMatrix
    traits = [0.0 0.0; 2.0 0.0; 2.0 2.0; 0.0 2.0; 1.0 1.0]
    comm = [
        10 10 10 10 10;
        5 0 0 0 0;
        10 5 0 0 0
    ]
    fd = functional_diversity(comm, traits; stand = false, rao_convention = :linear)
    @test fd.fric[1] ≈ 4.0 atol = 1.0e-12
    @test isnan(fd.fric[2]) && isnan(fd.fric[3])
    @test fd.fdis[2] ≈ 0.0 atol = 1.0e-12
    @test fd.cwm[1, :] ≈ [1.0, 1.0] atol = 1.0e-12
    @test Tables.istable(typeof(fd)) && length(Tables.rows(fd)) == 3

    # Standardized FRic
    fd_st = functional_diversity(comm, traits; stand = false, stand_fric = true)
    @test fd_st.fric[1] ≈ 1.0 atol = 1.0e-12

    # Rao's Q both conventions & Chao 2019 functional Hill
    D_euc = dissimilarity_matrix(traits; metric = :euclidean)
    @test rao_q([10, 10, 10, 10, 10], D_euc; convention = :half_squared) ≈ 1.6 atol = 1.0e-12
    @test functional_hill_number([10, 10, 10, 10, 10], D_euc, 0.0) >=
        functional_hill_number([10, 10, 10, 10, 10], D_euc, 1.0) >=
        functional_hill_number([10, 10, 10, 10, 10], D_euc, 2.0)

    # Functional diversity directly from mixed-trait table via automatic Gower + PCoA
    fd_mix = functional_diversity([5 3 2 4; 1 6 3 2], tbl; pcoa_axes = 2)
    @test all(isfinite, fd_mix.fdis)
end
