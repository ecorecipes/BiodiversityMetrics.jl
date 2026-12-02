@testset "Pairwise dissimilarities and Baselga beta-diversity partitioning" begin
    comm = [
        10 5 0 0;
        10 5 0 0;
        0 0 8 4;
        5 0 4 0
    ]
    for met in (
            :jaccard, :sorensen, :bray_curtis, :horn, :morisita, :hellinger, :chord,
            :euclidean,
        )
        D = dissimilarity_matrix(comm; metric = met)
        @test size(D) == (4, 4)
        @test D[1, 2] ≈ 0.0 atol = 1.0e-12
        @test all(D[i, i] == 0.0 for i in 1:4)
        @test D.values == D.values'
        if met in (:jaccard, :sorensen, :bray_curtis, :horn, :morisita)
            @test D[1, 3] ≈ 1.0 atol = 1.0e-12
        end
    end

    # Pure nestedness example: site 2 is a strict subset of site 1
    nested = [
        1 1 1 1 1;
        1 1 0 0 0;
        1 0 0 0 0
    ]
    bn_sor = baselga_beta(nested; family = :sorensen)
    @test maximum(bn_sor.turnover) == 0.0
    @test bn_sor.nestedness[1, 2] ≈ 3 / 7 atol = 1.0e-12
    bn_ms = baselga_multisite(nested; family = :sorensen)
    @test bn_ms.turnover == 0.0
    @test bn_ms.nestedness ≈ bn_ms.total atol = 1.0e-12

    # Pure turnover example: equal richness, complete species replacement
    turn_comm = [
        1 1 0 0 0 0;
        0 0 1 1 0 0;
        0 0 0 0 1 1
    ]
    bt_jac = baselga_beta(turn_comm; family = :jaccard)
    @test maximum(bt_jac.nestedness) == 0.0
    @test bt_jac.turnover[1, 2] == 1.0
    bt_ms = baselga_multisite(turn_comm; family = :jaccard)
    @test bt_ms.nestedness == 0.0
    @test bt_ms.turnover == 1.0

    # Pure abundance gradient (nested abundances) under Bray-Curtis
    grad_comm = [
        20.0 10.0 6.0;
        10.0 5.0 3.0
    ]
    bg = baselga_beta(grad_comm; family = :bray_curtis)
    @test bg.turnover[1, 2] == 0.0
    @test bg.nestedness[1, 2] ≈ 18.0 / 54.0 atol = 1.0e-12
end
