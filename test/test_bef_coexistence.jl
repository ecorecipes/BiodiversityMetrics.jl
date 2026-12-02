@testset "Loreau-Hector BEF partitioning and Chesson Modern Coexistence Theory" begin
    # Pure complementarity (every species doubles its expected relative yield)
    M = [100.0, 200.0, 300.0, 400.0]
    Y_comp = 0.5 .* M  # RY_O = 0.5 vs RY_E = 0.25 -> Delta RY = +0.25 constant
    lh_c = loreau_hector_partition(M, Y_comp)
    @test lh_c.selection ≈ 0.0 atol = 1.0e-12
    @test lh_c.complementarity ≈ lh_c.net_effect atol = 1.0e-12
    @test lh_c.relative_yield_total ≈ 2.0 atol = 1.0e-12
    @test lh_c.transgressive_overyielding ≈ (500.0 - 400.0) / 400.0 atol = 1.0e-12
    @test Tables.istable(typeof(lh_c)) && length(Tables.rows(lh_c)) == 4

    # Pure selection (RYT = 1 so mean Delta RY = 0, complementarity = 0)
    Y_sel = [0.0, 0.0, 0.0, 400.0]  # RY_O = [0, 0, 0, 1] -> sum = 1, mean Delta RY = 0
    lh_s = loreau_hector_partition(M, Y_sel)
    @test lh_s.complementarity ≈ 0.0 atol = 1.0e-12
    @test lh_s.selection ≈ 150.0 atol = 1.0e-12
    @test lh_s.net_effect ≈ 150.0 atol = 1.0e-12

    # Negative selection (low-monoculture species dominates)
    Y_neg = [100.0, 0.0, 0.0, 0.0]
    lh_n = loreau_hector_partition(M, Y_neg)
    @test lh_n.complementarity ≈ 0.0 atol = 1.0e-12
    @test lh_n.selection ≈ -150.0 atol = 1.0e-12

    # Chesson MCT: all 5 outcomes across Beverton-Holt & Lotka-Volterra
    r_coex = chesson_coexistence((6.0, 5.5), [0.08 0.02; 0.02 0.09]; model = :beverton_holt)
    @test r_coex.outcome === :coexistence
    @test r_coex.niche_overlap < 1.0 && r_coex.niche_difference > 0.0
    @test r_coex.invasion_rate_1 > 0.0 && r_coex.invasion_rate_2 > 0.0

    r_prio = chesson_coexistence((5.0, 5.0), [0.05 0.12; 0.12 0.05]; model = :beverton_holt)
    @test r_prio.outcome === :priority_effect
    @test r_prio.niche_overlap > 1.0 && r_prio.niche_difference < 0.0
    @test r_prio.invasion_rate_1 < 0.0 && r_prio.invasion_rate_2 < 0.0

    r_sp1 = chesson_coexistence((10.0, 2.0), [0.05 0.04; 0.04 0.05]; model = :beverton_holt)
    @test r_sp1.outcome === :species1_wins

    r_sp2 = chesson_coexistence((0.5, 2.5), [0.05 0.04; 0.02 0.05]; model = :lotka_volterra)
    @test r_sp2.outcome === :species2_wins

    r_neut = chesson_coexistence((1.0, 1.0), [0.1 0.1; 0.1 0.1]; model = :lotka_volterra)
    @test r_neut.outcome === :neutral
    @test r_neut.niche_overlap ≈ 1.0 && r_neut.fitness_ratio ≈ 1.0

    inv = invasion_growth_rate_mct(
        (1.2, 0.9), [0.04 0.01; 0.015 0.035];
        model = :lotka_volterra
    )
    @test inv.r_1_invades_2 > 0.0 && inv.r_2_invades_1 > 0.0
end
