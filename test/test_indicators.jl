@testset "Conservation indicators: LPI, IUCN Criteria A & B, EOO/AOO, BII" begin
    # Living Planet Index: constant halving every step -> I_t = 0.5^(t-1)
    series_half = [100.0 50.0 25.0 12.5;
                   200.0 100.0 50.0 25.0]
    lpi_h = living_planet_index(series_half; years=2020:2023)
    @test lpi_h.index ≈ [1.0, 0.5, 0.25, 0.125] atol = 1e-12
    @test !lpi_h.weighted

    # LPI with missing gaps, zeros, taxonomic weighting, and seeded bootstrap
    series_mix = Union{Missing,Float64}[100.0 80.0 missing 50.0 40.0;
                                        200.0 180.0 160.0 140.0 120.0;
                                        50.0 0.0 10.0 20.0 25.0;
                                        80.0 84.0 88.0 92.0 96.0]
    lpi_w1 = living_planet_index(series_mix; years=2018:2022,
                                 groups=[:bird, :bird, :mammal, :mammal],
                                 group_weights=(; bird=0.7, mammal=0.3), n_boot=40, seed=17)
    lpi_w2 = living_planet_index(series_mix; years=2018:2022,
                                 groups=[:bird, :bird, :mammal, :mammal],
                                 group_weights=(; bird=0.7, mammal=0.3), n_boot=40, seed=17)
    @test lpi_w1.weighted
    @test lpi_w1.index == lpi_w2.index
    @test lpi_w1.lower == lpi_w2.lower
    @test all(lpi_w1.lower .<= lpi_w1.upper)
    @test Tables.istable(typeof(lpi_w1)) && length(Tables.rows(lpi_w1)) == 5
    @test length(parameter_draws(lpi_w1).final_lpi) == 40
    @test sum(draw_weights(lpi_w1)) ≈ 1.0

    # IUCN Criterion A (A2/A3/A4: 80/50/30; A1: 90/70/50)
    @test iucn_criterion_a(85.0).category === :CR
    @test iucn_criterion_a(80.0).category === :CR
    @test iucn_criterion_a(60.0).category === :EN
    @test iucn_criterion_a(35.0).category === :VU
    @test iucn_criterion_a(20.0).category === :LC
    @test iucn_criterion_a(27.0; near_threatened_margin=5.0).category === :NT
    @test iucn_criterion_a(85.0; subcriterion=:A1).category === :EN
    @test iucn_criterion_a(91.0; reversible_and_ceased=true).category === :CR
    @test iucn_criterion_a(55.0; subcriterion=:A1).category === :VU
    @test iucn_criterion_a(1000, 150).category === :CR

    # IUCN Criterion B (EOO: 100/5000/20000; AOO: 10/500/2000 + >= 2 of a,b,c)
    @test iucn_criterion_b(; eoo_km2=50.0, n_locations=1, continuing_decline=true).category ===
          :CR
    @test iucn_criterion_b(; eoo_km2=50.0, n_locations=1, continuing_decline=false).category ===
          :LC
    @test iucn_criterion_b(; eoo_km2=2500.0, aoo_km2=8.0, severely_fragmented=true,
                           continuing_decline=true).category === :CR
    @test iucn_criterion_b(; eoo_km2=4000.0, n_locations=4, continuing_decline=true).category ===
          :EN
    @test iucn_criterion_b(; aoo_km2=1500.0, n_locations=8, extreme_fluctuations=true).category ===
          :VU
    @test iucn_criterion_b(; eoo_km2=25000.0, aoo_km2=3000.0, severely_fragmented=true,
                           continuing_decline=true).category === :LC

    # EOO and AOO
    pts = [0.0 0.0; 10.0 0.0; 10.0 10.0; 0.0 10.0; 5.0 5.0]
    @test extent_of_occurrence(pts) ≈ 100.0 atol = 1e-12
    @test area_of_occupancy(pts; cell_size=2.0) ≈ 20.0 atol = 1e-12

    # Biodiversity Intactness Index (Scholes & Biggs 2005)
    I_ref = ones(3, 4)
    bii_pristine = biodiversity_intactness_index(I_ref, [10.0, 20.0, 30.0, 40.0],
                                                 [5.0, 10.0, 15.0])
    @test bii_pristine.bii ≈ 1.0 atol = 1e-12
    I_over = [1.5 0.5; 1.0 0.5]
    bii_uncap = biodiversity_intactness_index(I_over, [1.0, 1.0], [1.0, 1.0];
                                              cap_at_one=false)
    bii_cap = biodiversity_intactness_index(I_over, [1.0, 1.0], [1.0, 1.0]; cap_at_one=true)
    @test bii_uncap.bii ≈ 0.875 atol = 1e-12
    @test bii_cap.bii ≈ 0.75 atol = 1e-12
end
