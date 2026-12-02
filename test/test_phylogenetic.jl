@testset "Phylogenetic diversity: PhyloTree, PD, MPD, MNTD, SES, phylogenetic Hill" begin
    nwk = "((sp1:2.0,sp2:2.0)cladeA:3.0,(sp3:1.0,(sp4:0.5,sp5:0.5):0.5):4.0)root;"
    tree = parse_newick(nwk)
    @test tip_names(tree) == [:sp1, :sp2, :sp3, :sp4, :sp5]
    @test total_branch_length(tree) ≈ 13.5 atol = 1.0e-12

    # Quoted labels & polytomies
    t_poly = parse_newick("('Species A':1.0, 'Species B':2.0, 'Species C':1.5e0);")
    @test tip_names(t_poly) ==
        [Symbol("Species A"), Symbol("Species B"), Symbol("Species C")]
    @test total_branch_length(t_poly) ≈ 4.5 atol = 1.0e-12

    coph = cophenetic_matrix(tree)
    @test coph[1, 2] ≈ 4.0 atol = 1.0e-12
    @test coph[4, 5] ≈ 1.0 atol = 1.0e-12
    @test coph[1, 4] ≈ 10.0 atol = 1.0e-12

    # Faith's PD: clade {sp4, sp5} differs between include_root=true (5.5) vs false (1.0)
    @test faith_pd([0, 0, 0, 1, 1], tree; include_root = true) ≈ 5.5 atol = 1.0e-12
    @test faith_pd([0, 0, 0, 1, 1], tree; include_root = false) ≈ 1.0 atol = 1.0e-12
    @test faith_pd([0, 0, 0, 1, 0], tree; include_root = false) == 0.0
    @test faith_pd([1, 1, 1, 1, 1], tree; include_root = true) ≈ total_branch_length(tree)

    # Named species reordering
    @test faith_pd(
        [1, 1, 0, 0, 0], tree; species = [:sp4, :sp5, :sp1, :sp2, :sp3],
        include_root = false
    ) ≈ 1.0 atol = 1.0e-12

    # MPD and MNTD
    comm = [
        10 5 0 3 2;
        0 0 5 5 5;
        10 0 0 0 5
    ]
    @test mean_pairwise_distance(comm, tree; abundance_weighted = false)[1] ≈ 7.5 atol = 1.0e-12
    @test mean_pairwise_distance(comm, tree; abundance_weighted = true)[1] ≈ 4.78 atol = 1.0e-12
    @test mean_nearest_taxon_distance(comm, tree; abundance_weighted = false)[1] ≈ 2.5 atol = 1.0e-12
    @test mean_nearest_taxon_distance(comm, tree; abundance_weighted = true)[1] ≈ 3.25 atol = 1.0e-12

    # SES-MPD & SES-MNTD across all 3 null models
    for nm in (:taxa_labels, :richness, :frequency)
        s_mpd = ses_mpd(comm, tree; null_model = nm, n_runs = 99, seed = 7)
        s_mntd = ses_mntd(comm, tree; null_model = nm, n_runs = 99, seed = 7)
        @test length(s_mpd.z_score) == 3
        @test s_mpd.index_values[2] ≈ -s_mpd.z_score[2] atol = 1.0e-12
        @test all(0.0 < p <= 1.0 for p in s_mntd.p_value if !isnan(p))
        @test Tables.istable(typeof(s_mpd))
    end
    # Clade {sp3, sp4, sp5} (site 2) is strongly clustered (negative z, positive NRI)
    s_clust = ses_mpd(comm, tree; null_model = :taxa_labels, n_runs = 199, seed = 11)
    @test s_clust.index_values[2] > 0.0

    # Phylogenetic Hill numbers
    @test phylogenetic_hill_number([10, 5, 0, 3, 2], tree, 0.0) ≈ 12.5 atol = 1.0e-12
    @test phylogenetic_hill_number([10, 5, 0, 3, 2], tree, 1.0; scale = :effective_lineages) ≈
        phylogenetic_hill_number([10, 5, 0, 3, 2], tree, 1.0; scale = :pd) / 5.0 atol = 1.0e-12
end
