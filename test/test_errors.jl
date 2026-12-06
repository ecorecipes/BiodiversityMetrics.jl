@testset "Typed errors and unloaded weak-dependency stubs" begin
    @test CommunityDomainError <: BiodiversityError
    @test PhylogenyError <: BiodiversityError
    @test OrdinationError <: BiodiversityError
    @test MissingBiodiversityExtensionError <: BiodiversityError

    # Missing extension errors BEFORE weakdeps are loaded
    prob = CommunityScenarioProblem([10.0 5.0; 2.0 8.0], (; scale = 1.0))
    @test_throws MissingBiodiversityExtensionError biodiversity_utility(:hill_q1)
    @test_throws MissingBiodiversityExtensionError biodiversity_decision_problem(
        prob,
        [
            :base =>
                no_intervention,
        ]
    )
    @test_throws MissingBiodiversityExtensionError biodiversity_conception_suite(
        prob,
        [
            :base =>
                no_intervention,
        ]
    )
    @test_throws MissingBiodiversityExtensionError community_diversity_map(Any[])
    @test_throws MissingBiodiversityExtensionError beta_diversity_from_sdm(Any[])
    @test_throws MissingBiodiversityExtensionError dark_diversity_from_sdm(
        [1.0 0.0], [0.8 0.6]
    )
    @test_throws MissingBiodiversityExtensionError biodiversity_commitment_ledger()

    # showerror formatting
    for err in (
            CommunityDomainError(:q, -1, "must be >= 0"),
            PhylogenyError(:parse_newick, "bad syntax"),
            OrdinationError(:rda, "rank 0"),
            MissingBiodiversityExtensionError(:biodiversity_utility, :DecisionAnalysis),
        )
        msg = sprint(showerror, err)
        @test !isempty(msg)
    end

    # Domain errors
    @test_throws CommunityDomainError hill_number([-1.0, 2.0], 1.0)
    @test_throws CommunityDomainError hill_number([1.0, 2.0], -0.5)
    @test_throws CommunityDomainError hill_number(Float64[], 1.0)
    @test_throws CommunityDomainError chao1([1.5, 2.0])
    @test_throws CommunityDomainError coverage_standardized_diversity([10, 5, 1], 1.2)
    @test_throws CommunityDomainError leinster_cobbold_diversity(
        [1.0, 2.0],
        [1.0 0.0; 0.0 0.0], 1.0
    )
    @test_throws PhylogenyError parse_newick("")
    @test_throws PhylogenyError parse_newick("(A:1,B:1)")
    @test_throws PhylogenyError parse_newick("(A:-1,B:1);")
    @test_throws PhylogenyError parse_newick("(A:1,A:2);")
    @test_throws OrdinationError fit_pca([1.0 2.0])
    @test_throws OrdinationError fit_rda([1.0 2.0; 3.0 4.0; 5.0 6.0], zeros(3, 1))
    @test_throws OrdinationError permanova([0.0 1.0; 1.0 0.0], ["A", "A"])
end
