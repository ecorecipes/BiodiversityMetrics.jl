"""
    BiodiversityMetricsModelProvenanceExt

Weak-dependency extension bridging `BiodiversityMetrics.jl` and `ModelProvenance.jl`:
constructs verified normative and conceptual [`CommitmentLedger`](@ref) disclosures covering
Newman & Peres-Neto (2026, *Ecological Monographs*, Table 4 & Box 4) for biodiversity
assessments.
"""
module BiodiversityMetricsModelProvenanceExt

using BiodiversityMetrics: BiodiversityMetrics
using ModelProvenance: CommitmentLedger, ConceptualCommitment,
    annotate_consequential_commitments, verify_commitments

function _filter_alternatives(chosen::AbstractString, pool::Vector{String}, fallback::String)
    ch_norm = lowercase(strip(String(chosen)))
    alts = String[a for a in pool if lowercase(strip(a)) != ch_norm]
    isempty(alts) && push!(alts, fallback)
    return alts
end

function _biodiversity_commitment_ledger(;
        model_name::AbstractString = "Biodiversity Assessment",
        q_chosen::AbstractString = "q = 1 (exponential Shannon)",
        partitioning::AbstractString = "multiplicative (Jost 2007)",
        dimension::AbstractString = "taxonomic",
        dark_diversity_included::Bool = false,
        temporal_baseline::AbstractString = "present observed assemblage",
        spatial_scale::AbstractString = "site-to-landscape survey extent",
        unit_boundary::AbstractString = "sampled plot or management site",
        assessment_purpose::AbstractString = "comparative biodiversity assessment and management prioritisation",
        utility_curvature::AbstractString = "effective species number (linear Hill scale)",
        sampling_standardisation::AbstractString = "sample-coverage rarefaction and Chao1/Chao2 shortfall estimation",
        citations::AbstractVector{<:AbstractString} = String["NewmanPeresNeto2026"],
        notes::AbstractString = "",
        audit = nothing
    )
    cites = String[String(strip(String(k))) for k in citations]

    q_alts = _filter_alternatives(
        q_chosen,
        String[
            "q = 0 (species richness)",
            "q = 1 (exponential Shannon)",
            "q = 2 (inverse Simpson)",
            "full Hill profile across q >= 0",
        ],
        "alternative Hill order q"
    )

    part_alts = _filter_alternatives(
        partitioning,
        String[
            "additive (Lande 1996)",
            "multiplicative (Jost 2007)",
            "Baselga turnover and nestedness (Baselga 2010, 2017)",
            "Jurasinski proportional versus differentiation beta diversity",
        ],
        "alternative alpha-beta-gamma partitioning rule"
    )

    dim_alts = _filter_alternatives(
        dimension,
        String[
            "taxonomic",
            "functional (FRic, FEve, FDiv, FDis, Rao Q, functional Hill)",
            "phylogenetic (Faith PD, phylogenetic Hill)",
            "pluralistic multi-facet biodiversity dashboard",
        ],
        "alternative biological facet"
    )

    dark_chosen = dark_diversity_included ?
        "observed assemblage plus locally absent dark diversity species pool" :
        "observed present assemblage only (locally absent dark diversity excluded)"
    dark_alts = dark_diversity_included ?
        String[
            "observed present assemblage only (dark diversity excluded)",
            "native-only observed assemblage excluding non-native and transient species",
        ] :
        String[
            "observed assemblage plus locally absent dark diversity species pool (Beals or hypergeometric)",
            "observed assemblage plus SDM-predicted habitat-suitability dark diversity pool",
        ]

    temp_alts = _filter_alternatives(
        temporal_baseline,
        String[
            "pre-industrial or historical intact reference",
            "present observed assemblage",
            "projected future climate-adjusted reference",
        ],
        "alternative temporal reference baseline"
    )

    spatial_alts = _filter_alternatives(
        spatial_scale,
        String[
            "fine-grain local plot scale",
            "site-to-landscape survey extent",
            "bioregional or catchment extent",
        ],
        "alternative spatial grain or extent"
    )

    boundary_alts = _filter_alternatives(
        unit_boundary,
        String[
            "sampled plot or management site",
            "ecological habitat patch or watershed boundary",
            "administrative reserve or jurisdictional boundary",
        ],
        "alternative ecological unit delineation"
    )

    purpose_alts = _filter_alternatives(
        assessment_purpose,
        String[
            "comparative biodiversity assessment and management prioritisation",
            "statutory threat or Red List status compliance",
            "ecosystem functioning and service provisioning valuation",
        ],
        "alternative assessment purpose"
    )

    curv_alts = _filter_alternatives(
        utility_curvature,
        String[
            "effective species number (linear Hill scale)",
            "Shannon entropy (concave logarithmic scale)",
            "Gini-Simpson diversity (bounded concave scale)",
            "probabilistic safe minimum standard guardrail",
        ],
        "alternative representational utility scale"
    )

    samp_alts = _filter_alternatives(
        sampling_standardisation,
        String[
            "unstandardised raw survey counts",
            "equal-effort size-based rarefaction",
            "sample-coverage rarefaction and Chao1/Chao2 shortfall estimation",
        ],
        "alternative sampling-effort standardisation"
    )

    commitments = ConceptualCommitment[
        ConceptualCommitment(
            :biological_dimension;
            concept = :biodiversity,
            layer = :substantive,
            dimension = :biological_dimension,
            chosen = String(dimension),
            alternatives = dim_alts,
            justification = "Specifies which biological facet (taxonomic, functional, phylogenetic, or multi-facet) constitutes the focal conservation value.",
            citations = cites
        ),
        ConceptualCommitment(
            :membership_scope;
            concept = :biodiversity,
            layer = :substantive,
            dimension = :membership_scope,
            chosen = dark_chosen,
            alternatives = dark_alts,
            justification = "Determines whether locally absent pool-eligible species (dark diversity) count alongside observed local richness when evaluating site intactness.",
            citations = cites
        ),
        ConceptualCommitment(
            :spatial_scale;
            concept = :biodiversity,
            layer = :substantive,
            dimension = :spatial_scale,
            chosen = String(spatial_scale),
            alternatives = spatial_alts,
            justification = "Defines the spatial grain and landscape extent over which local alpha and regional gamma assemblages are delineated.",
            citations = cites
        ),
        ConceptualCommitment(
            :unit_boundary;
            concept = :biodiversity,
            layer = :substantive,
            dimension = :unit_boundary,
            chosen = String(unit_boundary),
            alternatives = boundary_alts,
            justification = "Fixes the ecological unit boundary separating within-unit alpha diversity from between-unit beta differentiation.",
            citations = cites
        ),
        ConceptualCommitment(
            :temporal_frame;
            concept = :biodiversity,
            layer = :substantive,
            dimension = :temporal_frame,
            chosen = String(temporal_baseline),
            alternatives = temp_alts,
            justification = "Sets the temporal reference state against which biodiversity gain, depletion, or intactness is judged.",
            citations = cites
        ),
        ConceptualCommitment(
            :assessment_purpose;
            concept = :biodiversity,
            layer = :substantive,
            dimension = :assessment_purpose,
            chosen = String(assessment_purpose),
            alternatives = purpose_alts,
            justification = "Clarifies the overarching scientific or conservation governance purpose guiding metric selection and decision criteria.",
            citations = cites
        ),
        ConceptualCommitment(
            :element_weighting;
            concept = :biodiversity,
            layer = :representational,
            dimension = :element_weighting,
            chosen = String(q_chosen),
            alternatives = q_alts,
            justification = "Sets the relative weighting of rare versus common species along the Hill-number continuum q >= 0, which can reverse rankings when diversity profiles cross.",
            citations = cites
        ),
        ConceptualCommitment(
            :scale_representation;
            concept = :biodiversity,
            layer = :representational,
            dimension = :scale_representation,
            chosen = String(partitioning),
            alternatives = part_alts,
            justification = "Fixes the mathematical rule decomposing regional diversity into local alpha and spatial beta components (additive, multiplicative, or turnover/nestedness).",
            citations = cites
        ),
        ConceptualCommitment(
            :utility_curvature;
            concept = :biodiversity,
            layer = :representational,
            dimension = :utility_curvature,
            chosen = String(utility_curvature),
            alternatives = curv_alts,
            justification = "Specifies the representational scale under uncertainty (linear effective species versus concave entropy or Gini-Simpson), affecting expected-utility rankings and VOI.",
            citations = cites
        ),
        ConceptualCommitment(
            :sampling_standardisation;
            concept = :biodiversity,
            layer = :technical,
            dimension = :membership_scope,
            chosen = String(sampling_standardisation),
            alternatives = samp_alts,
            justification = "Accounts for epistemic sampling shortfalls (undetected present species) conditional on fixed substantive and representational commitments; resolvable in principle via additional sampling.",
            citations = cites
        ),
    ]

    ledger = CommitmentLedger(String(model_name), commitments; notes = String(notes))
    verify_commitments(
        ledger;
        require_alternatives = true,
        require_citations = !isempty(cites)
    )
    if audit !== nothing
        return annotate_consequential_commitments(ledger, audit)
    end
    return ledger
end

end # module BiodiversityMetricsModelProvenanceExt
