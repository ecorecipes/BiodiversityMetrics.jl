using Test
using BiodiversityMetrics
using Distributions: Normal, cdf
using EcologicalInterfaces: EcologicalInterfaces, AbstractUtility, NoIntervention,
    apply_action, draw_weights, no_intervention, outcome,
    parameter_draws, simulate, with_parameters
using JSON: JSON
using LinearAlgebra: I
using Random: Xoshiro
using Statistics: mean, std
using StatsAPI: StatsAPI, adjr2, nobs, r2
using Tables: Tables

cdf_normal_ref(x::Real) = cdf(Normal(), Float64(x))

@testset "BiodiversityMetrics" begin
    # Run error & missing-extension checks BEFORE loading weak dependencies!
    include("test_errors.jl")
    include("test_hill.jl")
    include("test_beta.jl")
    include("test_functional.jl")
    include("test_phylogenetic.jl")
    include("test_ordination.jl")
    include("test_bef_coexistence.jl")
    include("test_indicators.jl")
    include("test_contested.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_extensions.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
