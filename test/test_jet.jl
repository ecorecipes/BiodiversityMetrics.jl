using JET
using BiodiversityMetrics
using Test

@testset "JET static analysis" begin
    JET.test_package(BiodiversityMetrics; target_modules = (BiodiversityMetrics,), toplevel_logger = nothing)
end
