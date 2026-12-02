# Every owned exported symbol has a docstring, zero Catlab/GATlab/ACSets anywhere,
# zero reserved ecosystem names, and zero Core.Box variables in package methods.

function owned_undocumented(M; allow = Symbol[])
    return filter(n -> Base.which(M, n) === M && n ∉ allow, Base.Docs.undocumented_names(M))
end

@testset "Docstrings, ADR 0009 hygiene, and zero Core.Box" begin
    @test isempty(owned_undocumented(BiodiversityMetrics))
    @test length(names(BiodiversityMetrics)) > 60

    # ADR 0009 reserved ecosystem names must never be defined or exported
    for reserved in (
            :regret, :regrets, :compose, :otimes, :id, :mcopy, :delete, :braid,
            :dom, :codom,
        )
        @test reserved ∉ names(BiodiversityMetrics)
        @test !isdefined(BiodiversityMetrics, reserved)
    end

    # Strictly Catlab-free across Project.toml, docs/Project.toml, vignettes/Project.toml
    root = normpath(joinpath(@__DIR__, ".."))
    for rel in (
            "Project.toml", joinpath("docs", "Project.toml"),
            joinpath("vignettes", "Project.toml"),
        )
        txt = read(joinpath(root, rel), String)
        for forbidden in ("Catlab", "GATlab", "ACSets")
            @test !occursin(forbidden, txt)
        end
    end

    # Zero Core.Box closures across all methods owned by BiodiversityMetrics
    boxed = String[]
    for name in names(BiodiversityMetrics; all = true)
        isdefined(BiodiversityMetrics, name) || continue
        f = getfield(BiodiversityMetrics, name)
        f isa Function || continue
        for method in methods(f)
            method.module === BiodiversityMetrics || continue
            code = try
                Base.uncompressed_ir(method)
            catch
                continue
            end
            for statement in code.code
                statement isa Expr && statement.head === :(=) || continue
                target = statement.args[1]
                target isa Core.SlotNumber || continue
                occursin("Core.Box", string(statement.args[2])) || continue
                push!(
                    boxed,
                    string(
                        method.name, " (", basename(string(method.file)), ":",
                        method.line, "): ", code.slotnames[target.id]
                    )
                )
            end
        end
    end
    @test isempty(unique(boxed))
    isempty(boxed) || foreach(println, sort(unique(boxed)))
end
