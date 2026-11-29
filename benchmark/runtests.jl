using Test

include("benchmarks.jl")

struct RecordingSolver <: ComplementaritySolve.AbstractComplementarityAlgorithm
    inputs::Vector{Tuple{Matrix{Float64}, Vector{Float64}, Vector{Float64}}}
end

function ComplementaritySolve.__solve(prob::LCP, alg::RecordingSolver, u0, M, q)
    push!(alg.inputs, (copy(M), copy(q), copy(u0)))
    fill!(M, NaN)
    fill!(q, NaN)
    fill!(u0, NaN)
    return LinearComplementaritySolution([2.5, 0.0], nothing, prob, alg, ReturnCode.Success)
end

@testset "CPU benchmark" begin
    @test realpath(Base.active_project()) == realpath(joinpath(@__DIR__, "Project.toml"))
    @test realpath(pkgdir(ComplementaritySolve)) == realpath(joinpath(@__DIR__, ".."))

    fixture = (;
        original_lcp_fixture()..., name = "review_fixture", start = [0.4, 0.4], solve_options = (;),
        alg = InteriorPointMethod(; tolerance = SOLVER_TOL),
        stopping = (; tolerance = SOLVER_TOL),
    )

    @testset "Identical inputs for warm-up and samples" begin
        alg = RecordingSolver([])
        case = (; fixture..., alg)
        summary = AccuracySummary()
        benchmark = lcp_benchmark(case, summary; require_accuracy = true)
        tune!(benchmark)
        @test length(run(benchmark; samples = 3)) == 3
        @test length(alg.inputs) >= 4
        @test all(==((fixture.A, fixture.q, fixture.start)), alg.inputs)
        @test summary.accepted
        @test summary.residual == 0.0
    end

    @testset "IPM success with a large independent residual" begin
        summary = AccuracySummary()
        trial = run(lcp_benchmark(fixture, summary); samples = 2)
        @test length(trial) == 2
        @test summary.retcodes == Set([ReturnCode.Success])
        @test summary.residual ≈ 3.8
        @test summary.solution_error ≈ 2.1
        @test !summary.accepted
        suite = @test_logs (:warn, r"unranked") benchmark_suite((fixture,))
        @test isempty(suite["lcp"])
        @test_throws ErrorException run(
            lcp_benchmark(fixture, AccuracySummary(); require_accuracy = true); samples = 1
        )
    end

    @testset "Worst residual across solution columns" begin
        case = (; fixture..., reference = repeat(fixture.reference, 1, 2))
        sol = (; u = [2.5 0.4; 0.0 0.4], retcode = ReturnCode.Success)
        @test lcp_accuracy(case, sol).residual ≈ 3.8
        @test !lcp_accuracy(case, sol).accepted
    end

    @testset "AirspeedVelocity CPU entry point" begin
        suite = SUITE["lcp"]
        @test haskey(suite, "pgs_small")
        @test length(run(suite["pgs_small"]; samples = 2)) == 2
        for name in ("pgs_original_in_place", "pgs_original_out_of_place")
            @test haskey(suite, name)
            @test length(run(suite[name]; samples = 2)) == 2
        end
    end
end
