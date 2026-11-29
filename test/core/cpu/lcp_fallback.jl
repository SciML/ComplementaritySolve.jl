using ComplementaritySolve, LinearAlgebra, Test
using CommonSolve: solve
using ComplementaritySolve.SciMLBase: ReturnCode

struct ViewOnlySolver <: ComplementaritySolve.AbstractComplementarityAlgorithm end

function ComplementaritySolve.__solve(
        prob::LCP{false, false}, alg::ViewOnlySolver,
        ::SubArray, M::SubArray, q::SubArray
    )
    return LinearComplementaritySolution(-(M \ q), nothing, prob, alg, ReturnCode.Success)
end

@testset "Per-column fallback" begin
    @testset "Extension dispatch on views" begin
        M = [2.0 0.0; 0.0 4.0]
        expected = reshape(collect(1.0:16.0), 2, 8)
        q = -M * expected
        prob = LCP{false}(M, q, zeros(size(expected)))
        sol = solve(prob, ViewOnlySolver(); verbose = false)
        @test sol.retcode == ReturnCode.Success
        @test sol.u == expected
        @test maximum(abs, min.(sol.u, M * sol.u + q)) == 0.0
    end

    @testset "Allocations with a shared dense matrix" begin
        n, columns = 200, 8
        M = Matrix(2.0I, n, n)
        q = fill(-2.0, n)
        prob = LCP(M, q, zeros(n, columns))
        single = @views LCP(prob.M[:, :, 1], prob.q[:, 1], prob.u0[:, 1])
        alg = PGS()

        solve(single, alg; verbose = false)
        sol = solve(prob, alg; verbose = false)
        @test sol.retcode == ReturnCode.Success
        @test all(==(1.0), sol.u)

        single_bytes = @allocated solve(single, alg; verbose = false)
        fallback_bytes = @allocated solve(prob, alg; verbose = false)
        # Allow the initial type probe, one solve per column, and overhead up to one matrix.
        budget = (columns + 1) * single_bytes + sizeof(M)
        @test fallback_bytes <= budget
    end
end
