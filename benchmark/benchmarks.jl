using BenchmarkTools, ComplementaritySolve, LinearAlgebra, StableRNGs
using CommonSolve: solve
using ComplementaritySolve.SciMLBase: ReturnCode, successful_retcode

const RESIDUAL_TOL = 1.0e-6
const SOLVER_TOL = 1.0e-8

function fresh_problem(case)
    return LinearComplementarityProblem{case.inplace}(
        copy(case.A), copy(case.q), copy(case.start)
    )
end

function lcp_accuracy(case, sol)
    z = sol.u
    size(z) == size(case.reference) || throw(DimensionMismatch("unexpected solution shape"))
    w = case.A * z .+ case.q
    residual = maximum(abs, min.(z, w))
    solution_error = maximum(abs, z .- case.reference)
    accepted = successful_retcode(sol.retcode) &&
        isfinite(solution_error) && residual <= RESIDUAL_TOL
    return (; sol.retcode, residual, solution_error, accepted)
end

mutable struct AccuracySummary
    retcodes::Set{ReturnCode.T}
    residual::Float64
    solution_error::Float64
    accepted::Bool
end

AccuracySummary() = AccuracySummary(Set{ReturnCode.T}(), 0.0, 0.0, true)

function record_accuracy!(summary, case, sol, require_accuracy)
    accuracy = lcp_accuracy(case, sol)
    push!(summary.retcodes, accuracy.retcode)
    summary.residual = max(summary.residual, accuracy.residual)
    summary.solution_error = max(summary.solution_error, accuracy.solution_error)
    summary.accepted &= accuracy.accepted
    if require_accuracy && !accuracy.accepted
        error("$(case.name) failed the CPU accuracy check (limit $RESIDUAL_TOL): $accuracy")
    end
    return accuracy
end

function lcp_benchmark(case, summary; require_accuracy = false)
    (; alg, solve_options) = case
    return @benchmarkable(
        sol = solve(problem, $alg; $solve_options...),
        setup = (problem = fresh_problem($case); sol = nothing),
        teardown = (record_accuracy!($summary, $case, sol, $require_accuracy)),
        evals = 1,
    )
end

function original_lcp_fixture()
    return (; A = [2.0 1.0; 1.0 2.0], q = [-5.0, 6.0], reference = [2.5, 0.0], inplace = true)
end

function ipm_review_case()
    return (;
        original_lcp_fixture()..., name = "ipm_review_diagnostic", start = [0.4, 0.4],
        alg = InteriorPointMethod(; tolerance = SOLVER_TOL), solve_options = (;),
        stopping = (; tolerance = SOLVER_TOL),
    )
end

function lcp_cases()
    rng = StableRNG(123)
    A = [2.0 1.0; 1.0 2.0]
    q = [-5.0, -6.0]
    reference = [4 / 3, 7 / 3]
    small = (; A, q, reference, start = zeros(2), inplace = true)
    original = (; original_lcp_fixture()..., start = rand(StableRNG(0), 2))
    pgs = (; alg = PGS(; tol = SOLVER_TOL), solve_options = (;), stopping = (; tol = SOLVER_TOL))
    nonlinear_tolerances = (; abstol = SOLVER_TOL, reltol = 0.0)

    # Construct q from a known complementary pair for the dense positive definite case.
    n = 200
    R = rand(rng, n, n)
    A_big = R' * R + n * I
    z_big = rand(rng, n)
    z_big[1:2:end] .= 0
    w_big = zeros(n)
    w_big[1:2:end] .= 1
    big = (; A = A_big, q = w_big - A_big * z_big, reference = z_big, start = zeros(n), inplace = true)
    columns = (; A, q, reference = repeat(reference, 1, 8), start = rand(rng, 2, 8), inplace = true)

    return (
        (;
            small..., name = "bokhoven_small_v2", alg = BokhovenIterativeAlgorithm(),
            solve_options = nonlinear_tolerances, stopping = nonlinear_tolerances,
        ),
        (; small..., pgs..., name = "pgs_small_v2"),
        (;
            small..., name = "rpsor_small_v2", alg = RPSOR(; ω = 1.0, ρ = 0.1, tol = SOLVER_TOL),
            solve_options = (;), stopping = (; tol = SOLVER_TOL), allow_accuracy_failure = true,
        ),
        (;
            small..., name = "interior_point_small_v2", alg = InteriorPointMethod(; tolerance = SOLVER_TOL),
            solve_options = (;), stopping = (; tolerance = SOLVER_TOL),
        ),
        (; big..., pgs..., name = "pgs_200_v2"),
        (;
            columns..., pgs..., name = "pgs_columns_v2", solve_options = (; verbose = false),
        ),
        (; original..., pgs..., name = "pgs_original_in_place"),
        (; original..., pgs..., name = "pgs_original_out_of_place", inplace = false),
        (;
            original..., name = "nonlinear_original_out_of_place", inplace = false,
            alg = NonlinearReformulation(),
            solve_options = nonlinear_tolerances, stopping = nonlinear_tolerances,
        ),
    )
end

function report_lcp(case; samples = 100)
    summary = AccuracySummary()
    trial = run(lcp_benchmark(case, summary); samples)
    status = summary.accepted ? "accepted" : "failed (unranked)"
    retcodes = join(sort!([string(code) for code in summary.retcodes]), ", ")
    @info "CPU warm end-to-end solve" name = case.name status minimum_ns = minimum(trial).time stopping = case.stopping residual_tolerance = RESIDUAL_TOL retcodes residual = summary.residual solution_error = summary.solution_error
    return summary
end

function benchmark_suite(cases)
    suite = BenchmarkGroup(["CPU"])
    suite["lcp"] = BenchmarkGroup()
    for case in cases
        sol = solve(fresh_problem(case), case.alg; case.solve_options...)
        summary = AccuracySummary()
        required = !get(case, :allow_accuracy_failure, false)
        accuracy = record_accuracy!(summary, case, sol, required)
        if accuracy.accepted
            suite["lcp"][case.name] = lcp_benchmark(case, summary; require_accuracy = true)
        else
            @warn "CPU solve failed the accuracy check and is unranked" name = case.name stopping = case.stopping residual_tolerance = RESIDUAL_TOL accuracy
        end
    end

    small = first(cases)
    suite["construct"] = BenchmarkGroup()
    suite["construct"]["lcp"] = @benchmarkable LinearComplementarityProblem(
        $(small.A), $(small.q), $(small.start)
    )
    return suite
end

if abspath(PROGRAM_FILE) == @__FILE__
    foreach(report_lcp, lcp_cases())
    report_lcp(ipm_review_case(); samples = 2)
else
    const SUITE = benchmark_suite(lcp_cases())
end
