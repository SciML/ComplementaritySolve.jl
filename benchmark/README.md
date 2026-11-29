# CPU LCP benchmarks

From the repository root, install the benchmark dependencies and bind the package to
this checkout. Run the benchmark directly to report results or run the regression tests.

```sh
julia --startup-file=no --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --startup-file=no --project=benchmark benchmark/benchmarks.jl
julia --startup-file=no --project=benchmark benchmark/runtests.jl
```

The report shows minimum warm end-to-end solve time in nanoseconds, solver stopping
controls, return codes, and the worst complementarity residual and analytical solution
error across samples and solution columns. The benchmark copies the inputs and constructs
the problem before each sample. Each timed call includes any setup internal to
`solve`, and the accuracy checks run after the timer.

A solve passes when its return code indicates success and the independently computed
residual `‖min.(z, A*z + q)‖∞` is at most `1e-6`. The standalone report includes failed
rows for diagnosis. AirspeedVelocity suite setup fails when a required row misses the
initial accuracy check. The known RPSOR failure is optional and produces a warning.
Every timed suite row must meet the same threshold on every sample. This suite is CPU-only.

The original two-variable workload runs in both problem modes. The standalone IPM
review diagnostic reports the outcome from the review starting point. A deterministic
test solver exercises the accuracy gate with a known bad solution and a successful
return code.

The `_v2` keys identify solve rows with changed inputs, stopping controls, or sampling
rules. Compare timings across revisions using the same benchmark definition and matching
keys.
