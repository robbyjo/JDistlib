# JDistLib correctness and performance audit, December 3, 2026

The starting revision was `d1aa9cf2ed12314452e63aff9b44f2562658f2d1`. The audit exercised the Java library, model runner, packaged distributions and optional accelerator providers. The regression tests cover numerical boundaries, accepted and rejected solver steps, sampling state, and CPU/device agreement.

## Correctness findings

| Area | Corrections |
| --- | --- |
| Distributions | Categorical queries combine duplicate atoms and retain small survival probabilities. Empirical densities distinguish nearby observations. Poisson-binomial probabilities retain log tails after ordinary probabilities underflow. Uniform probabilities handle intervals whose width overflows. Multivariate batches validate covariance dimensions and reuse a factorization. |
| Extreme values | Gumbel, GEV, Fréchet, Rayleigh and order statistics retain representable quantiles and log probabilities below ordinary probability range. |
| Multiple testing | Šidák and Holm–Šidák retain finite log adjustments. Weighted tests handle very different positive weights. Weighted Holm sums the remaining weights from the end of the ordered family. The Benjamini–Yekutieli harmonic correction terminates at the maximum declared family size. |
| Sampling and utilities | Full-population samples can be read in blocks. An invalid destination or an incomplete Mersenne Twister checkpoint leaves the prior state intact. Indexed sorts preserve payload alignment for signed keys. Repeats, sequences, products, and empty-array operations have regression coverage. |
| Inference and finance | Fixes cover autodiff division, cancellation during warmup, retained-draw indices, checkpoint transition counts, stuck-chain diagnostics, empirical quantiles, and finite-grid support. Panjer recursion initializes aggregate zero mass from the count probability-generating function and checks the supplied zero probability. |
| Linear algebra | Fixes cover sparse Cholesky ordering, scaled factors and solves, shape overflow, saturated logistic gradients, and BLAS zero-coefficient handling. Regressions exercise Java, native CPU, CUDA, OpenCL and Vulkan paths. |

Two changes can affect reproducibility in callers. The permutation utility now uses an unbiased Fisher–Yates shuffle, which can produce a different permutation from the same seed. An empirical point mass now counts observations equal to the query, so callers that need a neighborhood around an observation should request an interval.

## Build and regression checks

On Windows, JDK 21 and JDK 25 each passed the full Gradle check. Each run counted 570 core tests and 27 accelerator-provider tests with zero skips, failures or errors. Both builds validated 92 JDistLib and Stan models and ran the packaged CLI and all-in-one JAR smoke checks. JDK 21 also generated Javadoc. The core compiler targeted Java 8. Linux measurements used the Java CPU backend. Device parity checks ran on Windows.

The Student-t quantile regression fixture now evaluates negative powers-of-two probabilities and differences of log quantiles, matching its original R expressions. The existing tolerances are retained and NaNs fail the comparisons.

## Independent numerical checks

R 4.6.1 generated 153,600 reference values across 15 distribution families and 150 workloads. The existing discrepancy screen identified the same 584 noncentral-beta CDF differences before and after the changes. The independent Poisson-mixture calculation at 80 and 120 decimal digits favored Java on every flagged row. Its maximum Java relative probability error was below `1.6e-14`. The discrepancy file had SHA-256 `1e4dda8004caa1f9ef8c56d7ba1d55030cc160bf9c7c993754be61dc627633ac`. [Reference harness](../benchmarks/audit/README.md)

## Linux CPU benchmarks

The benchmark uses synthetic data on Linux x86-64 with an Intel Xeon CPU at 2.00 GHz and OpenJDK 21.0.13.1. Each workload runs alone in a fresh JVM with a 256 MiB heap and two active processors. The harness calibrates batch size, warms up for five batches, and measures nine. Each table entry is the median of three JVM medians. Baseline and candidate runs alternate order across rounds. Every workload produced the same printed checksum on both builds. [Benchmark source](../benchmarks/audit/AuditWorkloads.java)

| Workload, one measured operation | Baseline ms | Revised ms | Speedup |
| --- | ---: | ---: | ---: |
| 256 sets of density, CDF and quantile queries on one 1,024-outcome categorical distribution | 128.344 | 0.0654 | 1,962× |
| 128 Poisson-binomial draws with 512 trials each | 15.212 | 1.094 | 13.9× |
| Discrete Benjamini–Hochberg step-down thresholds for 256 tests on 64 support points | 71.101 | 0.521 | 137× |
| RK45 decay integration with 16 coordinates and 1,000 output times | 1.646 | 0.904 | 1.82× |
| Sparse Cholesky factorization of a 4,096-row tridiagonal matrix | 326.092 | 21.180 | 15.4× |

The categorical timing amortizes preparation over repeated queries. The discrete FDR timing reflects a shared support. The Cholesky timing includes ordering and factorization. Results depend on the support, sparsity pattern, dimensions and hardware. Across fresh JVMs the revised Cholesky workload ranged from 19.0 to 40.7 ms. [All 30 process medians and checksums](../benchmarks/audit/linux-workloads-2026-12-03.csv)

The baseline core JAR SHA-256 was `6d6dff5b9c6e7615e82415d1069cefb5981c72f1fa5d6ce2f2babf9187507f01`. The revised JDK 21 JAR SHA-256 was `2f3d109d3f9442dd51387e8fda597676917c96907ff993f5350a8756816e6ea2`.

To reproduce, compile the harness on the classpath of either core JAR and run the following for each baseline and candidate JAR from the directory containing the compiled harness.

```sh
javac -cp "$jar" AuditWorkloads.java
for workload in categorical poisson dbh ode cholesky; do
    java -Xms256m -Xmx256m -XX:ActiveProcessorCount=2 -cp ".:$jar" AuditWorkloads "$workload"
done
```
