# JDistlib 0.10.9

Smoothing-spline interval searches could overflow integer indices when callers
supplied very large knot arrays. The search now checks each forward step
against the remaining interval before adding it and computes bisection
midpoints from the bracket width. This incorporates
[R r91116](https://svn.r-project.org/R/!svn/rvr/91116/trunk/src/appl/interv.c)
([PR#19424](https://bugs.r-project.org/show_bug.cgi?id=19424)).

The regression uses a virtual sequence of 1.5 billion knots to cover both
overflow paths and the right boundary without allocating a large array.
The public API and Java 8 bytecode compatibility are unchanged.

The clean local release build on JDK 21 passed all 603 tests, with zero
failures, errors, or skips, and validated 92 model scripts. All six release
JARs report version 0.10.9 and contain Java 8-compatible JDistlib classes.

## Downloads

The GitHub release provides `jdistlib-all-0.10.9.jar`, the stable
`jdistlib-all.jar` alias and `SHA256SUMS`.

## Previous release: JDistlib 0.10.8

Two noncentral quantile searches could run indefinitely on valid inputs.
JDistlib now stops bisection when its midpoint rounds to either endpoint.
This fixes noncentral t quantiles near zero and noncentral chi-square quantiles
in the subnormal range. Regression tests cover all seven upstream examples,
including an upper-tail input on the log scale.
[R r91031](https://svn.r-project.org/R/!svn/rvr/91031/trunk/src/nmath/qnt.c)
and [R r91035](https://svn.r-project.org/R/!svn/rvr/91035/trunk/src/nmath/qnchisq.c).

## Faster distribution queries

* A Zipf quantile search computes its harmonic normalizer once for all CDF
  probes. A batch of 32 quantiles at `N = 4096` and `s = 1.1`, spanning both
  tails and both probability scales, fell from 77.5 ms to 30.8 ms (2.51×).
* The noncentral chi-square log lower CDF reuses its upper-tail mixture in the
  far right tail. A batch of 256 queries 9–12 standard deviations above the
  mean fell from 7.38 ms to 3.54 ms (2.09×).

These timings are medians over three fresh JVMs per build on a Windows
Core i9-9900K with JDK 21. All 3,700 Zipf quantiles and 1,920 noncentral
chi-square CDF values in the comparison matched the pre-optimization build
bit for bit. [Workloads and timing results](https://github.com/robbyjo/JDistlib/blob/v0.10.8/benchmarks/audit/README.md#december-7-2026-performance-audit).

## Downloads

The GitHub release provides the Java 8-compatible `jdistlib-all-0.10.8.jar`,
the stable `jdistlib-all.jar` alias and `SHA256SUMS`.

## Previous release: JDistlib 0.10.7

JDistlib 0.10.7 improves probability calculations, inference, and accelerated
linear algebra, and reduces repeated work in distribution queries, sampling,
ODE integration, and sparse factorization. The release also includes the
interval, weighted-tail, and truncated-Gaussian APIs added since 0.10.6.

## Numerical and runtime fixes

* Preserve small and log probabilities in categorical, Poisson-binomial,
  uniform, extreme-value, order-statistic, and finite-grid distributions.
* Correct log-scale Šidák adjustments, weighted Holm remaining-family sums,
  extreme positive weights, and large declared family sizes.
* Correct signed indexed sorting, vector operations, full-population sampling
  in blocks, and incomplete random-engine checkpoint recovery.
* Correct cancellation metadata, retained-draw indices, checkpoint transition
  counts, stuck-chain diagnostics, and extreme-scale automatic derivatives.
* Correct scaled QR, LU, and LDL solves, matrix dimension overflow,
  zero-coefficient BLAS operations, saturated logistic gradients, and Vulkan
  transcendental limits across the applicable Java and native providers.

## APIs added since 0.10.6

* Scalar interval and log-interval probabilities, interval-censored
  likelihoods, and conditional distributions.
* Checked weighted chi-square upper tails and weighted ACAT for ordinary
  and log p-values.
* Box-truncated multivariate Gaussian densities and independent samples,
  with log normalization and proposal acceptance diagnostics.

## Performance and validation

Matched Linux CPU measurements across three fresh JVMs per build found
approximately 1,962× faster repeated categorical queries, 137× faster discrete
FDR thresholds, 15.4× faster sparse Cholesky factorization, 13.9× faster
Poisson-binomial sampling, and 1.82× faster RK45 integration. All five workloads
produced matching checksums. These timings depend on the workload and hardware.
The audit report records inputs, methodology, and raw results.

The audit passed all 597 tests on both JDK 21 and JDK 25, with zero skips,
failures, or errors, and validated 92 model scripts. A 153,600-value comparison
against R produced the same 584 noncentral-beta CDF differences before and
after the changes. Independent 80- and 120-digit calculations favored
JDistlib on every flagged value, with maximum relative probability error
below 1.6e-14.

The clean v0.10.7 release build passed all 67 tasks and 597 tests, with
zero skips, failures, or errors. All six release JARs report version 0.10.7,
and their JDistlib classes use Java 8 bytecode.

## Compatibility and downloads

The corrected Fisher–Yates shuffle can produce a different permutation from
the same seed. Empirical point masses now count observations equal to the
query, so callers requiring a neighborhood should request an interval.

Compiled classes target Java 8. The GitHub release includes
`jdistlib-all-0.10.7.jar`, the stable `jdistlib-all.jar` alias, and
`SHA256SUMS`. The source tag also supports native-free core and modular
provider builds.

[Audit report](https://github.com/robbyjo/JDistlib/blob/v0.10.7/docs/NUMERICAL_AUDIT_2026-12-03.md)
and [raw Linux timings](https://github.com/robbyjo/JDistlib/blob/v0.10.7/benchmarks/audit/linux-workloads-2026-12-03.csv).

## Previous release: JDistlib 0.10.6

JDistlib 0.10.6 fixes bandwidth selection at small bin counts and complex
tangent for large imaginary arguments, preserving the public API and Java 8
bytecode compatibility.

* R [r90955](https://svn.r-project.org/R/!svn/rvr/90955/trunk/src/library/stats/R/bandwidths.R)
  / [PR#19351](https://bugs.r-project.org/show_bug.cgi?id=19351): retain the
  terminal bin and fold its maximum pair distance into the last count.
  UCV, BCV, SJ-ste, and SJ-dpi accept the valid small-bin endpoint cases.
* R [r90957](https://svn.r-project.org/R/!svn/rvr/90957/trunk/src/main/complex.c)
  / [PR#19327](https://bugs.r-project.org/show_bug.cgi?id=19327) highlights
  platform failures for large finite imaginary arguments to complex tangent.
  Java and Stan now share a scaled calculation that retains tiny real parts
  and returns the analytic infinite limits; Stan derivatives are scaled too.

Regressions assert exact unordered pair counts for both upstream sample sizes,
finite bandwidths for all four selectors, direct Java and Stan complex values,
and analytic large-argument gradients. The release includes the versioned
all-in-one JAR, stable `jdistlib-all.jar` alias, and `SHA256SUMS`.

The clean local release gate passed all 66 tasks and 541 tests with no failures,
errors, or skips. It validated 92 model scripts and all five compute backend
descriptors; the unified JAR reports version 0.10.6 and Java 8 class version 52.

## Previous release: JDistlib 0.10.5

JDistlib 0.10.5 completes the tagged R 4.6.2 `src/nmath` delta and fixes exact
Kendall upper-tail probabilities at floating-point boundaries. It preserves the
0.10 public API and Java 8-compatible bytecode.

## Exact Kendall tails

R revision 90891 / PR#19319 changed exact Kendall tests to clamp cumulative
probabilities and obtain upper tails through distribution symmetry. JDistlib's
former lower-tail calculation could exceed one by a few ulp, and subtracting it
from one could therefore produce a negative probability or erase a very small
positive tail. `Kendall.cumulative` now sums the shorter symmetric tail for
ordinary and log probabilities. Regressions cover exact full support and the
one-permutation upper tails for permutation sizes 18 and 20.

## R 4.6.2 tagged delta

The release also includes the audited five-file R 4.6.1-to-4.6.2 `src/nmath`
delta. In particular, Bessel J uses R's asymptotic path above the historical
`1e5` argument cutoff through `1e24`, including arguments above
`Integer.MAX_VALUE`. The historical R 4.6.1 corpus remains unchanged; a
version-gated R 4.6.2 generator and focused Java regression class preserve the
tagged-release provenance.

## Compatibility and artifacts

The GitHub release provides the versioned all-in-one JAR, the stable
`jdistlib-all.jar` alias, and `SHA256SUMS`. Native-free and modular builds remain
available from the source tag and dependency-managed publication flow. The
release gate builds every module, runs the complete test and CLI smoke suite,
validates model scripts and website catalogs, checks release manifests, and
rejects SNAPSHOT artifacts. The clean local 0.10.5 release gate passed all 66
tasks and 539 tests with no failures, errors, or skips, validated all 92 model
scripts, and detected all five configured compute backends in the unified JAR.

## Previous release: JDistlib 0.10.4

JDistlib 0.10.4 is a focused R-devel compatibility and provenance release for
extreme Bessel Y orders. It preserves the 0.10 public API and Java 8-compatible
bytecode.

## R-devel Bessel Y boundary

R revision 90697 made large negative non-integer `besselY` orders return `NaN`
with a warning rather than reaching an undersized work buffer. JDistlib's
existing public J/Y recursion was already safe: its positive-order `1e7` guard
is reached before allocating a recurrence array. The post-R-4.6.1 regression
suite now covers both upstream fractional-order cases and negative infinity,
and the implementation comment and upstream ledger record the exact revision.

## Compatibility and artifacts

The release keeps all distribution and inference APIs unchanged. The GitHub
release provides the versioned all-in-one JAR, the stable `jdistlib-all.jar`
alias, and `SHA256SUMS`; native-free and modular builds remain available from
the source tag and dependency-managed publication flow. The release gate builds
every module, runs the complete test and CLI smoke suite, validates all model
scripts and website catalogs, checks release manifests, and rejects SNAPSHOT
artifacts. The clean local 0.10.4 release gate passed all 66 tasks and 537 tests
with no failures, errors, or skips; the unified-JAR smoke detected all five
configured compute backends.

## Previous release: JDistlib 0.10.3

JDistlib 0.10.3 makes the existing Stan/JDM modeling frontend directly runnable
from the executable JAR and adds a file-driven finite-model RJMCMC workflow.
It also incorporates the latest relevant R-devel safety fixes, adds a searchable
scientific citation catalog, and makes the optional GPU runtime requirements
explicit.

## Executable inference and model-space sampling

The command line now uses an explicit `--run` mode for inference while
preserving the historical three-argument Stan/JDM-to-Java source generator.
Runnable models can bind multiple named JSON files, numeric CSV or TSV columns,
and literal values; execute constrained NUTS; and write draws, generated
quantities, and diagnostics. Input validation rejects duplicate bindings,
unknown names, malformed columns, and incompatible dimensions before sampling.

The new `--sampler rjmcmc --model-space` path reads a finite model family from a
JSON manifest. It supports paired Normal add/drop proposals, per-chain seeds and
sampling controls, fingerprinted checkpoint/resume, model and inclusion
diagnostics, and tabular output. The worked eight-model subset-selection example
matches the existing Java example and is independently checked with normalized
model densities and analytic Gaussian evidence.

## Numerical compatibility and safety

Post-R-4.6.1 compatibility now includes R r90571 and r90618: modified Bessel I
and K reject absolute orders above `1e9` before integer conversion or work-array
allocation, including huge negative and infinite orders. Bessel J deliberately
retains JDistlib's safer historical `1e7` limit. R r90606 is also reflected:
smoothing-spline prediction consistently rejects negative derivative orders for
both interpolation and extrapolation instead of permitting invalid indexing or
path-dependent results.

## Documentation, compatibility, and artifacts

The website now has a client-side searchable catalog of 53 primary references
linked from the features they support. GPU documentation distinguishes bundled
Java/JNI libraries from system prerequisites: CUDA requires Toolkit 12.6 with
NVRTC and a compatible NVIDIA driver, OpenCL requires a vendor runtime with FP64,
and Vulkan requires a loader, vendor driver, and `shaderFloat64` support.

This release preserves Java 8-compatible bytecode and the existing public
distribution APIs. The GitHub release provides the versioned all-in-one JAR, the
stable `jdistlib-all.jar` alias, and `SHA256SUMS`; native-free and modular builds
remain available from the source tag and dependency-managed publication flow.
The release gate builds every module, runs the complete test and CLI smoke suite,
validates all 92 model scripts and website catalogs, checks release manifests,
and rejects SNAPSHOT artifacts. The clean local release build passed 537 tests
with no failures, errors, or skips; the unified-JAR smoke detected all five
configured compute backends.

## Previous release: JDistlib 0.10.2

JDistlib 0.10.2 completes the remaining numerical audit of the probability,
statistics, inference, solver, accelerator, and random-engine layers. The
release fixes confirmed issues found through R 4.6.1 comparisons, R package
references, independent identities, and 80-digit high-precision adjudication.

The audit covers 30,710 scalar density/CDF/quantile values across 36 families,
10,905 copula, multivariate, finance and compound-count values, 2,076 math and
normality references, and 51 inference references. The checked fixtures and
reproduction commands are in `docs/REMAINING_COMPONENTS_AUDIT_2026-09-08.md`
and `benchmarks/audit2/`.

Measured improvements are workload-specific: bandwidth selection improved by
about 150–479x over the previous Java implementation, compound-count CDFs by
about 33–79x, scalar inverse routines by 46–106x, and long-chain diagnostics
by 2.26x. Corrected Gaussian density is about 5% slower in the measured case,
Student-t copula CDF remains slower than R, and beta-binomial CDF and
positive-normal quantiles remain slower than vectorized R. The reports preserve
those limitations instead of presenting a universal speed claim.

The release also corrects WELL44497b and CMWC4096 initialization, recurrence,
bounded draws, Gaussian generation, cloning and serialization. Their corrected
seeded streams change; old incompatible serialized states are rejected. The
Mersenne Twister core streams are unchanged.

The full Gradle check and Javadoc build passed 514 tests; 8 CUDA tests were
skipped because CUDA was unavailable, while native CPU, OpenCL and Vulkan
provider tests passed. The all-in-one JAR smoke check detected four backends.

## Previous release: JDistlib 0.10.1

JDistlib 0.10.1 completes native reusable sparse-Cholesky support across the
optional compute providers. CUDA, OpenCL, and Vulkan now perform FP64 and FP32
numeric factorization, refactorization, log-determinant evaluation, and
multi-right-side solves in retained provider buffers. A shared host-side
symbolic plan determines the fill pattern and permutation without densifying
the matrix.

GPU refactorization is transactional: rejected non-positive-definite numeric
updates leave the previous factor usable. Execution plans distinguish the
host-side symbolic analysis from provider-resident numeric work, and immutable
`dcsrpotrf`/`scsrpotrf` results retain the deterministic Java representation.

The existing oneMKL PARDISO path now uses persistent ABI-safe handle and
permutation storage, enables CSR matrix checking, and has broader regression
coverage for factor reuse and rollback. OpenBLAS itself has no sparse-direct
solver; when SuiteSparse CHOLMOD 5 or later is installed, JDistlib pairs it
with the OpenBLAS provider for minimum-degree FP64/FP32 prepared factors.
Natural ordering and installations without CHOLMOD retain the portable path.

The release gates exercise symbolic fill, FP64/FP32 solves, multiple right
sides, successful refactorization, rejected-refactor rollback, capability and
execution reporting, and a nontrivial oneMKL PARDISO sparse benchmark. All
changes preserve the 0.10.0 API and Java 8-compatible bytecode.

## Previous release: JDistlib 0.10.0

JDistlib 0.10.0 turns the optional accelerator layer into a reusable
backend-neutral linear-algebra engine for downstream statistical, graphical-
model, and scientific libraries. Matching FP64 and FP32 contracts cover
strided Level-1 operations; row-major GEMV, GEMM, symmetric updates and
triangular solves; no-copy matrix regions with explicit offsets and leading
dimensions; and batched GEMM, Cholesky, and LU entry points.

Reusable dense factors now include Cholesky, partial-pivoted LU,
symmetric-indefinite LDL', column-pivoted QR, ordinary and generalized
symmetric eigendecomposition, and thin SVD. Factor objects expose solves,
rank or pivot metadata, and determinant information where applicable. The
generalized eigen path uses an SPD metric, while portable reference
implementations preserve the API when a provider does not export a native
routine.

Sparse support now spans CSR matrix-vector, matrix-dense, and canonical
CSR-by-CSR multiplication; transposed and unit-diagonal sparse triangular
solves; and ordered sparse Cholesky. Prepared sparse factorizations separate
symbolic analysis from repeatable numeric refactorization. The oneMKL provider
can use PARDISO for this reusable path, while every installation retains a
checked portable implementation.

Prepared FP64 and FP32 dense handles retain a fixed operand for repeated or
batched products. Native CPU handles use the selected CBLAS runtime, and CUDA,
OpenCL, and Vulkan handles retain provider buffers instead of retransferring
the fixed matrix for each call. Expanded capability and execution-plan records
identify the selected backend, hardware, native support, and portable
fallbacks rather than implying that every operation executes on the device.

The native CPU module dynamically supports either oneMKL or OpenBLAS without
making either library mandatory. LAPACKE exports are used for supported dense
factorizations when available. The native-free Java CPU implementation remains
the deterministic reference and the all-in-one JAR continues to operate when
no native CPU or GPU runtime is installed.

Provider parity, mixed 1x1/2x2 LDL' pivots, matrix regions, batching, prepared
operands, sparse multiplication/solves, factor reuse, capability reporting,
packaging, JavaDoc, and the complete 92-model script catalog are release-gated.
All additions preserve existing APIs and Java 8-compatible bytecode.

## Previous release: JDistlib 0.9.1

JDistlib 0.9.1 adds a production-oriented sparse subset RJMCMC path for a large
candidate universe with a small active model. `SparseSubsetState` stores sorted
integer candidate indices instead of a fixed-width model bit mask, while
`SparseSubsetTarget` enforces an independent maximum-active bound. Exact
add/drop/swap calculations retain state-dependent forward and reverse candidate
probabilities, coefficient birth densities, and boundary-dependent move
selection probabilities.

Extremely long chains can run as bounded segments and resume during either
warmup or retained sampling. The checksummed portable checkpoint contains the
sparse state, current normalized log joint, exact random stream, global warmup
target and adaptation, 64-bit counters, move statistics, and online model-size,
inclusion, coefficient, and common-parameter moments. Draw segments and
checkpoints are flushed, forced, and atomically installed in a deterministic
order so interruption recovery can replay the same segment safely.

The new residual-informed candidate proposal uses repeated `X'v` scores with a
uniform mixture that preserves support for every inactive candidate. CUDA and
OpenCL providers can keep the prepared feature matrix resident on device; CPU
remains the reference implementation and Vulkan uses the CPU fallback for this
primitive. Accelerator parity and exact split/resume tests cover interrupted
warmup, corrupt or incompatible checkpoints, and 17,000-candidate states.

A complete public-data analysis downloads the processed GSE93272 Affymetrix
study from GEO, applies an outcome-blind 17,000-gene preparation, and fits a
normalized Gaussian subject random-intercept model with age, sex, batch, and RIN
covariates. The compiled Java example, Bioconductor preparation script, and
website tutorial cover priors, GPU measurement, multiple-chain review,
reboot-safe operation, and scientific limitations. The MCMC learning center
links the example directly.

Release downloads now include both the versioned all-in-one JAR and a stable
`jdistlib-all.jar` alias. Website download buttons use GitHub's latest-release
redirect, and runnable source-tree documentation uses version-independent
classpath wildcards, preventing the version drift corrected in this release.

All additions preserve the Java 8 bytecode target and existing APIs.

## Previous release: JDistlib 0.9.0

JDistlib 0.9.0 completes the probability-first finance and options roadmap
without turning the library into a market-data, instrument-management, pricing,
or execution system. The development surface after 0.9.0 also completes every
additive finance follow-up recorded in `TODO.md`: tempered-stable and Meixner
laws, multivariate financial families, accelerated checked aggregation,
adaptive transforms and stable tail paths, smooth option-implied recovery,
advanced risk measures, path functionals, and Lévy increment composition.
`AdvancedFinanceExamples` demonstrates the combined workflow.

The new `jdistlib.finance` package starts with explicit
loss/return and upper/lower-tail conventions. It supplies atom-aware VaR and
expected shortfall, partial moments, downside and shortfall measures, expectiles,
stop-loss, call, and put expectations, including caller-owned VaR output arrays
and immutable numerical diagnostics.

Normal, gamma, Poisson, and Student-t objects now expose log characteristic and
cumulant-generating transforms with existence domains. Numerical transform,
cumulant, Fourier-inversion, and normalized Esscher-tilt helpers sit beside a
canonical generalized-hyperbolic/NIG family, variance-gamma mixture law, and a
documented S1 alpha-stable implementation with named S0 conversion, exact normal
and Cauchy reductions, and explicit-stream generation.

Independent convolution, weighted sums, compound sums, products, ratios, and
scenario transformations use a reproducible, strategy-reporting Monte Carlo
fallback. Conditional intervals and iid extrema retain exact distribution
semantics. Delaporte and Polya-Aeppli provide robust compound-count APIs. Copula
coverage adds 90/180/270-degree rotation, survival forms, Joe and BB1 families,
finite-level and asymptotic tail concentration, mixed stress regions, and
tail-weighted likelihoods; ordinary pair fitting and selection recognize the
new families.

The reusable fitting layer supports bounded MLE/MAP objectives, weighted exact,
left/right-censored, and interval observations, numerical covariance estimates,
and caller-defined calibration losses. EVT helpers add GEV MLE/PWM, GPD peaks
over threshold, Hill and Pickands estimators, return levels, bootstrap
uncertainty, mean residual life, and threshold-stability summaries.

Reference Black-Scholes and Bachelier transformations now have checked implied-
volatility inversion with no-arbitrage bounds, bracket, iterations, residual,
and status. `OptionCurve` converts puts through parity, repairs call strips to
bounds, monotonicity, convexity, and terminal conditions, reports every repair,
and returns a normalized atom-aware risk-neutral distribution. Calibration and
MCMC likelihood adapters accept point or bid/ask observations, while posterior
ensembles produce terminal-price, payoff, strike-event, VaR, and expected-
shortfall summaries with MCSE, seed/chain provenance, and an explicit
risk-neutral or physical/predictive label.

Two compiled Java catalogs and two website tutorials cover the new surface.
`FinanceFeatureExamples` demonstrates tails, transforms, heavy-tailed families,
aggregation, dependence, and EVT. `WorkedOptionsTradingExample` validates a call
strip, recovers probabilities, works a covered-call terminal payoff, and keeps a
physical scenario separate from the option-implied measure. Regression coverage
includes reductions, transform domains, seeded reproducibility, curve repair,
normalization, count-law degeneracies, and finance boundary conventions. All
public additions preserve Java 8 bytecode compatibility.

# JDistlib 0.8.5

JDistlib 0.8.5 adds two complementary model-selection paths without changing
the existing sampler contracts or Java 8 bytecode target. The new Java-only
reversible-jump layer represents each model with a named variable-dimensional
state and evaluates a complete normalized log joint. General moves declare
their reverse, forward and reverse auxiliary densities, and log absolute
Jacobian; the sampler adds the boundary-dependent probabilities of selecting
each applicable move. Dimension-matching utilities validate inverse round
trips and reciprocal Jacobians.

The first production RJMCMC workflow targets covariate, feature, and genotype-
locus selection. It supplies add, drop, and swap moves for up to 62 candidates,
prior-matched or warmup-adaptive Gaussian coefficient births, per-model
continuous random walks, and adapters for existing fixed-dimensional JDistlib
samplers. Move schedules and proposal adaptation freeze after discarded
warmup. Ragged draws support tidy CSV export, and checksummed portable
checkpoints retain the exact random stream, model state, move weights, and
component adaptation for deterministic continuation.

RJMCMC diagnostics report posterior model and inclusion probabilities with
ESS, MCSE, and split R-hat, model-transition counts, top-model round trips,
per-direction acceptance and invalid proposals, and coefficient summaries
conditional on presence. Analytical tests verify exact posterior odds,
birth/death and swap reciprocity, nonzero Jacobians, dimension-map inverses,
schedule-independent parallel chains, and exact restart. A complete four-chain
linear-regression example is linked directly from the MCMC learning center and
walks through normalization, add/drop/swap sampling, review, export, and
checkpoint resume.

For models that fit a fixed padded representation, 0.8.5 also adds typed mixed
state spaces, exact finite-discrete Gibbs updates, discrete and continuous-
block Metropolis kernels, hybrid scheduling, and per-kernel diagnostics. Model
assessment now includes pointwise log-likelihood extraction for Java and
compiled scripts, PSIS-LOO with Pareto-k diagnostics and refit fallbacks, WAIC,
paired comparison, predictive stacking, Gaussian projection-predictive forward
selection, and shrinkage ranking by practical-significance probability.

The probability layer adds exact multinomial, Dirichlet-multinomial, and
multivariate-hypergeometric rectangle calculations; error-reporting Dirichlet,
multivariate Laplace, and multivariate power-exponential rectangles; and named
Wishart directional quadratic-form, standardized-trace, determinant, and log-
determinant events. The four-parameter Wiener first-passage density and exact
bias-conditioned inversion RNG are available in Java and compiled model
scripts, with a checked reaction-time model in the executable catalog.

The recommended GitHub artifact remains the self-contained
`jdistlib-all-0.8.5.jar`, containing core JDistlib and the CUDA, OpenCL, and
Vulkan providers with their cross-platform x86-64 Java/JNI dependencies. The
native-free core and small modular accelerator artifacts remain available for
dependency-managed builds. This release preserves existing 0.8 APIs,
deterministic caller-owned random streams, CPU fallback, and Java 8-compatible
class files.

## Previous release: JDistlib 0.8.4

JDistlib 0.8.4 makes GPU-enabled installation a one-download operation and
adds the Vulkan provider that was intentionally deferred from 0.8.3. The
recommended release artifact is now `jdistlib-all-0.8.4.jar`, a standalone
x86-64 JAR containing core JDistlib, CUDA, OpenCL, Vulkan, JTransforms, and all
required Java/JNI binding libraries for Windows, Linux, and macOS. GPU vendor
drivers remain system components. When no compatible GPU runtime is present,
the same artifact retains deterministic CPU operation.

The new Java 8-compatible `jdistlib-vulkan` module uses LWJGL Vulkan 3.3.6 and
shaderc. It selects a compute-capable device with `shaderFloat64`, records the
device and memory capabilities, and implements the same unary vector, AXPY,
dot-product, dense-GEMM, and batched logistic likelihood/gradient contract as
the CUDA and OpenCL providers. Vulkan core GLSL does not guarantee FP64
transcendental overloads, so the provider supplies deterministic range-reduced
double-precision exponential, logarithm, `log1p`, logistic, and hyperbolic
tangent shader routines instead of reducing those operations to float.

Real-device parity tests compare every Vulkan primitive with the CPU reference.
The release candidate passed on an NVIDIA GeForce RTX 2080 through Vulkan 1.4,
including direct provider selection and a standalone hardware smoke. CI hosts
without FP64 Vulkan hardware skip only the device-dependent parity assertions;
CPU fallback and unified-JAR discovery remain mandatory release checks.

The all-in-one build merges the CUDA, OpenCL, and Vulkan service descriptors,
bundles Windows/Linux JCuda JNI libraries and Windows/Linux/macOS x86-64 LWJGL
and shaderc resources, removes conflicting signatures/module descriptors, and
runs a classpath-isolated smoke using no external JARs. On supported hardware
that smoke exercises every detected backend. Its approximately 41 MB size is
the cost of carrying multiple operating-system native runtimes in one file.

Small modular artifacts remain available for Gradle/Maven users and for
applications that require only CPU or one GPU API. The native-free core and all
existing 0.8 APIs remain source- and binary-compatible, deterministic caller-
owned random streams are unchanged, and JDistlib-produced classes remain Java
8 bytecode. Accelerator lint flags are now JDK-version-aware, restoring the
Java 17 CI lane and allowing the downstream Java 8 smoke to exercise both core
and unified artifacts. The GitHub release deliberately exposes the single all-in-one
runtime plus `SHA256SUMS`; source is available from the signed release tag and
JavaDoc remains on the project website.

## Previous release: JDistlib 0.8.3

JDistlib 0.8.3 is a broad Stan-compatibility, numerical-modeling, and modern
inference release. It preserves the complete 0.8 API, deterministic caller-owned
random streams, the native-free core artifact, and Java 8 bytecode.

The source frontend now accepts arbitrary-rank arrays and slicing, vectors,
row-vectors, rectangular matrices, complex values, procedural tuples, immutable
CSR matrices, structured covariance/correlation constraints, and typed
orientation-aware linear algebra. Forward-declared, overloaded, recursive,
container-valued, tuple-valued, external Java, and higher-order functions are
supported within the documented compatibility boundary. Compiled script factors
lower onto reusable thread-local reverse tapes with specialized probability,
matrix, distance, external, and numerical-sensitivity kernels.

Java-native damped-Newton algebraic solving, adaptive Dormand-Prince ODEs,
stiff BDF integration, implicit index-1 DAEs, projected holonomic index-3
mechanics, and one-dimensional quadrature have differentiable script bindings.
Parameter sensitivities propagate through the reusable reverse-mode runtime.
The checked catalog now contains fifty JDistlib model scripts and forty-one
ordinary `.stan` fixtures; every release build validates all ninety-one models.

The inference layer adds full multi-path Pathfinder with retained L-BFGS
curvature, ELBO selection, mixture scoring, Pareto-smoothed importance sampling,
Pareto-k diagnostics, and systematic resampling. Many-short-chain superchains
include basic, rank-normalized, and folded nested R-hat. Coordinated ChEES or
SNAPER adaptive static HMC and auditable adjusted-MCLMC pilot tuning add regular
many-chain and microcanonical alternatives while retaining NUTS as the
conservative default.

Workflow additions include checksummed portable checkpoints, fingerprinted
warmup reuse, arbitrary-function and indicator ESS/MCSE, precision-driven
continuation, factor cost/nonfinite/heap profiling, geometry advice,
machine-readable health policies, compressed selected-column storage,
memory-mapped draws, and generated-quantity sinks.

Optional `jdistlib-cuda` and `jdistlib-opencl` modules provide FP64 vector math,
AXPY, dot products, dense GEMM, and prepared batched likelihood/gradient
evaluation behind a Java 8 service-provider interface. `Compute.AUTO` uses
conservative workload thresholds and deterministic CPU fallback; explicit
GPU/CUDA/OpenCL requests are strict. Java applications configure
`SamplingOptions.backend(...)` and `nutsBackend(...)`; embedding command-line
applications can expose `--compute`, `--nuts-offload`, and `--gpu-nuts`.
Selection is logged and retained with device provenance in `RunManifest`.

The measured RTX 2080 logistic-regression smoke shows why automatic routing is
thresholded: one state was slower than CPU, while resident batches of 4, 16, and
64 reached 3.259x, 7.406x, and 16.665x speedups with maximum likelihood/gradient
error below 3.1e-11. NUTS tree control remains on CPU; forced target offload is
available but explicitly warns that it may be slower. Vulkan is recognized as a
future provider identifier but is not shipped in 0.8.3.

The learning center includes focused container, function, solver, reverse-mode,
complete CSV/JDM MCMC, inference modernization, and GPU acceleration guides.
Release assets include binary, source, and JavaDoc JARs for the core, CUDA, and
OpenCL modules, with SHA-256 checksums.

## Previous release: JDistlib 0.8.2

JDistlib 0.8.2 expanded the versioned Stan-inspired model-script frontend with
scoped scalar locals, control flow, stable scalar mathematics, more than thirty
probability families and RNGs, file-backed data examples, and complete
in-memory, cached, ahead-of-time, and CLI compilation guidance. It added nine
focused models and brought the JDistlib script catalog to fifty programs while
preserving the numerical corrections from 0.8.1 and the complete 0.8.0
inference API.

## Previous release: JDistlib 0.8.1

JDistlib 0.8.1 is a focused correctness release following the 0.8.0 inference
release. It addresses five reports found by cross-checking R Bugzilla against
JDistlib's numerical and `jdistlib.disttest` implementations:

- tied Mood and Ansari-Bradley tests now use the corrected exchangeable-score
  moments from R PR#19013, including the proper one-sided Ansari tails;
- negative half-integer Bessel J and Y orders retain their connection-formula
  terms instead of incorrectly returning zero;
- noncentral-t densities use a direct log-domain hypergeometric representation
  in the cancellation-prone central region identified by R PR#17519;
- Fligner-Killeen tests round centered absolute deviations to seven significant
  digits before ranking by default, with an overload accepting a caller-chosen
  value and `Double.POSITIVE_INFINITY` preserving raw binary64 ranking; and
- fixed-probability negative binomials have explicit infinite-size limits and
  stable asymptotic behavior when finite size is near `Double.MAX_VALUE`.

Regression coverage contains the original Bugzilla examples, corrected R
reference values, affine-invariance checks, log/tail boundaries, and extreme
finite-size sweeps. The complete project check, documentation examples, and 40
model-script validations pass, and produced classes remain Java 8 bytecode.

## Previous release: JDistlib 0.8.0

JDistlib 0.8.0 introduces a separate Bayesian inference layer without changing
the normalized distribution APIs. Named Java models and a versioned,
Stan-inspired script frontend lower into the same constraint- and
Jacobian-aware representation. The release includes Metropolis, slice, Gibbs,
adaptive-rejection conditional updates, HMC, and adaptive multinomial NUTS with
deterministic multi-chain execution.

Inference results are immutable and include warmup, retained sampler
statistics, cancellation status, warnings, and in-memory state-and-stream restart points.
Diagnostics cover rank-normalized split and folded R-hat, bulk/tail ESS, MCSE,
divergences, tree-depth saturation, acceptance, and E-BFMI. Chart-neutral trace,
rank, ACF, energy, pair, and model graph data export to JSON, CSV, SVG,
self-contained HTML, and Graphviz DOT without requiring a UI toolkit.

The 0.8 modeling language supports validated data and constrained parameter
declarations, transformed blocks, vectorized sampling statements, `target +=`,
forward-mode derivatives, generated quantities/RNGs, ahead-of-time Java source,
SHA-256 compilation caching, isolated class loading, and a CLI workflow. It is
Stan-inspired rather than a claim of Stan compatibility.

Reference and regression coverage includes conjugate beta-binomial and normal
posteriors, gradients/Jacobians, ordered and simplex transforms, heavy-tailed
and mixed discrete/continuous sampling, checkpoints, deterministic chains,
diagnostic/export schemas, model graphs, generated source, and strict Java 8
compilation. See `docs/INFERENCE.md`, `docs/MODELING_LANGUAGE.md`, and
`docs/INFERENCE_COMPATIBILITY.md` for the complete contracts.

The learning center now includes an end-to-end inference tutorial, a sampler
and diagnostics guide, posterior-predictive and difficult-geometry vignettes, a
second complete Stan-inspired script lesson, and a catalog backed by fifteen
named executable models. Sampling and post-processing also reuse chain-local
model buffers, Metropolis proposals, covariance scratch storage, and
allocation-free chain/metric read paths.

The release also ships forty standalone Stan-inspired `.jdm` examples and a
semantic catalog validator run by every `check` build. Feature-focused Java
examples cover copulas, mixtures, transformations, FDR, custom laws, numerical
integration, and both programmatic and scripted MCMC. The website’s **Browse
examples** center links every catalog and source file.

## Previous release: JDistlib 0.7.2

JDistlib 0.7.2 hardens the copula framework introduced in 0.7.0. It expands
independent validation for mixed and simplified-vine likelihoods, adds
auditable fitted-model diagnostics, and incorporates API feedback through
additive conveniences while preserving the existing public API, deterministic
seeded behavior, and Java 8 bytecode.

Validation and numerical improvements include:

- checked-in 90-digit Decimal reference corpora for central, rare-event, and
  boundary-heavy Clayton mixed measures and three-dimensional C-/D-vine log
  densities, with an implementation-independent generator;
- analytic conditional CDFs for Clayton, Gumbel, and Frank pair copulas, direct
  analytic inverses for Clayton and Frank, and the existing numerical fallback
  for custom copulas; and
- a scaled/log-domain Clayton conditional calculation that remains stable near
  unit-cube boundaries.

API and diagnostic improvements include:

- row-level `CopulaLikelihoodDiagnostics`, including individual log-density
  contributions, boundary distances, summary statistics, and the first
  non-finite observation;
- `CopulaLogLikelihoodResult`, which retains mixed-measure contributions,
  numerical warnings, CDF evaluation cost, maximum reported error, and the
  first failing row;
- fitted pair and vine diagnostics, observation counts, and vine AIC/BIC;
- deterministic midpoint and explicit-seed overloads for mixed fitting,
  selection, and vine fitting; and
- defensive marginal-array access and conventional getters on existing result
  objects without removing their original fields or methods.

The beginner copula tutorial, complete copula guide, compiled examples, API
guide, website, changelog, and TODO ledger describe the additions. Regression
coverage includes independent mixed/vine references, boundary conditionals,
diagnostic aggregation, fitted-model information criteria, defensive copies,
and exact equivalence between seed overloads and caller-owned
`MersenneTwister` streams.

Release assets include the binary library, sources, JavaDoc, and SHA-256
checksums. See `CHANGELOG.md` for the detailed change list and `PUBLISHING.md`
for the separate Maven Central maintainer step.
