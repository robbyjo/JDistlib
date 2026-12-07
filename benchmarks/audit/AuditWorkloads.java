/* GPL-2.0-or-later */
import java.util.Arrays;
import java.util.Locale;
import java.util.function.DoubleSupplier;

import jdistlib.Categorical;
import jdistlib.NonCentralChiSquare;
import jdistlib.PoissonBinomial;
import jdistlib.Zipf;
import jdistlib.accelerator.CpuComputeBackend;
import jdistlib.accelerator.MatrixTriangle;
import jdistlib.accelerator.SparseCholeskyFactor;
import jdistlib.disttest.DiscreteFdr;
import jdistlib.disttest.DiscretePValueDistribution;
import jdistlib.inference.solver.OdeSolver;
import jdistlib.matrix.CsrMatrix;
import jdistlib.rng.MersenneTwister;

/** Dependency-free timing harness. Run each workload in a fresh JVM. */
public final class AuditWorkloads {
    private static volatile double sink;

    public static void main(String[] args) {
        String name = args[0];
        DoubleSupplier workload;
        switch (name) {
            case "categorical": workload = categorical(); break;
            case "poisson": workload = poisson(); break;
            case "dbh": workload = dbh(); break;
            case "ode": workload = ode(); break;
            case "cholesky": workload = cholesky(); break;
            case "zipf": workload = zipf(); break;
            case "nchisq-logcdf": workload = noncentralChiSquareLogCdf(); break;
            default: throw new IllegalArgumentException(name);
        }
        double[] times = new double[9];
        long iterations = 1;
        // Calibrate the batch separately for each implementation, then use
        // identical warmup and sampling rules. Report time per workload.
        while (time(workload, iterations) < 60_000_000L) iterations *= 2;
        for (int i = -5; i < times.length; i++) {
            long elapsed = time(workload, iterations);
            if (i >= 0) times[i] = elapsed / (1e6 * iterations);
        }
        Arrays.sort(times);
        System.out.printf(Locale.ROOT, "%s median_ms=%.6f batch=%d checksum=%.15g%n",
                name, times[times.length / 2], iterations, workload.getAsDouble());
    }

    private static long time(DoubleSupplier workload, long iterations) {
        double checksum = 0;
        long start = System.nanoTime();
        for (long i = 0; i < iterations; i++) checksum += workload.getAsDouble();
        sink = checksum;
        return System.nanoTime() - start;
    }

    private static DoubleSupplier categorical() {
        double[] values = new double[1024], weights = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            values[i] = (i * 257) % values.length;
            weights[i] = 1 + i % 5;
        }
        Categorical law = new Categorical(values, weights);
        return () -> {
            double sum = 0;
            for (int i = 0; i < 256; i++) {
                int x = (i * 139) % values.length;
                sum += law.density(x, false) + law.cumulative(x, true, false)
                        + law.quantile((i + 0.5) / 256, true, false);
            }
            return sum;
        };
    }

    private static DoubleSupplier zipf() {
        return () -> {
            double sum = 0;
            for (int i = 1; i <= 8; i++) {
                double p = i / 9.0;
                for (int mode = 0; mode < 4; mode++) {
                    boolean log = (mode & 1) != 0;
                    sum += Zipf.quantile(log ? Math.log(p) : p, 4096, 1.1, mode < 2, log);
                }
            }
            return sum;
        };
    }

    private static DoubleSupplier noncentralChiSquareLogCdf() {
        return () -> {
            double sum = 0;
            for (int i = 0; i < 256; i++) {
                double df = 1 + i % 7;
                double ncp = 1 + i % 23;
                double x = df + ncp + (9 + i % 4) * Math.sqrt(2 * (df + 2 * ncp));
                sum += NonCentralChiSquare.cumulative(x, df, ncp, true, true);
            }
            return sum;
        };
    }

    private static DoubleSupplier poisson() {
        double[] trials = new double[512];
        for (int i = 0; i < trials.length; i++) trials[i] = (i + 0.5) / trials.length;
        return () -> {
            MersenneTwister rng = new MersenneTwister(12345);
            double sum = 0;
            for (int i = 0; i < 128; i++) sum += PoissonBinomial.random(trials, rng);
            return sum;
        };
    }

    private static DoubleSupplier dbh() {
        double[] p = new double[256], support = new double[64];
        for (int j = 0; j < support.length; j++) support[j] = (j + 1.0) / support.length;
        DiscretePValueDistribution[] nulls = new DiscretePValueDistribution[p.length];
        Arrays.fill(nulls, DiscretePValueDistribution.exact(support));
        for (int i = 0; i < p.length; i++) p[i] = support[i % support.length];
        return () -> {
            double total = 0;
            for (double threshold : DiscreteFdr.dbhStepDown(p, nulls, 0.25).getCriticalValues())
                total += threshold;
            return total;
        };
    }

    private static DoubleSupplier ode() {
        double[] initial = new double[16], times = new double[1000];
        Arrays.fill(initial, 1);
        for (int i = 0; i < times.length; i++) times[i] = (i + 1) * 0.01;
        return () -> {
            double[][] result = OdeSolver.integrate((t, y, p, d, out) -> {
                for (int j = 0; j < y.length; j++) out[j] = -y[j];
            }, initial, 0, times, null, null, OdeSolver.Options.defaults());
            return result[times.length - 1][0];
        };
    }

    private static DoubleSupplier cholesky() {
        int n = 4096;
        double[] values = new double[2 * n - 1];
        int[] columns = new int[values.length], starts = new int[n + 1];
        int offset = 0;
        for (int row = 0; row < n; row++) {
            starts[row] = offset + 1;
            if (row > 0) {
                columns[offset] = row;
                values[offset++] = -1;
            }
            columns[offset] = row + 1;
            values[offset++] = 4;
        }
        starts[n] = offset + 1;
        CsrMatrix matrix = new CsrMatrix(n, n, values, columns, starts);
        CpuComputeBackend cpu = new CpuComputeBackend();
        return () -> {
            SparseCholeskyFactor factor = cpu.dcsrpotrf(matrix, MatrixTriangle.LOWER);
            return factor.nonzeroCount() + factor.logDeterminant();
        };
    }
}
