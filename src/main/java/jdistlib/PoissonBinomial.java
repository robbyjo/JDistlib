/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib;

import java.util.Arrays;
import jdistlib.generic.GenericDistribution;
import jdistlib.rng.RandomEngine;

/** Sum of independent Bernoulli trials with unequal success probabilities. */
public class PoissonBinomial extends GenericDistribution {
	private static boolean valid(double[] probabilities) {
		if (probabilities == null) return false;
		for (double p : probabilities) if (!(p >= 0.0 && p <= 1.0)) return false;
		return true;
	}

	private static double[] mass(double[] probabilities) {
		if (!valid(probabilities)) return null;
		return buildMass(probabilities);
	}

	private static double[] buildMass(double[] probabilities) {
		double[] result = new double[probabilities.length + 1];
		result[0] = 1.0;
		int used = 0;
		for (double probability : probabilities) {
			used++;
			for (int k = used; k >= 1; k--) {
				result[k] = result[k] * (1.0 - probability)
						+ result[k - 1] * probability;
			}
			result[0] *= 1.0 - probability;
		}
		return result;
	}

	// Recover log tails below the range of the ordinary probability recurrence.
	// Upper tails count failures, so the table only extends to the requested count.
	private static double logTail(double[] probabilities, int last, boolean failures,
			boolean accumulate) {
		double[] logs = new double[last + 1];
		Arrays.fill(logs, Double.NEGATIVE_INFINITY);
		logs[0] = 0.0;
		int used = 0;
		for (double probability : probabilities) {
			double yes = Math.log(probability), no = Math.log1p(-probability);
			double event = failures ? no : yes, other = failures ? yes : no;
			for (int k = Math.min(++used, last); k > 0; k--) {
				logs[k] = DistributionUtil.logAdd(logs[k] + other, logs[k - 1] + event);
			}
			logs[0] += other;
		}
		if (!accumulate) return logs[last];
		double sum = Double.NEGATIVE_INFINITY;
		for (double log : logs) sum = DistributionUtil.logAdd(sum, log);
		return sum;
	}

	public static double density(double x, double[] probabilities, boolean giveLog) {
		return density(x, probabilities, mass(probabilities), giveLog);
	}

	private static double density(double x, double[] probabilities, double[] pmf, boolean log) {
		if (Double.isNaN(x) || pmf == null) return Double.NaN;
		if (x < 0.0 || x >= pmf.length || x != Math.rint(x)) {
			return log ? Double.NEGATIVE_INFINITY : 0.0;
		}
		double value = pmf[(int) x];
		if (!log) return value;
		int failures = probabilities.length - (int) x;
		return value >= Double.MIN_NORMAL ? Math.log(value)
				: logTail(probabilities, Math.min((int) x, failures), failures < x, false);
	}

	public static double cumulative(double x, double[] probabilities, boolean lowerTail, boolean logP) {
		return cumulative(x, probabilities, mass(probabilities), lowerTail, logP);
	}

	private static double cumulative(double x, double[] probabilities, double[] pmf,
			boolean lowerTail, boolean logP) {
		if (Double.isNaN(x) || pmf == null) return Double.NaN;
		if (x < 0) return DistributionUtil.boundary(false, lowerTail, logP);
		if (x >= probabilities.length) return DistributionUtil.boundary(true, lowerTail, logP);
		int split = (int) x + 1;
		double value = sum(pmf, lowerTail ? 0 : split, lowerTail ? split : pmf.length);
		if (value > 0.5) {
			double opposite = sum(pmf, lowerTail ? split : 0, lowerTail ? pmf.length : split);
			return logP ? Math.log1p(-opposite) : 1.0 - opposite;
		}
		if (!logP) return value;
		return value >= Double.MIN_NORMAL ? Math.log(value)
				: logTail(probabilities, lowerTail ? split - 1 : probabilities.length - split,
						!lowerTail, true);
	}

	private static double sum(double[] pmf, int from, int to) {
		double total = 0;
		for (int i = from; i < to; i++) total += pmf[i];
		return total;
	}

	public static double quantile(double p, double[] probabilities, boolean lowerTail, boolean logP) {
		return quantile(p, probabilities, mass(probabilities), lowerTail, logP);
	}

	private static double quantile(double p, double[] probabilities, double[] pmf,
			boolean lowerTail, boolean logP) {
		if (pmf == null) return Double.NaN;
		return DistributionUtil.discreteQuantile(p, lowerTail, logP, 0.0, probabilities.length,
				(x, lt, lp) -> cumulative(x, probabilities, pmf, lt, lp));
	}

	public static double random(double[] probabilities, RandomEngine random) {
		return valid(probabilities) ? draw(probabilities, random) : Double.NaN;
	}

	private static double draw(double[] probabilities, RandomEngine random) {
		int result = 0;
		for (double probability : probabilities) {
			if (random.nextDouble() < probability) result++;
		}
		return result;
	}

	public static double[] random(int n, double[] probabilities, RandomEngine random) {
		double[] result = new double[n];
		if (valid(probabilities)) {
			for (int i = 0; i < n; i++) result[i] = draw(probabilities, random);
		} else {
			Arrays.fill(result, Double.NaN);
		}
		return result;
	}

	private final double[] probabilities;
	private final boolean valid;
	private volatile double[] pmf;

	public PoissonBinomial(double[] probabilities) {
		this.probabilities = probabilities.clone();
		this.valid = valid(this.probabilities);
	}

	private double[] probabilityMass() {
		if (!valid) return null;
		double[] result = pmf;
		if (result == null) {
			synchronized (this) {
				result = pmf;
				if (result == null) pmf = result = buildMass(probabilities);
			}
		}
		return result;
	}

	@Override public double density(double x, boolean log) {
		return density(x, probabilities, probabilityMass(), log);
	}
	@Override public double cumulative(double x, boolean lowerTail, boolean logP) {
		return cumulative(x, probabilities, probabilityMass(), lowerTail, logP);
	}
	@Override public double quantile(double p, boolean lowerTail, boolean logP) {
		return quantile(p, probabilities, probabilityMass(), lowerTail, logP);
	}
	@Override public double random() { return valid ? draw(probabilities, random) : Double.NaN; }
}
