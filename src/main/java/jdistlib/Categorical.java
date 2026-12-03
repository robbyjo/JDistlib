/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib;

import java.util.Arrays;

import jdistlib.generic.GenericDistribution;
import jdistlib.rng.RandomEngine;

/** Finite categorical distribution over numeric outcomes. */
public class Categorical extends GenericDistribution {
	private static final class Table {
		final double[] values, mass, left, right;
		final boolean logWeights;
		final double total;

		Table(double[][] pairs, double maximum) {
			// Scaling relative to the largest weight avoids overflow in any summation order.
			logWeights = maximum >= Double.MAX_VALUE / pairs.length;
			Arrays.sort(pairs, (a, b) -> Double.compare(a[0], b[0]));
			int size = 0;
			for (double[] pair : pairs) {
				if (pair[1] == 0) continue;
				if (logWeights) {
					double ratio = pair[1] / maximum;
					pair[1] = ratio >= Double.MIN_NORMAL ? Math.log(ratio)
							: Math.log(pair[1]) - Math.log(maximum);
				}
				if (size > 0 && pairs[size - 1][0] == pair[0]) {
					pairs[size - 1][1] = add(pairs[size - 1][1], pair[1]);
				} else {
					pairs[size++] = pair;
				}
			}
			values = new double[size];
			mass = new double[size];
			left = new double[size + 1];
			right = new double[size + 1];
			left[0] = right[size] = logWeights ? Double.NEGATIVE_INFINITY : 0;
			for (int i = 0; i < size; i++) {
				values[i] = pairs[i][0];
				mass[i] = pairs[i][1];
				left[i + 1] = add(left[i], mass[i]);
			}
			for (int i = size - 1; i >= 0; i--) right[i] = add(right[i + 1], mass[i]);
			total = left[size];
		}

		double add(double a, double b) {
			return logWeights ? DistributionUtil.logAdd(a, b) : a + b;
		}

		double probability(double weight, boolean log) {
			if (logWeights) return log ? weight - total : Math.exp(weight - total);
			double ratio = weight / total;
			if (!log) return ratio;
			return ratio < Double.MIN_NORMAL ? Math.log(weight) - Math.log(total) : Math.log(ratio);
		}

		double tail(int split, boolean lower, boolean log) {
			double weight = lower ? left[split] : right[split];
			double other = lower ? right[split] : left[split];
			if (weight <= other) return probability(weight, log);
			double complement = probability(other, false);
			return log ? Math.log1p(-complement) : 1 - complement;
		}

		int upperBound(double x) {
			int low = 0, high = values.length;
			while (low < high) {
				int mid = (low + high) >>> 1;
				if (values[mid] <= x) low = mid + 1;
				else high = mid;
			}
			return low;
		}
	}

	private static Table prepare(double[] outcomes, double[] weights) {
		if (outcomes == null || weights == null || outcomes.length == 0
				|| outcomes.length != weights.length) return null;
		double[][] pairs = new double[outcomes.length][2];
		double maximum = 0;
		for (int i = 0; i < outcomes.length; i++) {
			if (!Double.isFinite(outcomes[i]) || !(weights[i] >= 0)
					|| !Double.isFinite(weights[i])) return null;
			pairs[i][0] = outcomes[i];
			pairs[i][1] = weights[i];
			maximum = Math.max(maximum, weights[i]);
		}
		return maximum > 0 ? new Table(pairs, maximum) : null;
	}

	private static double density(double x, Table table, boolean log) {
		if (table == null || Double.isNaN(x)) return Double.NaN;
		int i = table.upperBound(x) - 1;
		if (i < 0 || table.values[i] != x) return log ? Double.NEGATIVE_INFINITY : 0;
		return table.probability(table.mass[i], log);
	}

	public static double density(double x, double[] outcomes, double[] weights, boolean giveLog) {
		return density(x, prepare(outcomes, weights), giveLog);
	}

	private static double cumulative(double x, Table table, boolean lowerTail, boolean logP) {
		if (table == null || Double.isNaN(x)) return Double.NaN;
		return table.tail(table.upperBound(x), lowerTail, logP);
	}

	public static double cumulative(double x, double[] outcomes, double[] weights,
			boolean lowerTail, boolean logP) {
		return cumulative(x, prepare(outcomes, weights), lowerTail, logP);
	}

	private static double quantile(double p, Table table, boolean lowerTail, boolean logP) {
		if (table == null || DistributionUtil.invalidProbability(p, logP)) return Double.NaN;
		if (p == (logP ? Double.NEGATIVE_INFINITY : 0))
			return table.values[lowerTail ? 0 : table.values.length - 1];
		if (p == (logP ? 0 : 1))
			return table.values[lowerTail ? table.values.length - 1 : 0];
		int low = 0, high = table.values.length - 1;
		while (low < high) {
			int mid = (low + high) >>> 1;
			double tail = table.tail(mid + 1, lowerTail, logP);
			if (lowerTail ? tail >= p : tail <= p) high = mid;
			else low = mid + 1;
		}
		return table.values[low];
	}

	public static double quantile(double p, double[] outcomes, double[] weights,
			boolean lowerTail, boolean logP) {
		return quantile(p, prepare(outcomes, weights), lowerTail, logP);
	}

	public static double random(double[] outcomes, double[] weights, RandomEngine random) {
		return quantile(random.nextDouble(), prepare(outcomes, weights), true, false);
	}

	public static double[] random(int n, double[] outcomes, double[] weights, RandomEngine random) {
		double[] result = new double[n];
		Table table = prepare(outcomes, weights);
		for (int i = 0; i < n; i++) result[i] = quantile(random.nextDouble(), table, true, false);
		return result;
	}

	private final Table table;

	public Categorical(double[] outcomes, double[] weights) {
		this.table = prepare(outcomes, weights);
	}

	public Categorical(double[] outcomes) {
		double[] weights = new double[outcomes.length];
		Arrays.fill(weights, 1.0);
		this.table = prepare(outcomes, weights);
	}

	@Override public double density(double x, boolean log) {
		return density(x, table, log);
	}
	@Override public double cumulative(double x, boolean lowerTail, boolean logP) {
		return cumulative(x, table, lowerTail, logP);
	}
	@Override public double quantile(double p, boolean lowerTail, boolean logP) {
		return quantile(p, table, lowerTail, logP);
	}
	@Override public double random() { return quantile(random.nextDouble(), table, true, false); }
}
