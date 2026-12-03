/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib.finance;

import java.util.Arrays;
import jdistlib.AtomAwareDistribution;
import jdistlib.SupportedDistribution;
import jdistlib.generic.GenericDistribution;

/** Immutable equal-weight empirical distribution used by reproducible fallbacks. */
public final class EmpiricalDistribution extends GenericDistribution
		implements AtomAwareDistribution, SupportedDistribution {
	private final double[] sorted;

	public EmpiricalDistribution(double[] observations) {
		if (observations == null || observations.length == 0)
			throw new IllegalArgumentException("at least one observation is required");
		this.sorted = observations.clone();
		for (double value : sorted) if (!Double.isFinite(value))
			throw new IllegalArgumentException("observations must be finite");
		Arrays.sort(sorted);
	}

	public int size() { return sorted.length; }
	public double[] observations() { return sorted.clone(); }

	@Override public double density(double x, boolean log) {
		double mass = atomProbability(x);
		return log ? Math.log(mass) : mass;
	}

	@Override public double cumulative(double x, boolean lowerTail, boolean logP) {
		if (Double.isNaN(x)) return Double.NaN;
		int index = upperBound(x);
		double value = (lowerTail ? index : sorted.length-index) / (double) sorted.length;
		return logP ? Math.log(value) : value;
	}

	@Override public double quantile(double probability, boolean lowerTail, boolean logP) {
		if (Double.isNaN(probability) || (logP ? probability > 0.0 : probability < 0.0 || probability > 1.0))
			return Double.NaN;
		double p = logP ? Math.exp(probability) : probability;
		if (!lowerTail) p = logP ? -Math.expm1(probability) : 1.0 - p;
		int i = Math.max(0, (int) Math.ceil(p * sorted.length) - 1);
		// Multiplying a rounded rank fraction by n can round above its integer rank.
		while (i > 0 && reaches(i - 1, probability, lowerTail, logP)) i--;
		while (i < sorted.length - 1 && !reaches(i, probability, lowerTail, logP)) i++;
		return sorted[i];
	}

	private boolean reaches(int index, double probability, boolean lowerTail, boolean logP) {
		int count = lowerTail ? index + 1 : sorted.length - index - 1;
		double tail = count / (double) sorted.length;
		if (logP) tail = Math.log(tail);
		return lowerTail ? tail >= probability : tail <= probability;
	}

	@Override public double random() {
		return sorted[Math.min((int) (random.nextDouble() * sorted.length), sorted.length - 1)];
	}

	@Override public double atomProbability(double x) {
		if (Double.isNaN(x)) return Double.NaN;
		return (upperBound(x) - lowerBound(x)) / (double) sorted.length;
	}

	@Override public double getLowerBound() { return sorted[0]; }
	@Override public double getUpperBound() { return sorted[sorted.length - 1]; }

	private int lowerBound(double value) {
		int low = 0, high = sorted.length;
		while (low < high) { int middle = (low + high) >>> 1;
			if (sorted[middle] < value) low = middle + 1; else high = middle; }
		return low;
	}
	private int upperBound(double value) {
		int low = 0, high = sorted.length;
		while (low < high) { int middle = (low + high) >>> 1;
			if (sorted[middle] <= value) low = middle + 1; else high = middle; }
		return low;
	}
}
