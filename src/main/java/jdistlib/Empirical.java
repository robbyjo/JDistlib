/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib;

import java.util.Arrays;

import jdistlib.generic.GenericDistribution;
import jdistlib.rng.RandomEngine;

/** Discrete empirical distribution that samples observations with replacement. */
public class Empirical extends GenericDistribution {
	private final double[] sample;

	public Empirical(double[] sample) {
		if (sample == null || sample.length < 2) {
			throw new IllegalArgumentException("at least two observations are required");
		}
		this.sample = sample.clone();
		for (double value : this.sample) {
			if (!Double.isFinite(value)) {
				throw new IllegalArgumentException("observations must be finite");
			}
		}
		Arrays.sort(this.sample);
	}

	@Override public double density(double x, boolean log) {
		if (Double.isNaN(x)) return Double.NaN;
		int count = bound(x, true) - bound(x, false);
		double result = count / (double) sample.length;
		return log ? Math.log(result) : result;
	}

	private int bound(double x, boolean inclusive) {
		int low = 0;
		int high = sample.length;
		while (low < high) {
			int middle = (low + high) >>> 1;
			if (sample[middle] < x || (inclusive && sample[middle] == x)) low = middle + 1;
			else high = middle;
		}
		return low;
	}

	@Override public double cumulative(double x, boolean lowerTail, boolean logP) {
		if (Double.isNaN(x)) return Double.NaN;
		int below = bound(x, true);
		int count = lowerTail ? below : sample.length - below;
		return probability(count, logP);
	}

	private double probability(int count, boolean logP) {
		double fraction = count / (double) sample.length;
		if (!logP) return fraction;
		return count > sample.length / 2
				? Math.log1p(-(sample.length - count) / (double) sample.length) : Math.log(fraction);
	}

	/** Uses the inverse empirical CDF (R quantile type 1). */
	@Override public double quantile(double p, boolean lowerTail, boolean logP) {
		if (DistributionUtil.invalidProbability(p, logP)) return Double.NaN;
		int low = 0, high = sample.length - 1;
		while (low < high) {
			int mid = (low + high) >>> 1;
			double tail = probability(lowerTail ? mid + 1 : sample.length - mid - 1, logP);
			if (lowerTail ? tail < p : tail > p) low = mid + 1;
			else high = mid;
		}
		return sample[low];
	}

	public static double random(double[] sample, RandomEngine random) {
		if (sample == null || sample.length == 0) return Double.NaN;
		int index = (int) Math.floor(random.nextDouble() * sample.length);
		return sample[Math.min(index, sample.length - 1)];
	}

	public static double[] random(int n, double[] sample, RandomEngine random) {
		double[] result = new double[n];
		for (int i = 0; i < n; i++) result[i] = random(sample, random);
		return result;
	}

	@Override public double random() { return random(sample, random); }
}
