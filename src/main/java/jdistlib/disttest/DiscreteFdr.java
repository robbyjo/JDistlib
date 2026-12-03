/*
 * Copyright (C) 2026 Roby Joehanes
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
package jdistlib.disttest;

import java.util.Arrays;
import java.util.TreeSet;
import java.util.function.DoubleUnaryOperator;

/** FDR procedures that exploit known heterogeneous discrete null CDFs. */
public final class DiscreteFdr {
	/** Rejection decisions and level-dependent DBH critical values. */
	public static final class Result {
		private final boolean[] rejected;
		private final double[] criticalValues;
		private final double threshold;

		private Result(boolean[] rejected, double[] criticalValues,
				double threshold) {
			this.rejected = rejected;
			this.criticalValues = criticalValues;
			this.threshold = threshold;
		}

		public boolean[] getRejected() { return rejected.clone(); }
		public int getRejectedCount() {
			int count = 0;
			for (boolean value : rejected) if (value) count++;
			return count;
		}
		/** Returns tau_1 through tau_m. */
		public double[] getCriticalValues() { return criticalValues.clone(); }
		/** Returns the largest rejected observed p-value, or NaN. */
		public double getThreshold() { return threshold; }
	}

	private DiscreteFdr() {}

	/**
	 * Runs the DBH step-down procedure of Döhler, Durand, and Roquain.
	 * Its finite-sample FDR guarantee requires independent p-values.
	 */
	public static Result dbhStepDown(double[] pValues,
			DiscretePValueDistribution[] nullDistributions, double level) {
		Inputs inputs = validate(pValues, nullDistributions, level);
		double[] critical = new double[inputs.count];
		fillCriticalValues(inputs, level, 1.0, critical, critical.length,
				point -> sdTransform(point, nullDistributions));
		return decide(pValues, critical, false);
	}

	/**
	 * Runs the DBH step-up procedure of Döhler, Durand, and Roquain.
	 * Its finite-sample FDR guarantee requires independent p-values.
	 */
	public static Result dbhStepUp(double[] pValues,
			DiscretePValueDistribution[] nullDistributions, double level) {
		Inputs inputs = validate(pValues, nullDistributions, level);
		double tauM = 0.0;
		for (double point : inputs.jointSupport) {
			if (sdTransform(point, nullDistributions) > level) break;
			tauM = point;
		}
		double[] denominators = new double[inputs.count];
		for (int i = 0; i < inputs.count; i++)
			denominators[i] = 1.0 - nullDistributions[i].cdf(tauM);
		double[] critical = new double[inputs.count];
		critical[inputs.count - 1] = tauM;
		fillCriticalValues(inputs, level, tauM, critical, critical.length - 1,
				point -> suTransform(point, nullDistributions, denominators));
		return decide(pValues, critical, true);
	}

	// Both the transform and the rank boundaries are nondecreasing.
	private static void fillCriticalValues(Inputs inputs, double level, double maximum,
			double[] critical, int ranks, DoubleUnaryOperator transform) {
		int rank = 0;
		double previous = 0.0;
		for (double point : inputs.jointSupport) {
			if (rank == ranks || point > maximum) break;
			double value = transform.applyAsDouble(point);
			while (rank < ranks && value > level * (rank + 1) / inputs.count)
				critical[rank++] = previous;
			previous = point;
		}
		Arrays.fill(critical, rank, ranks, previous);
	}

	private static double sdTransform(double point,
			DiscretePValueDistribution[] distributions) {
		double sum = 0.0;
		for (DiscretePValueDistribution distribution : distributions) {
			double value = distribution.cdf(point);
			if (value >= 1.0) return Double.POSITIVE_INFINITY;
			sum += value / (1.0 - value);
		}
		return sum / distributions.length;
	}

	private static double suTransform(double point,
			DiscretePValueDistribution[] distributions, double[] denominators) {
		double sum = 0.0;
		for (int i = 0; i < distributions.length; i++) {
			double numerator = distributions[i].cdf(point);
			if (denominators[i] == 0.0) {
				if (numerator > 0.0) return Double.POSITIVE_INFINITY;
			} else sum += numerator / denominators[i];
		}
		return sum / distributions.length;
	}

	private static Result decide(double[] pValues, double[] critical,
			boolean stepUp) {
		double[] sorted = pValues.clone();
		Arrays.sort(sorted);
		int count = 0;
		if (stepUp) {
			for (int rank = 0; rank < sorted.length; rank++)
				if (sorted[rank] <= critical[rank]) count = rank + 1;
		} else {
			while (count < sorted.length && sorted[count] <= critical[count]) count++;
		}
		boolean[] rejected = new boolean[pValues.length];
		double threshold = count == 0 ? Double.NaN : sorted[count - 1];
		for (int i = 0; i < pValues.length; i++) rejected[i] = pValues[i] <= threshold;
		return new Result(rejected, critical, threshold);
	}

	private static Inputs validate(double[] pValues,
			DiscretePValueDistribution[] distributions, double level) {
		if (pValues == null || distributions == null || pValues.length == 0
				|| pValues.length != distributions.length)
			throw new IllegalArgumentException(
					"p-values and null distributions must be nonempty and have equal length");
		if (!Double.isFinite(level) || level <= 0.0 || level > 1.0)
			throw new IllegalArgumentException("level must be in (0, 1]");
		TreeSet<Double> support = new TreeSet<Double>();
		support.add(0.0);
		for (int i = 0; i < pValues.length; i++) {
			if (!Double.isFinite(pValues[i]) || pValues[i] < 0.0
					|| pValues[i] > 1.0)
				throw new IllegalArgumentException(
						"p-values must be finite probabilities");
			if (distributions[i] == null)
				throw new IllegalArgumentException(
						"null distributions must not contain null");
			for (double point : distributions[i].getSupport()) support.add(point);
		}
		double[] joint = new double[support.size()];
		int next = 0;
		for (double point : support) joint[next++] = point;
		return new Inputs(pValues.length, joint);
	}

	private static final class Inputs {
		private final int count;
		private final double[] jointSupport;
		private Inputs(int count, double[] jointSupport) {
			this.count = count;
			this.jointSupport = jointSupport;
		}
	}
}
