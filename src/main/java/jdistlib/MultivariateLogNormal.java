/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib;

import java.util.Arrays;

import jdistlib.rng.RandomEngine;

/** Component-wise exponential transform of a multivariate normal vector. */
public final class MultivariateLogNormal {
	private MultivariateLogNormal() {}

	public static double density(double[] x, double[] meanLog,
			double[][] covarianceLog, boolean giveLog) {
		MultivariateDistributionUtil.Factor factor = MultivariateDistributionUtil.factor(meanLog, covarianceLog);
		if (factor == null || x == null || x.length != meanLog.length) return Double.NaN;
		double[] logged = new double[x.length];
		double jacobian = 0.0;
		boolean outside = false;
		for (int i = 0; i < x.length; i++) {
			if (Double.isNaN(x[i])) return Double.NaN;
			if (x[i] <= 0.0 || !Double.isFinite(x[i])) {
				outside = true;
				continue;
			}
			logged[i] = Math.log(x[i]);
			jacobian += logged[i];
		}
		if (outside) return giveLog ? Double.NEGATIVE_INFINITY : 0.0;
		double logDensity = MultivariateNormal.logDensity(logged, meanLog, factor) - jacobian;
		return giveLog ? logDensity : Math.exp(logDensity);
	}

	public static double[] random(double[] meanLog, double[][] covarianceLog,
			RandomEngine random) {
		double[] result = MultivariateNormal.random(meanLog, covarianceLog, random);
		if (result == null) return null;
		for (int i = 0; i < result.length; i++) result[i] = Math.exp(result[i]);
		return result;
	}

	public static double[][] random(int n, double[] meanLog,
			double[][] covarianceLog, RandomEngine random) {
		double[][] result = MultivariateNormal.random(n, meanLog, covarianceLog, random);
		if (result == null) return null;
		for (double[] row : result) {
			if (row != null) for (int j = 0; j < row.length; j++) row[j] = Math.exp(row[j]);
		}
		return result;
	}

	/** Computes a rectangular probability after the component-wise log transform. */
	public static MultivariateProbabilityResult probability(double[] lower,
			double[] upper, double[] meanLog, double[][] covarianceLog,
			MultivariateProbabilityOptions options, RandomEngine random) {
		if (lower == null || upper == null || lower.length != upper.length)
			return MultivariateNormal.probability(null, null, meanLog, covarianceLog,
					options, random);
		double[] loggedLower = new double[lower.length];
		double[] loggedUpper = new double[upper.length];
		for (int i = 0; i < lower.length; i++) {
			if (Double.isNaN(lower[i]) || Double.isNaN(upper[i]))
				return MultivariateNormal.probability(null, null, meanLog,
						covarianceLog, options, random);
			loggedLower[i] = lower[i] <= 0.0 ? Double.NEGATIVE_INFINITY :
					Math.log(lower[i]);
			if (upper[i] <= 0.0) loggedUpper[i] = Double.NEGATIVE_INFINITY;
			else loggedUpper[i] = Math.log(upper[i]);
		}
		return MultivariateNormal.probability(loggedLower, loggedUpper, meanLog,
				covarianceLog, options, random);
	}

	public static MultivariateProbabilityResult probability(double[] lower,
			double[] upper, double[] meanLog, double[][] covarianceLog) {
		return probability(lower, upper, meanLog, covarianceLog,
				new MultivariateProbabilityOptions(),
				new jdistlib.rng.MersenneTwister(0x4a446973746c6962L));
	}

	public static MultivariateProbabilityResult cumulative(double[] upper,
			double[] meanLog, double[][] covarianceLog,
			MultivariateProbabilityOptions options, RandomEngine random) {
		if (upper == null) return probability(null, null, meanLog, covarianceLog,
				options, random);
		double[] lower = new double[upper.length];
		Arrays.fill(lower, 0.0);
		return probability(lower, upper, meanLog, covarianceLog, options, random);
	}

	public static MultivariateProbabilityResult cumulative(double[] upper,
			double[] meanLog, double[][] covarianceLog) {
		if (upper == null) return probability(null, null, meanLog, covarianceLog);
		double[] lower = new double[upper.length];
		Arrays.fill(lower, 0.0);
		return probability(lower, upper, meanLog, covarianceLog);
	}

	/** Equicoordinate quantile on the original, positive measurement scale. */
	public static double equicoordinateQuantile(double p, double[] meanLog,
			double[][] covarianceLog, MultivariateProbabilityOptions options,
			RandomEngine random) {
		double logQuantile = MultivariateNormal.equicoordinateQuantile(p, meanLog,
				covarianceLog, options, random);
		return Math.exp(logQuantile);
	}

	public static double equicoordinateQuantile(double p, double[] meanLog,
			double[][] covarianceLog) {
		return Math.exp(MultivariateNormal.equicoordinateQuantile(p, meanLog,
				covarianceLog));
	}
}
