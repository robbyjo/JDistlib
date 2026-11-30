/* GPL-2.0-or-later */
package jdistlib.disttest;

import java.util.Arrays;
import jdistlib.math.MathFunctions;

/** Weighted aggregated Cauchy association test (Liu et al., AJHG 2019). */
public final class PValueCombination {
	private static final double LOG_HALF = -Math.log(2);
	private static final double LOG_PI = Math.log(Math.PI);

	private PValueCombination() {}

	/** Combines ordinary p-values. Null weights specify equal weights. */
	public static double acat(double[] pValues, double[] weights) {
		if (pValues == null) throw new IllegalArgumentException("p-values are required");
		double[] logs = new double[pValues.length];
		for (int i = 0; i < logs.length; i++) logs[i] = Math.log(pValues[i]);
		return Math.exp(logAcat(logs, weights));
	}

	/**
	 * Takes natural-log p-values and returns a natural-log combined p-value.
	 * Weights must be finite and nonnegative with positive total. A positive-weight
	 * zero or one determines the result. Combining both exact endpoints is undefined.
	 */
	public static double logAcat(double[] logPValues, double[] weights) {
		if (logPValues == null || logPValues.length == 0
				|| (weights != null && weights.length != logPValues.length))
			throw new IllegalArgumentException("p-values and weights must have matching dimensions");
		double[] positive = new double[logPValues.length];
		double[] negative = new double[logPValues.length];
		int positives = 0, negatives = 0;
		boolean zero = false, one = false;
		double logTotal = Double.NEGATIVE_INFINITY;
		for (int i = 0; i < logPValues.length; i++) {
			double p = logPValues[i];
			double weight = weights == null ? 1 : weights[i];
			if (!(p <= 0) || !(weight >= 0) || !Double.isFinite(weight))
				throw new IllegalArgumentException("invalid log p-value or weight");
			if (weight == 0) continue;
			double logWeight = Math.log(weight);
			logTotal = MathFunctions.logspace_add(logTotal, logWeight);
			if (p == Double.NEGATIVE_INFINITY) zero = true;
			else if (p == 0) one = true;
			else if (p != LOG_HALF) {
				double term = logWeight + logAbsCotangent(p);
				if (p < LOG_HALF) positive[positives++] = term;
				else negative[negatives++] = term;
			}
		}
		if (logTotal == Double.NEGATIVE_INFINITY || (zero && one))
			throw new IllegalArgumentException("ACAT requires positive weight and compatible endpoints");
		if (zero) return Double.NEGATIVE_INFINITY;
		if (one) return 0;

		// Combine large opposite-signed terms before they can swamp smaller terms.
		Arrays.sort(positive, 0, positives);
		Arrays.sort(negative, 0, negatives);
		double magnitude = Double.NEGATIVE_INFINITY;
		boolean sign = true;
		while (positives > 0 || negatives > 0) {
			boolean nextSign = negatives == 0 || (positives > 0
					&& positive[positives - 1] >= negative[negatives - 1]);
			double next = nextSign ? positive[--positives] : negative[--negatives];
			if (nextSign == sign) {
				magnitude = MathFunctions.logspace_add(magnitude, next);
			} else if (next > magnitude) {
				magnitude = MathFunctions.logspace_sub(next, magnitude);
				sign = nextSign;
			} else {
				magnitude = MathFunctions.logspace_sub(magnitude, next);
			}
		}
		double logStatistic = magnitude - logTotal;
		if (logStatistic < 0) {
			double angle = Math.atan(Math.exp(logStatistic)) / Math.PI;
			return Math.log(sign ? 0.5 - angle : 0.5 + angle);
		}
		double smallLogTail = logStatistic > 20 ? -logStatistic - LOG_PI
				: Math.log(Math.atan(Math.exp(-logStatistic))) - LOG_PI;
		return sign ? smallLogTail : Math.log1p(-Math.exp(smallLogTail));
	}

	private static double logAbsCotangent(double logP) {
		double logSmall = logP < LOG_HALF ? logP : Math.log(-Math.expm1(logP));
		if (logSmall < -20) return -LOG_PI - logSmall;
		if (logSmall < 2 * LOG_HALF)
			return -Math.log(Math.tan(Math.PI * Math.exp(logSmall)));
		double distanceFromHalf = 0.5 * Math.abs(Math.expm1(logP - LOG_HALF));
		return Math.log(Math.tan(Math.PI * distanceFromHalf));
	}
}
