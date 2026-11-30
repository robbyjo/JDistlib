/* GPL-2.0-or-later */
package jdistlib;

import jdistlib.finance.NumericalEstimate;
import jdistlib.math.Integrate;
import jdistlib.math.IntegrationOptions;
import jdistlib.math.IntegrationResult;

/** Upper tails of sums of independent central chi-square(1) variables with nonnegative weights. */
public final class WeightedChiSquare {
	private WeightedChiSquare() {}

	/** Uses an absolute tolerance of 1e-12 and at most 100,000 integration or series terms. */
	public static NumericalEstimate survival(double q, double[] weights) {
		return survival(q, weights, 1e-12, 100000);
	}

	/**
	 * Evaluates P(sum(weights[i] * Z[i]^2) &gt; q) for independent standard normals.
	 * Read the absolute error and convergence flag before interpreting a small tail.
	 */
	public static NumericalEstimate survival(double q, double[] weights, double tolerance, int maxTerms) {
		if (weights == null || Double.isNaN(q) || !(tolerance > 0 && tolerance < 1) || maxTerms < 1)
			throw new IllegalArgumentException("invalid threshold, weights or accuracy controls");
		int rank = 0;
		double scale = 0, minimum = Double.POSITIVE_INFINITY;
		for (double weight : weights) {
			if (!(weight >= 0) || !Double.isFinite(weight))
				throw new IllegalArgumentException("weights must be finite and nonnegative");
			if (weight == 0) continue;
			rank++;
			scale = Math.max(scale, weight);
			minimum = Math.min(minimum, weight);
		}
		if (rank == 0 || q <= 0 || q == Double.POSITIVE_INFINITY)
			return exact(q < 0 || (rank > 0 && q == 0) ? 1 : 0);
		double threshold = q / scale;
		if (minimum == scale) {
			double value = ChiSquare.cumulative(threshold, rank, false, false);
			double error = Math.ulp(value);
			return result(value, error, tolerance, 0, "scaled chi-square");
		}
		if (rank == 2) return twoRoots(threshold, minimum / scale, tolerance, maxTerms);
		double[] roots = new double[rank];
		double mean = 0, squares = 0;
		int index = 0;
		for (double weight : weights) {
			if (weight == 0) continue;
			double root = weight / scale;
			roots[index++] = root;
			mean += root;
			squares += root * root;
		}
		// Laurent-Massart upper cutoff for the aliasing error of Davies' midpoint inversion.
		double logBudget = Math.log(4) - Math.log(tolerance);
		double cutoff = mean + 2 * (Math.sqrt(squares * logBudget) + logBudget);
		double period = Math.max(threshold, cutoff - threshold);
		double step = 2 * Math.PI / period;
		double minRoot = minimum / scale;
		// Low ranks can have slowly decaying characteristic functions. When the
		// positive gamma expansion is shorter, it also avoids tail cancellation.
		double logZ = Math.log1p(0.5 * minRoot / (1 - minRoot));
		double logGenerating = 0, initialLogCoefficient = 0;
		for (double root : roots) {
			logGenerating -= 0.5 * Math.log1p(-0.5 * (root - minRoot) / (1 - minRoot));
			initialLogCoefficient += 0.5 * Math.log(minRoot / root);
		}
		double seriesTerms = (logGenerating + logBudget) / logZ;
		if (initialLogCoefficient > Math.log(Double.MIN_NORMAL) && seriesTerms < maxTerms && (threshold > cutoff
				|| truncation(roots, (Math.max(1, seriesTerms) - 0.5) * step) > tolerance / 4)) {
			return gammaSeries(threshold, roots, minRoot, logZ, logGenerating, Math.exp(initialLogCoefficient),
					tolerance, maxTerms);
		}
		if (threshold > cutoff) {
			// Chernoff bound at t=1/4 on the rescaled variable.
			double logBound = -0.25 * threshold;
			for (double root : roots) logBound -= 0.5 * Math.log1p(-0.5 * root);
			double bound = Math.max(Double.MIN_VALUE, Math.min(tolerance / 4, Math.exp(logBound)));
			return result(0, bound, tolerance, 0, "upper-tail bound");
		}
		return davies(threshold, roots, step, tolerance, maxTerms);
	}

	private static NumericalEstimate exact(double value) {
		return new NumericalEstimate(value, 0, true, 0, "support", "");
	}

	// In polar coordinates R^2 is chi-square(2) independently of the angle.
	// Integrate its conditional survival, factoring out the largest exponential.
	private static NumericalEstimate twoRoots(double q, double smaller, double tolerance, int maxTerms) {
		double scale = Math.exp(-0.5 * q);
		if (scale == 0) return result(0, Double.MIN_VALUE, tolerance, 0, "polar upper bound");
		double transition = q < 1 ? 1 - Math.sqrt(q) : 1 / Math.sqrt(q);
		IntegrationOptions options = IntegrationOptions.builder()
				.tolerances(Math.min(1e-12, tolerance / scale), 0).maxEvaluations(maxTerms)
				.breakpoints(transition).build();
		IntegrationResult integral = Integrate.integrate(u -> {
			double angle = u * (Math.PI / 2);
			double sine = Math.sin(angle), cosine = Math.cos(angle);
			double variance = cosine * cosine + smaller * sine * sine;
			return Math.exp((-0.5 * q) * (1 - smaller) * sine * sine / variance);
		}, 0, 1, options);
		double value = scale * integral.result;
		double error = scale * integral.abserr + Math.ulp(value);
		boolean converged = integral.isSuccess() && error <= tolerance;
		return new NumericalEstimate(value, integral.isSuccess() ? error : 1, converged,
				integral.neval, "two-root polar quadrature", converged ? "" : "quadrature budget or precision limit");
	}

	private static NumericalEstimate result(double value, double error, double tolerance, int terms, String method) {
		boolean converged = error <= tolerance && Double.isFinite(value);
		return new NumericalEstimate(Math.max(0, Math.min(1, value)), error, converged, terms, method,
				converged ? "" : "term limit or floating-point precision prevented the requested absolute accuracy");
	}

	// Bound the omitted midpoint terms by the integral of the decreasing modulus
	// divided by pi*u. Each active root contributes (2*root*u)^(-1/2).
	private static double truncation(double[] roots, double start) {
		double logProduct = 0;
		int active = 0;
		for (double root : roots) {
			double product = 2 * root * start;
			if (product > 1) {
				logProduct += Math.log(product);
				active++;
			}
		}
		return active == 0 ? 1 : 2 * Math.exp(-0.5 * logProduct) / (Math.PI * active);
	}

	// Unsmoothed central, positive-weight specialization of Davies' Fourier inversion.
	private static NumericalEstimate davies(double q, double[] roots, double step, double tolerance, int maxTerms) {
		int terms = 1;
		double remainder = truncation(roots, 0.5 * step);
		while (terms < maxTerms && remainder > tolerance / 4) {
			terms += Math.min(terms, maxTerms - terms);
			remainder = truncation(roots, (terms - 0.5) * step);
		}
		double sum = 0.5, correction = 0, roundoff = Math.ulp(0.5);
		for (int k = 0; k < terms; k++) {
			double u = (k + 0.5) * step;
			double phase = -u * q, logModulus = 0, angles = 0;
			for (double root : roots) {
				double x = 2 * root * u;
				angles += 0.5 * Math.atan(x);
				logModulus -= 0.25 * Math.log1p(x * x);
			}
			double amplitude = Math.exp(logModulus) / (Math.PI * (k + 0.5));
			double term = amplitude * Math.sin(phase + angles) - correction;
			double updated = sum + term;
			correction = (updated - sum) - term;
			sum = updated;
			roundoff += amplitude * (Math.ulp(phase) + (roots.length + 2.0) * Math.ulp(angles));
		}
		return result(sum, tolerance / 4 + remainder + roundoff, tolerance, terms, "Davies inversion");
	}

	// Ruben's positive chi-square mixture. Its mixing-index PGF is
	// product[(1-rho_i)/(1-rho_i*z)]^(1/2). The PGF at z>1 bounds omitted mass.
	private static NumericalEstimate gammaSeries(double q, double[] roots, double minRoot, double logZ,
			double logGenerating, double coefficient, double tolerance, int maxTerms) {
		double[] rho = new double[roots.length], history = new double[roots.length];
		for (int i = 0; i < roots.length; i++) {
			double ratio = minRoot / roots[i];
			rho[i] = 1 - ratio;
		}
		double sum = 0, correction = 0, error = 1;
		for (int k = 0; k < maxTerms; k++) {
			double tail = ChiSquare.cumulative(q / minRoot, roots.length + 2.0 * k, false, false);
			double term = coefficient * tail - correction;
			double updated = sum + term;
			correction = (updated - sum) - term;
			sum = updated;
			double omitted = Math.exp(Math.min(0, logGenerating - (k + 1.0) * logZ));
			error = omitted + (roots.length + k + 4.0) * Math.ulp(sum);
			if (error <= tolerance && omitted <= 1e-8 * sum)
				return result(sum, error, tolerance, k + 1, "Ruben chi-square series");
			if (omitted < Math.ulp(sum) && error > tolerance)
				return result(sum, error, tolerance, k + 1, "Ruben chi-square series");
			if (coefficient == 0 && sum == 0)
				return result(sum, 1, tolerance, k + 1, "Ruben chi-square series");
			double next = 0;
			for (int i = 0; i < roots.length; i++) {
				history[i] = rho[i] * (history[i] + coefficient);
				next += history[i];
			}
			coefficient = next / (2.0 * (k + 1.0));
		}
		return result(sum, error, tolerance, maxTerms, "Ruben chi-square series");
	}
}
