/* GPL-2.0-or-later */
package jdistlib;

import java.util.Arrays;
import jdistlib.rng.MersenneTwister;
import jdistlib.rng.RandomEngine;

/** A positive-definite multivariate normal conditioned on an axis-aligned box. */
public final class TruncatedMultivariateNormal {
	private final int dimension;
	private final int[] order;
	private final double[] mean, lower, upper, tilt;
	private final MultivariateDistributionUtil.Factor factor;
	private final Normal standard = new Normal();
	private final boolean constantWeight;
	private final double logEnvelope, logMass;
	private final MultivariateProbabilityResult acceptance;

	public TruncatedMultivariateNormal(double[] mean, double[][] covariance, double[] lower, double[] upper) {
		this(mean, covariance, lower, upper, new MultivariateProbabilityOptions(), new MersenneTwister(438734L));
	}

	/**
	 * Prepares the proposal and estimates its mean acceptance by randomized quadrature.
	 * Tolerances apply to that scaled integral, so boxes with underflowing ordinary
	 * probability can still have a usable log normalizer. Sampling uses a separate stream.
	 */
	public TruncatedMultivariateNormal(double[] location, double[][] covariance, double[] lowerBounds,
			double[] upperBounds, MultivariateProbabilityOptions options, RandomEngine integrationRandom) {
		if (MultivariateDistributionUtil.factor(location, covariance) == null
				|| lowerBounds == null || upperBounds == null || lowerBounds.length != location.length
				|| upperBounds.length != location.length || options == null || !options.isValid()
				|| integrationRandom == null) throw new IllegalArgumentException("invalid box, covariance or integration options");
		dimension = location.length;
		Integer[] indices = new Integer[dimension];
		double[] marginal = new double[dimension];
		for (int i = 0; i < dimension; i++) {
			if (!(lowerBounds[i] < upperBounds[i])) throw new IllegalArgumentException("box must have positive widths");
			double sd = Math.sqrt(covariance[i][i]);
			marginal[i] = standard.logIntervalProbability((lowerBounds[i] - location[i]) / sd,
					(upperBounds[i] - location[i]) / sd);
			indices[i] = i;
		}
		Arrays.sort(indices, (a, b) -> Double.compare(marginal[a], marginal[b]));
		order = new int[dimension];
		mean = new double[dimension];
		lower = new double[dimension];
		upper = new double[dimension];
		double[][] sorted = new double[dimension][dimension];
		for (int i = 0; i < dimension; i++) {
			int index = indices[i];
			order[i] = index;
			mean[i] = location[index];
			lower[i] = lowerBounds[index];
			upper[i] = upperBounds[index];
			for (int j = 0; j < dimension; j++) sorted[i][j] = covariance[index][indices[j]];
		}
		factor = MultivariateDistributionUtil.factor(mean, sorted);
		if (factor == null) throw new IllegalArgumentException("covariance loses positive definiteness on reordering");
		tilt = new double[dimension];
		// With zero tilt, rows independent of earlier coordinates have constant
		// mass. Every other conditional mass is bounded by one.
		boolean constant = true;
		double bound = 0;
		for (int i = 0; i < dimension; i++) {
			boolean independent = true;
			for (int j = 0; j < i; j++) independent &= factor.lower[i][j] == 0;
			if (independent) bound += marginal[order[i]];
			else if (lower[i] != Double.NEGATIVE_INFINITY || upper[i] != Double.POSITIVE_INFINITY) constant = false;
		}
		constantWeight = constant;
		if (!constant) bound = prepareTilt(bound);
		if (!Double.isFinite(bound)) throw new ArithmeticException("log box envelope exceeds numerical range");
		logEnvelope = bound;
		if (constant) {
			acceptance = new MultivariateProbabilityResult(1, 0, 0, 0);
		} else {
			MultivariateProbabilityResult estimate = MultivariateProbability.integrate(new MultivariateProbability.Integrand() {
				private final double[] latent = new double[dimension];
				public int dimension() { return dimension; }
				public double value(double[] uniforms) { return Math.exp(propose(uniforms, latent)); }
			}, options, integrationRandom);
			acceptance = estimate.probability == 0 ? new MultivariateProbabilityResult(0, 1,
					estimate.evaluations, MultivariateProbabilityResult.MAX_EVALUATIONS_REACHED) : estimate;
		}
		logMass = Math.min(0, bound + Math.log(acceptance.probability));
	}

	// Botev's sequential exponential tilt. For a fixed pivot the log weight
	// is concave in z. Choose the tilts backwards to make its gradient zero
	// there, making the tangent a global constant upper bound. Forward sweeps
	// move the pivot towards the tilted conditional means to tighten that bound.
	private double prepareTilt(double best) {
		double[] pivot = new double[dimension], candidate = new double[dimension], means = new double[dimension];
		for (int i = 0; i < dimension; i++) {
			double center = conditionalMean(i, pivot), sd = factor.lower[i][i];
			pivot[i] = Math.max((lower[i] - center) / sd, Math.min(0, (upper[i] - center) / sd));
		}
		for (int sweep = 0; sweep < 32; sweep++) {
			Arrays.fill(candidate, 0);
			double bound = 0, magnitude = 1;
			for (int i = dimension - 1; i >= 0; i--) {
				double center = conditionalMean(i, pivot), sd = factor.lower[i][i];
				double shift = candidate[i];
				double a = (lower[i] - center) / sd - shift;
				double b = (upper[i] - center) / sd - shift;
				double mass = standard.logIntervalProbability(a, b);
				double slope = truncatedMean(a, b, mass);
				means[i] = shift + slope;
				for (int j = 0; j < i; j++) candidate[j] += (factor.lower[i][j] / sd) * slope;
				double linear = shift * (0.5 * shift - pivot[i]);
				bound += mass + linear;
				magnitude += Math.abs(mass) + Math.abs(linear);
			}
			// Leave slack for evaluating the envelope and log weights in double precision.
			bound += (64.0 * dimension) * Math.ulp(magnitude);
			if (!Double.isFinite(bound)) break;
			if (bound < best) {
				best = bound;
				System.arraycopy(candidate, 0, tilt, 0, dimension);
			}
			double change = 0;
			for (int i = 0; i < dimension; i++) {
				double delta = 0.5 * (means[i] - pivot[i]);
				pivot[i] += delta;
				change = Math.max(change, Math.abs(delta));
			}
			if (change < 1e-9) break;
		}
		return best;
	}

	private static double truncatedMean(double a, double b, double mass) {
		if (!Double.isFinite(mass)) return Double.NaN;
		if (a == -b) return 0;
		double width = b - a, midpoint = a + 0.5 * width;
		if (width * (1 + Math.abs(midpoint)) < 1e-4)
			return midpoint - (midpoint * width) * width / 12;
		boolean positive = Math.abs(a) < Math.abs(b);
		double peak = Normal.density(positive ? a : b, 0, 1, true);
		double logRatio = -Math.abs((0.5 * a + 0.5 * b) * width);
		double magnitude = Math.exp(peak - mass) * -Math.expm1(logRatio);
		return Math.max(a, Math.min(b, positive ? magnitude : -magnitude));
	}

	private double conditionalMean(int i, double[] latent) {
		double center = mean[i];
		for (int j = 0; j < i; j++) center += factor.lower[i][j] * latent[j];
		return center;
	}

	private double propose(double[] uniforms, double[] latent) {
		double weight = 0;
		for (int i = 0; i < dimension; i++) {
			double center = conditionalMean(i, latent), sd = factor.lower[i][i];
			double a = (lower[i] - center) / sd - tilt[i];
			double b = (upper[i] - center) / sd - tilt[i];
			double mass = standard.logIntervalProbability(a, b);
			double u = Math.max(Double.MIN_VALUE, Math.min(Math.nextDown(1.0), uniforms[i]));
			latent[i] = tilt[i] + truncatedQuantile(a, b, mass, u);
			weight += mass + tilt[i] * (0.5 * tilt[i] - latent[i]);
		}
		if (constantWeight) return 0;
		double logRatio = weight - logEnvelope;
		if (Double.isNaN(logRatio) || logRatio > 128.0 * dimension * Math.ulp(Math.max(1, Math.abs(logEnvelope))))
			throw new ArithmeticException("truncated normal proposal exceeded its numerical envelope");
		return Math.min(0, logRatio);
	}

	private double truncatedQuantile(double a, double b, double mass, double u) {
		// A CDF endpoint can round to its neighbour for a very narrow central box.
		double width = b - a;
		if (width * (1 + Math.abs(a)) < 1e-7) {
			// Second-order inverse of the local Gaussian integral. The omitted
			// displacement as a fraction of the interval is cubic in width * (1 + |a|).
			double slope = a * width;
			double curvature = slope * slope - width * width;
			double first = -0.5 * slope * u * (1 - u);
			double second = slope * u * first + curvature * u * (1 - u * u) / 6;
			return a + width * (u + first + second);
		}
		double left = DistributionUtil.logAdd(Normal.cumulative(a, 0, 1, true, true), Math.log(u) + mass);
		double right = DistributionUtil.logAdd(Normal.cumulative(b, 0, 1, false, true), Math.log1p(-u) + mass);
		double z = Normal.quantile(Math.min(left, right), 0, 1, left <= right, true);
		return Math.min(b, Math.max(a, z));
	}

	/** Log probability of the original Gaussian falling inside the box. */
	public double getLogProbability() { return logMass; }

	/** Estimate, error indicator, evaluation count and convergence status of the scaled normalizer. */
	public MultivariateProbabilityResult getAcceptanceEstimate() { return acceptance; }

	/** Conditional density. A failed normalization is reported explicitly. */
	public double density(double[] x, boolean log) {
		if (x == null || x.length != dimension) throw new IllegalArgumentException("point dimension mismatch");
		double[] sorted = new double[dimension];
		for (int i = 0; i < dimension; i++) {
			sorted[i] = x[order[i]];
			if (Double.isNaN(sorted[i])) return Double.NaN;
			if (sorted[i] < lower[i] || sorted[i] > upper[i]) return log ? Double.NEGATIVE_INFINITY : 0;
		}
		if (!acceptance.isConverged() || !Double.isFinite(logMass))
			throw new IllegalStateException("box probability did not converge");
		double quadratic = MultivariateDistributionUtil.quadratic(sorted, mean, factor);
		double value = -0.5 * (dimension * Math.log(2 * Math.PI) + factor.logDeterminant + quadratic) - logMass;
		return log ? value : Math.exp(value);
	}

	/** Draws one independent sample with at most 100,000 proposals. */
	public double[] random(RandomEngine random) { return random(random, 100000); }

	/** Draws one independent sample or throws when the proposal budget is exhausted. */
	public double[] random(RandomEngine random, int maxProposals) {
		if (random == null || maxProposals < 1) throw new IllegalArgumentException("stream and positive budget required");
		double[] uniforms = new double[dimension], latent = new double[dimension];
		for (int attempt = 0; attempt < maxProposals; attempt++) {
			for (int i = 0; i < dimension; i++) uniforms[i] = random.nextDouble();
			double ratio = propose(uniforms, latent);
			if (constantWeight || Math.log(random.nextDouble()) < ratio) {
				double[] sample = new double[dimension];
				for (int i = 0; i < dimension; i++) {
					double value = conditionalMean(i, latent) + factor.lower[i][i] * latent[i];
					sample[order[i]] = Math.min(upper[i], Math.max(lower[i], value));
				}
				return sample;
			}
		}
		throw new IllegalStateException("truncated normal proposal budget exhausted");
	}
}
