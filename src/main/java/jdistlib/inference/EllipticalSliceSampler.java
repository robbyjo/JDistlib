/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib.inference;

import jdistlib.rng.RandomEngine;

/** Tuning-free elliptical slice sampler; target is the likelihood-only log density. */
public final class EllipticalSliceSampler implements Sampler {
	private final GaussianReference reference;
	public EllipticalSliceSampler(GaussianReference reference) {
		if (reference == null) throw new IllegalArgumentException("Gaussian reference required");
		this.reference = reference;
	}
	@Override public ChainResult sample(LogDensity likelihood, double[] initialState,
			SamplingOptions options, RandomEngine random) {
		if (likelihood == null || initialState == null || options == null || random == null)
			throw new IllegalArgumentException("likelihood, state, options and random are required");
		double[] mean = reference.mean(); double[] state = initialState.clone();
		if (mean.length != state.length) throw new IllegalArgumentException("reference dimension mismatch");
		double value = likelihood.logDensity(state); ChainAccumulator output = new ChainAccumulator();
		if (!Double.isFinite(value))
			return output.result(state, value, 0, random, null, ChainResult.Status.INVALID_INITIAL_STATE);
		int total = options.warmupIterations() + options.sampleIterations() * options.thinning();
		int warmupAccepted = 0;
		for (int iteration = 0; iteration < total; iteration++) {
			if (options.cancelled()) {
				int warmup = Math.min(iteration, options.warmupIterations());
				return output.result(state, value, iteration, random, warmup(warmup, warmupAccepted),
						ChainResult.Status.CANCELLED);
			}
			double[] nu = reference.random(random);
			for (int i = 0; i < nu.length; i++) nu[i] -= mean[i];
			double threshold = value + Math.log(Math.max(Double.MIN_VALUE, random.nextDouble()));
			double angle = 2.0 * Math.PI * random.nextDouble();
			double lower = angle - 2.0 * Math.PI, upper = angle;
			double[] proposal = new double[state.length]; double proposed = Double.NEGATIVE_INFINITY;
			int attempts = 0;
			while (attempts < options.maximumSliceSteps()) {
				attempts++;
				double cosine = Math.cos(angle), sine = Math.sin(angle);
				for (int i = 0; i < state.length; i++) proposal[i] = mean[i]
						+ (state[i] - mean[i]) * cosine + nu[i] * sine;
				proposed = likelihood.logDensity(proposal);
				if (Double.isFinite(proposed) && proposed >= threshold) break;
				if (angle < 0.0) lower = angle; else upper = angle;
				angle = lower + random.nextDouble() * (upper - lower);
			}
			boolean moved = Double.isFinite(proposed) && proposed >= threshold;
			if (moved) {
				state = proposal; value = proposed;
				if (iteration < options.warmupIterations()) warmupAccepted++;
			}
			IterationStats stats = new IterationStats(moved, moved ? 1.0 : 0.0,
					Double.NaN, Double.NaN, Double.NaN, false, 0, attempts);
			if (iteration >= options.warmupIterations()
					&& (iteration - options.warmupIterations() + 1) % options.thinning() == 0)
				output.retain(options, state, value, stats);
			options.progress(iteration + 1, total,
					iteration < options.warmupIterations(), stats);
		}
		return output.result(state, value, total, random,
				warmup(options.warmupIterations(), warmupAccepted), ChainResult.Status.SUCCESS);
	}

	private static WarmupResult warmup(int completed, int accepted) {
		return new WarmupResult(completed, Double.NaN, Double.NaN, null,
				completed == 0 ? Double.NaN : (double) accepted / completed);
	}
}
