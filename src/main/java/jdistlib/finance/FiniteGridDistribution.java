/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib.finance;

import jdistlib.AtomAwareDistribution;
import jdistlib.SupportedDistribution;
import jdistlib.generic.GenericDistribution;
import jdistlib.math.MathFunctions;

/** Immutable equally-spaced finite distribution used by exact/FFT/Panjer grids. */
public final class FiniteGridDistribution extends GenericDistribution implements AtomAwareDistribution, SupportedDistribution {
	private final double origin, step;
	private final double[] probabilities, cumulative, survival;
	private final int firstAtom, lastAtom;
	private final boolean logarithmic;

	public FiniteGridDistribution(double origin, double step, double[] probabilities) {
		if (!Double.isFinite(origin) || !(step > 0.0) || !Double.isFinite(step)
				|| probabilities == null || probabilities.length == 0)
			throw new IllegalArgumentException("finite origin, finite positive step, and probabilities required");
		this.origin = origin;
		this.step = step;
		this.probabilities = probabilities.clone();
		double previous = Double.NEGATIVE_INFINITY, total = 0.0, max = 0.0;
		double minPositive = Double.POSITIVE_INFINITY;
		int first = probabilities.length, last = 0;
		for (int i = 0; i < probabilities.length; i++) {
			double x = coordinate(i), mass = this.probabilities[i];
			if (!(x > previous) || !Double.isFinite(x))
				throw new IllegalArgumentException("grid points must be finite and distinguishable");
			if (!(mass >= 0.0) || !Double.isFinite(mass))
				throw new IllegalArgumentException("finite nonnegative probabilities required");
			previous = x;
			total += mass;
			max = Math.max(max, mass);
			if (mass > 0.0) {
				minPositive = Math.min(minPositive, mass);
				first = Math.min(first, i);
				last = i;
			}
		}
		if (max == 0.0) throw new IllegalArgumentException("positive total mass required");
		double scale = Double.isFinite(total) ? 1.0 : max;
		if (!Double.isFinite(total)) {
			total = 0.0;
			for (double weight : this.probabilities) total += weight / scale;
		}
		logarithmic = (minPositive / scale) / total < Double.MIN_NORMAL;
		double logTotal = logarithmic ? Math.log(scale) + Math.log(total) : 0;
		cumulative = new double[probabilities.length];
		survival = new double[probabilities.length];
		double sum = logarithmic ? Double.NEGATIVE_INFINITY : 0.0;
		for (int i = 0; i < probabilities.length; i++) {
			double raw = this.probabilities[i], mass = (raw / scale) / total;
			if (logarithmic) mass = mass >= Double.MIN_NORMAL ? Math.log(mass) : Math.log(raw) - logTotal;
			this.probabilities[i] = mass;
			sum = logarithmic ? MathFunctions.logspace_add(sum, mass) : sum + mass;
			cumulative[i] = Math.min(logarithmic ? 0.0 : 1.0, sum);
		}
		firstAtom = first;
		lastAtom = last;
		sum = logarithmic ? Double.NEGATIVE_INFINITY : 0.0;
		for (int i = probabilities.length - 1; i >= 0; i--) {
			survival[i] = Math.min(logarithmic ? 0.0 : 1.0, sum);
			sum = logarithmic ? MathFunctions.logspace_add(sum, this.probabilities[i]) : sum + this.probabilities[i];
		}
	}

	public double getOrigin() { return origin; }
	public double getStep() { return step; }
	public double[] getProbabilities() {
		double[] result = probabilities.clone();
		if (logarithmic) for (int i = 0; i < result.length; i++) result[i] = Math.exp(result[i]);
		return result;
	}

	@Override public double density(double x, boolean log) {
		if (Double.isNaN(x)) return Double.NaN;
		int i = floorIndex(x);
		if (i < 0 || coordinate(i) != x) return log ? Double.NEGATIVE_INFINITY : 0.0;
		double mass = probabilities[i];
		return log == logarithmic ? mass : (log ? Math.log(mass) : Math.exp(mass));
	}

	@Override public double cumulative(double x, boolean lowerTail, boolean logP) {
		if (Double.isNaN(x)) return Double.NaN;
		return cumulativeAt(floorIndex(x), lowerTail, logP);
	}

	private double cumulativeAt(int i, boolean lowerTail, boolean logP) {
		if (i < firstAtom || i >= lastAtom) {
			boolean one = (i >= lastAtom) == lowerTail;
			return one ? (logP ? 0.0 : 1.0) : (logP ? Double.NEGATIVE_INFINITY : 0.0);
		}
		double lower = cumulative[i], upper = survival[i];
		double tail = lowerTail ? lower : upper;
		if (logarithmic) {
			if (tail > -Math.log(2)) tail = Math.log1p(-Math.exp(lowerTail ? upper : lower));
			return logP ? tail : Math.exp(tail);
		}
		if (!logP) return tail;
		return tail <= 0.5 ? Math.log(tail) : Math.log1p(-(lowerTail ? upper : lower));
	}

	@Override public double quantile(double p, boolean lowerTail, boolean logP) {
		if (Double.isNaN(p) || (logP ? p > 0.0 : p < 0.0 || p > 1.0)) return Double.NaN;
		if (p == (logP ? Double.NEGATIVE_INFINITY : 0.0))
			return lowerTail ? getLowerBound() : getUpperBound();
		if (p == (logP ? 0.0 : 1.0)) return lowerTail ? getUpperBound() : getLowerBound();
		int lo = firstAtom, hi = lastAtom;
		while (lo < hi) {
			int mid = (lo + hi) >>> 1;
			double tail = cumulativeAt(mid, lowerTail, logP);
			if (lowerTail ? tail < p : tail > p) lo = mid + 1;
			else hi = mid;
		}
		return coordinate(lo);
	}

	@Override public double random() { return quantile(random.nextDouble(), true, false); }

	@Override public double atomProbability(double x) {
		return density(x, false);
	}

	private int floorIndex(double x) {
		if (x < origin) return -1;
		int last = probabilities.length - 1;
		if (x >= coordinate(last)) return last;
		int i = Math.min(last, (int) ((x - origin) / step));
		// Division can round across a grid boundary. Compare with the actual atom.
		while (i > 0 && coordinate(i) > x) i--;
		while (i < last && coordinate(i + 1) <= x) i++;
		return i;
	}

	private double coordinate(int index) { return origin + index * step; }
	@Override public double getLowerBound() { return coordinate(firstAtom); }
	@Override public double getUpperBound() { return coordinate(lastAtom); }
}
