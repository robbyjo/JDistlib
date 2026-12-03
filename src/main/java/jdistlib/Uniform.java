/*
 *  Mathlib : A C Library of Special Functions
 *  Copyright (C) 1998   Ross Ihaka
 *  Copyright (C) 2000-9 The R Development Core Team
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program; if not, a copy is available at
 *  http://www.r-project.org/Licenses/
 */
package jdistlib;

import static java.lang.Math.*;

import jdistlib.generic.GenericDistribution;
import jdistlib.math.MathFunctions;
import jdistlib.rng.RandomEngine;

public class Uniform extends GenericDistribution {
	public static final double density(double x, double a, double b, boolean give_log) {
		if (Double.isNaN(x) || Double.isNaN(a) || Double.isNaN(b)) return x + a + b;
		if (b <= a) return Double.NaN;

		if (a <= x && x <= b) {
			double width = b - a;
			if (Double.isFinite(width)) return give_log ? -log(width) : 1. / width;
			double halfWidth = b * 0.5 - a * 0.5;
			return give_log ? -log(halfWidth) - log(2) : 0.5 / halfWidth;
		}
		return (give_log ? Double.NEGATIVE_INFINITY : 0.);
	}

	public static final double cumulative(double x, double a, double b, boolean lower_tail, boolean log_p) {
		if (Double.isNaN(x) || Double.isNaN(a) || Double.isNaN(b)) return x + a + b;
		if (b < a || MathFunctions.isInfinite(a) || MathFunctions.isInfinite(b)) return Double.NaN;
		if (x >= b) return (lower_tail ? (log_p ? 0. : 1.) : (log_p ? Double.NEGATIVE_INFINITY : 0.));
		if (x <= a) return (lower_tail ? (log_p ? Double.NEGATIVE_INFINITY : 0.) : (log_p ? 0. : 1.));
		double left = x - a, right = b - x;
		boolean smaller = left <= right;
		double distance = smaller ? left : right;
		double width = b - a;
		double fraction = Double.isFinite(width) ? distance / width
				: (0.5 * distance) / (0.5 * b - 0.5 * a);
		if (lower_tail != smaller) return log_p ? log1p(-fraction) : 1 - fraction;
		if (!log_p) return fraction;
		if (fraction >= Double.MIN_NORMAL) return log(fraction);
		double logWidth = Double.isFinite(width) ? log(width) : log(0.5 * b - 0.5 * a) + log(2);
		return log(distance) - logWidth;
	}

	public static final double quantile(double p, double a, double b, boolean lower_tail, boolean log_p) {
		if (Double.isNaN(p) || Double.isNaN(a) || Double.isNaN(b)) return p + a + b;
		//R_Q_P01_check(p);
		if ((log_p	&& p > 0) || (!log_p && (p < 0 || p > 1)) ) return Double.NaN;
		if (MathFunctions.isInfinite(a) || MathFunctions.isInfinite(b) || b < a) return Double.NaN;
		if (b == a) return a;

		boolean near = p <= (log_p ? -log(2) : 0.5);
		double fraction = near ? (log_p ? exp(p) : p) : (log_p ? -expm1(p) : 1 - p);
		double width = b - a;
		double distance;
		if (log_p && near && fraction < Double.MIN_NORMAL) {
			double logWidth = Double.isFinite(width) ? log(width) : log(0.5 * b - 0.5 * a) + log(2);
			distance = exp(p + logWidth);
		} else {
			distance = Double.isFinite(width) ? fraction * width : (2 * fraction) * (0.5 * b - 0.5 * a);
		}
		return near == lower_tail ? a + distance : b - distance;
	}

	public static final double random(double a, double b, RandomEngine random) {
		if (!Double.isFinite(a) || !Double.isFinite(b) || b < a) return Double.NaN;
		if (a == b)
			return a;
		else {
			double u;
			/* This is true of all builtin generators, but protect against user-supplied ones */
			do {u = random.nextDouble();} while (u <= 0 || u >= 1);
			double width = b - a;
			return Double.isFinite(width) ? a + width * u : (1 - u) * a + u * b;
		}
	}

	public static final double[] random(int n, double a, double b, RandomEngine random) {
		double[] rand = new double[n];
		for (int i = 0; i < n; i++)
			rand[i] = random(a, b, random);
		return rand;
	}

	protected double a, b;

	public Uniform(double a, double b)
	{	this.a = a; this.b = b; }

	@Override
	public double density(double x, boolean log) {
		return density(x, a, b, log);
	}

	@Override
	public double cumulative(double p, boolean lower_tail, boolean log_p) {
		return cumulative(p, a, b, lower_tail, log_p);
	}

	@Override
	public double quantile(double q, boolean lower_tail, boolean log_p) {
		return quantile(q, a, b, lower_tail, log_p);
	}

	@Override
	public double random() {
		return random(a, b, random);
	}
}
