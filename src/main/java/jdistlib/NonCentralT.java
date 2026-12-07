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
import static jdistlib.math.Constants.*;
import static jdistlib.math.MathFunctions.*;

import java.util.Arrays;

import jdistlib.exception.PrecisionException;
import jdistlib.generic.GenericDistribution;
import jdistlib.math.Integrate;
import jdistlib.math.IntegrationResult;
import jdistlib.math.MathFunctions;
import jdistlib.rng.RandomEngine;
import jdistlib.util.Debug;

public class NonCentralT extends GenericDistribution {
	private static final double DIRECT_DENSITY_MAX_Z = 0.05;
	private static final double DIRECT_DENSITY_MAX_DF = 1e5;
	private static final double DIRECT_DENSITY_MAX_PRODUCT = 2.0;

	private static double largeNoncentralityCumulative(final double t,
			final double df, final double ncp, final boolean lowerTail) {
		/* Condition on the standard-normal numerator Z.  For t > 0,
		 *
		 * P(T <= t) = Phi(-ncp) + integral phi(z)
		 *                 P(ChiSq(df) >= df*((z+ncp)/t)^2) dz,
		 *
		 * where the integral starts at -ncp.  This formulation stays scaled
		 * when exp(-ncp^2/2) underflows in AS 243. */
		double result = lowerTail
				? Normal.cumulative(-ncp, 0.0, 1.0, true, false) : 0.0;
		double lower = max(-ncp, -10.0);
		if (!(lower < 10.0)) return result;

		double transition = t - ncp;
		double[] points = {lower, -5.0, 0.0, 5.0, transition, 10.0};
		Arrays.sort(points);
		double correction = 0.0;
		double from = lower;
		for (int i = 0; i < points.length; i++) {
			double to = points[i];
			if (!(to > from) || to > 10.0) continue;
			final boolean requestedLower = lowerTail;
			IntegrationResult part = Integrate.integrate(z -> {
				double ratio = (z + ncp) / t;
				double threshold = df * ratio * ratio;
				double conditional = ChiSquare.cumulative(
						threshold, df, !requestedLower, false);
				return Normal.density(z, 0.0, 1.0, false) * conditional;
			}, from, to, 1e-14, 1e-13, 200);
			if (!part.isSuccess() || !Double.isFinite(part.result))
				return Double.NaN;
			double adjusted = part.result - correction;
			double next = result + adjusted;
			correction = (next - result) - adjusted;
			result = next;
			from = to;
			if (from == 10.0) break;
		}
		return min(max(result, 0.0), 1.0);
	}

	/**<pre>
	 *    From Johnson, Kotz and Balakrishnan (1995) [2nd ed.; formula (31.15), p.516],
	 *    the non-central t density is
	 *
	 *      f(x, df, ncp) =
	 *            df^(df/2) * exp(-.5*ncp^2) /
	 *            (sqrt(pi)*gamma(df/2)*(df+x^2)^((df+1)/2)) *
	 *            sum_{k=0}^Inf  gamma((df + k + df)/2)*ncp^k /
	 *                            prod(1:k)*(2*x^2/(df+x^2))^(k/2)
	 *
	 *
	 *    The functional relationship
	 *
	 *	   f(x, df, ncp) = df/x *
	 *			      (F(sqrt((df+2)/df)*x, df+2, ncp) - F(x, df, ncp))
	 *
	 *    is used to evaluate the density at x != 0 and
	 *
	 *	   f(0, df, ncp) = exp(-.5*ncp^2) /
	 *				(sqrt(pi)*sqrt(df)*gamma(df/2))*gamma((df+1)/2)
	 *
	 *    is used for x=0.
	 *
	 *    All calculations are done on log-scale to increase stability.
	 * </pre>
	 */
	public static final double density(double x, double df, double ncp, boolean give_log) {
		double u;
		if (Double.isNaN(x) || Double.isNaN(df)) return x + df;

		/* If non-positive df then error */
		if (df <= 0.0) return Double.NaN;

		if(ncp == 0.0) return T.density(x, df, give_log);

		/* If x is infinite then return 0 */
		if(MathFunctions.isInfinite(x)) return (give_log ? Double.NEGATIVE_INFINITY : 0.);

		/* If infinite df then the density is identical to a
	       normal distribution with mean = ncp.  However, the formula
	       loses a lot of accuracy around df=1e9
		 */
		if(MathFunctions.isInfinite(df) || df > 1e8)
			return Normal.density(x, ncp, 1., give_log);

		/* A direct hypergeometric representation avoids subtracting nearly
		 * equal CDFs around the mode (R PR#17519).  Limit it to the rapidly
		 * convergent region; the established CDF identity remains the fallback
		 * for tails and large noncentralities. */
		if (x != 0.0) {
			double direct = directDensityLog(x, df, ncp);
			if (Double.isFinite(direct)) return give_log ? direct : exp(direct);
		}

		/* Do calculations on log scale to stabilize */

		/* Consider two cases: x ~= 0 or not */
		if (abs(x) > sqrt(df * DBL_EPSILON)) {
			u = log(df) - log(abs(x)) +
					log(abs(cumulative(x*sqrt((df+2)/df), df+2, ncp, true, false) -
							cumulative(x, df, ncp, true, false)));
			/* FIXME: the above still suffers from cancellation (but not horribly) */
		}
		else {  /* x ~= 0 : -> same value as for  x = 0 */
			u = lgammafn((df+1)/2) - lgammafn(df/2)
					- (M_LN_SQRT_PI + 0.5*(log(df) + ncp*ncp));
		}

		return (give_log ? u : exp(u));
	}

	private static double directDensityLog(double x, double df, double ncp) {
		double product = ncp * x;
		double xSquaredOverDf = x * x / df;
		double z = product * product / (2 * (df + x * x));
		if (!Double.isFinite(z) || !Double.isFinite(xSquaredOverDf)
				|| z > DIRECT_DENSITY_MAX_Z
				|| df > DIRECT_DENSITY_MAX_DF
				|| abs(product) > DIRECT_DENSITY_MAX_PRODUCT)
			return Double.NaN;

		double firstHypergeometric = hypergeometric1F1(df / 2 + 1, 1.5, z);
		double secondHypergeometric = hypergeometric1F1((df + 1) / 2, 0.5, z);
		if (!(firstHypergeometric > 0.0) || !(secondHypergeometric > 0.0)
				|| !Double.isFinite(firstHypergeometric)
				|| !Double.isFinite(secondHypergeometric))
			return Double.NaN;

		double logL = -log(df) - log1p(xSquaredOverDf);
		double logPrefactor = -df / 2 * log1p(xSquaredOverDf)
				- ncp * ncp / 2;
		double firstPart = lgammafn(df + 1) - df * M_LN2 - lgammafn(df / 2);
		double logFirst = logPrefactor + firstPart
				- lgammafn((df + 1) / 2) + M_LN2 / 2
				+ log(abs(product)) + log(firstHypergeometric) + logL;
		double logSecond = logPrefactor + firstPart
				- lgammafn(df / 2 + 1) + log(secondHypergeometric) + logL / 2;
		if (product > 0.0) return logspace_add(logFirst, logSecond);
		if (logSecond <= logFirst) return Double.NaN;
		return logspace_sub(logSecond, logFirst);
	}

	private static double hypergeometric1F1(double a, double b, double z) {
		double sum = 1.0;
		double correction = 0.0;
		double term = 1.0;
		for (int k = 1; k <= 10000; k++) {
			term *= (a + k - 1) / (b + k - 1) * z / k;
			if (!Double.isFinite(term)) return Double.NaN;
			double adjusted = term - correction;
			double next = sum + adjusted;
			correction = (next - sum) - adjusted;
			sum = next;
			if (term <= 4 * DBL_EPSILON * sum) return sum;
		}
		return Double.NaN;
	}

	/*  Algorithm AS 243  Lenth,R.V. (1989). Appl. Statist., Vol.38, 185-189.
	 *  ----------------
	 *  Cumulative probability at t of the non-central t-distribution
	 *  with df degrees of freedom (may be fractional) and non-centrality
	 *  parameter delta.
	 *
	 *  NOTE
	 *
	 *    Requires the following auxiliary routines:
	 *
	 *	lgammafn(x)	- log gamma function
	 *	pbeta(x, a, b)	- incomplete beta function
	 *	pnorm(x)	- normal distribution function
	 *
	 *  CONSTANTS
	 *
	 *    M_SQRT_2dPI  = 1/ {gamma(1.5) * sqrt(2)} = sqrt(2 / pi)
	 *    M_LN_SQRT_PI = ln(sqrt(pi)) = ln(pi)/2
	 */
	@SuppressWarnings("unused")
	public static final double cumulative(double t, double df, double ncp, boolean lower_tail, boolean log_p) {
		double albeta, a, b, del, errbd, lambda, rxb, tt, x;
		/* long */ double geven, godd, p, q, s, tnc, xeven, xodd; // TODO long double
		int it; boolean negdel;
		String exception = null;

		/* note - itrmax and errmax may be changed to suit one's needs. */

		final int itrmax = 1000;
		final double errmax = 1.e-12;

		if (df <= 0.0) return Double.NaN;
		if(ncp == 0.0) return T.cumulative(t, df, lower_tail, log_p);

		if(MathFunctions.isInfinite(t)) {
			return (t < 0) ?
				(lower_tail ? (log_p ? Double.NEGATIVE_INFINITY : 0.) : (log_p ? 0. : 1.)) :
				(lower_tail ? (log_p ? 0. : 1.) : (log_p ? Double.NEGATIVE_INFINITY : 0.));
		}
		if (t >= 0.) {
			negdel = false; tt = t;	 del = ncp;
		}
		else {
			negdel = true;	tt = -t; del = -ncp;
		}

		if (tt == 0.0)
			return Normal.cumulative(0.0, ncp, 1.0, lower_tail, log_p);

		if (df > 4e5) {
			/* Approx. from	 Abramowitz & Stegun 26.7.10 (p.949) */
			s = 1./(4.*df);

			return Normal.cumulative(tt*(1. - s), del, sqrt(1. + tt*tt*2.*s),
					lower_tail != negdel, log_p);
		}
		if (del * del > 2 * M_LN2 * (-(DBL_MIN_EXP))) {
			boolean effectiveLowerTail = lower_tail != negdel;
			double probability = largeNoncentralityCumulative(
					tt, df, del, effectiveLowerTail);
			if (Double.isFinite(probability) && probability > 0.0
					&& probability < 1.0)
				return log_p ? log(probability) : probability;
			/* Preserve representable extreme log tails if ordinary quadrature
			 * saturates at a boundary. */
			s = 1./(4.*df);
			return Normal.cumulative(tt*(1. - s), del,
					sqrt(1. + tt*tt*2.*s), effectiveLowerTail, log_p);
		}

		/* initialize twin series */
		/* Guenther, J. (1978). Statist. Computn. Simuln. vol.6, 199. */

		x = t * t;
		rxb = df/(x + df);/* := (1 - x) {x below} -- but more accurately */
		x = x / (x + df);/* in [0,1) */
		if (x > 0.) {/* <==>  t != 0 */
			lambda = del * del;
			p = .5 * exp(-.5 * lambda);
			if(p == 0.) { /* underflow! */

				/*========== really use an other algorithm for this case !!! */
				//ML_ERROR(ME_UNDERFLOW, "pnt");
				//ML_ERROR(ME_RANGE, "pnt"); /* |ncp| too large */
				System.err.println("Underflow error in NonCentralT.cumulative");
				if (Debug.warningAsError) throw new PrecisionException("Underflow error in NonCentralT.cumulative", lower_tail ? (log_p ? Double.NEGATIVE_INFINITY : 0.) : (log_p ? 0. : 1.));
				return (lower_tail ? (log_p ? Double.NEGATIVE_INFINITY : 0.) : (log_p ? 0. : 1.));
			}
			q = M_SQRT_2dPI * p * del;
			s = .5 - p;
			/* s = 0.5 - p = 0.5*(1 - exp(-.5 L)) =  -0.5*expm1(-.5 L)) */
			if(s < 1e-7)
				s = -0.5 * expm1(-0.5 * lambda);
			a = .5;
			b = .5 * df;
			/* rxb = (1 - x) ^ b   [ ~= 1 - b*x for tiny x --> see 'xeven' below]
			 *       where '(1 - x)' =: rxb {accurately!} above */
			rxb = pow(rxb, b);
			albeta = M_LN_SQRT_PI + lgammafn(b) - lgammafn(.5 + b);
			xodd = Beta.cumulative(x, a, b, /*lower*/true, /*log_p*/false);
			godd = 2. * rxb * exp(a * log(x) - albeta);
			tnc = b * x;
			xeven = (tnc < DBL_EPSILON) ? tnc : 1. - rxb;
			geven = tnc * rxb;
			tnc = p * xodd + q * xeven;

			boolean conv = false;
			/* repeat until convergence or iteration limit */
			for(it = 1; it <= itrmax; it++) {
				a += 1.;
				xodd  -= godd;
				xeven -= geven;
				godd  *= x * (a + b - 1.) / a;
				geven *= x * (a + b - .5) / (a + .5);
				p *= lambda / (2 * it);
				q *= lambda / (2 * it + 1);
				tnc += p * xodd + q * xeven;
				s -= p;
				/* R 2.4.0 added test for rounding error here. */
				if(s < -1.e-10) { /* happens e.g. for (t,df,ncp)=(40,10,38.5), after 799 it.*/
					//ML_ERROR(ME_PRECISION, "pnt");
					System.err.println("Precision error in NonCentralT.cumulative");
					if (Debug.warningAsError && exception == null) exception = "Underflow error in NonCentralT.cumulative";
					//goto finis;
					break;
				}
				if(s <= 0 && it > 1) { conv = true; break; } // goto finis;
				errbd = 2. * s * (xodd - godd);
				if(abs(errbd) < errmax) { conv = true; break; } //goto finis;/*convergence*/
			}
			/* non-convergence:*/
			//ML_ERROR(ME_NOCONV, "pnt");
			if (!conv) {
				System.err.println("Non-convergence error in NonCentralT.cumulative");
				if (Debug.warningAsError && exception == null) exception = "Underflow error in NonCentralT.cumulative";
			}
		} else { /* x = t = 0 */
			tnc = 0.;
		}
		//finis:
		tnc += Normal.cumulative(- del, 0., 1., /*lower*/true, /*log_p*/false);

		lower_tail = lower_tail != negdel; /* xor */
		if(tnc > 1 - 1e-10 && lower_tail) {
			//ML_ERROR(ME_PRECISION, "pnt{final}");
			System.err.println("Precision error in final section of NonCentralT.cumulative");
			if (Debug.warningAsError && exception == null) exception = "Precision error in final section of NonCentralT.cumulative";
		}

		//return R_DT_val(min(tnc, 1.) /* Precaution */);
		tnc = min(tnc, 1.);
		tnc = (lower_tail ? (log_p ? log(tnc) : (tnc))  : (log_p	? log1p(-(tnc)) : (0.5 - (tnc) + 0.5)));
		if (exception != null) throw new PrecisionException(exception, tnc);
		return tnc;
	}

	public static final double quantile(double p, double df, double ncp, boolean lower_tail, boolean log_p) {
		final double accu = 1e-13;
		final double Eps = 1e-11; /* must be > accu */

		double ux, lx, nx, pp;

		if (Double.isNaN(p) || Double.isNaN(df) || Double.isNaN(ncp)) return p + df + ncp;
		if (MathFunctions.isInfinite(df))
			return Normal.quantile(p, ncp, 1, lower_tail, log_p); // Fix for Bug#16475

		/* Was
		 * df = floor(df + 0.5);
		 * if (df < 1 || ncp < 0) return Double.NaN;
		 */
		if (df <= 0.0) return Double.NaN;

		if(ncp == 0.0 && df >= 1.0) return T.quantile(p, df, lower_tail, log_p);

		//R_Q_P01_boundaries(p, ML_NEGINF, ML_POSINF);
		if (log_p) {
			if(p > 0)
				return Double.NaN;
			if(p == 0) /* upper bound*/
				return lower_tail ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
			if(p == Double.NEGATIVE_INFINITY)
				return lower_tail ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
		}
		else { /* !log_p */
			if(p < 0 || p > 1)
				return Double.NaN;
			if(p == 0)
				return lower_tail ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
			if(p == 1)
				return lower_tail ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
		}

		//p = R_DT_qIv(p);
		p = (log_p ? (lower_tail ? exp(p) : - expm1(p)) : (lower_tail ? (p) : (0.5 - (p) + 0.5)));

		/* Invert pnt(.) :
		 * 1. finding an upper and lower bound */
		if(p > 1 - DBL_EPSILON) return Double.POSITIVE_INFINITY;
		pp = min(1 - DBL_EPSILON, p * (1 + Eps));
		for(ux = max(1., ncp);
				ux < DBL_MAX && cumulative(ux, df, ncp, true, false) < pp;
				ux *= 2);
		pp = p * (1 - Eps);
		for(lx = min(-1., -ncp);
				lx > -DBL_MAX && cumulative(lx, df, ncp, true, false) > pp;
				lx *= 2);

		/* 2. interval (lx,ux)  halving : */
		do {
			nx = 0.5 * (lx + ux); // could be zero
			/* Near zero the relative-width test may never pass.  Stop once
			 * rounding leaves no representable double inside the interval. */
			if (nx == lx || nx == ux) break;
			if (cumulative(nx, df, ncp, true, false) > p) ux = nx; else lx = nx;
		}
		while ((ux - lx) > accu * max(abs(lx), abs(ux)));

		return 0.5 * (lx + ux);
	}

	public static final double random(double df, double ncp, RandomEngine random) {
		if (ncp == 0 || Double.isNaN(ncp))
			return T.random(df, random);
		return Normal.random(ncp,1,random) / sqrt(ChiSquare.random(df, random)/df);
	}

	public static final double[] random(int n, double df, double ncp, RandomEngine random) {
		double[] rand = new double[n];
		for (int i = 0; i < n; i++)
			rand[i] = random(df, ncp, random);
		return rand;
	}

	protected double df, ncp;

	public NonCentralT(double df, double ncp) {
		this.df = df; this.ncp = ncp;
	}

	@Override
	public double density(double x, boolean log) {
		return density(x, df, ncp, log);
	}

	@Override
	public double cumulative(double p, boolean lower_tail, boolean log_p) {
		return cumulative(p, df, ncp, lower_tail, log_p);
	}

	@Override
	public double quantile(double q, boolean lower_tail, boolean log_p) {
		return quantile(q, df, ncp, lower_tail, log_p);
	}

	@Override
	public double random() {
		return random(df, ncp, random);
	}
}
