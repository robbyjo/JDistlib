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

import jdistlib.exception.PrecisionException;
import jdistlib.generic.GenericDistribution;
import jdistlib.math.MathFunctions;
import jdistlib.rng.RandomEngine;
import jdistlib.util.Debug;

public class NonCentralChiSquare extends GenericDistribution {
	static final double _dbl_min_exp = M_LN2 * DBL_MIN_EXP;
	/*
	 * The density of the noncentral chi-squared distribution with "df"
	 * degrees of freedom and noncentrality parameter "ncp".
	 */
	public static final double density(double x, double df, double ncp, boolean give_log) {
		if (Double.isNaN(x) || Double.isNaN(df) || Double.isNaN(ncp)) return x + df + ncp;
		if (!Double.isFinite(df) || !Double.isFinite(ncp) || ncp < 0 || df < 0)
			return Double.NaN;
		if (x < 0 || x == Double.POSITIVE_INFINITY)
			return give_log ? Double.NEGATIVE_INFINITY : 0.;
		if (x == 0) {
			if (df < 2) return Double.POSITIVE_INFINITY;
			double value = df == 2 ? -0.5 * ncp - M_LN2 : Double.NEGATIVE_INFINITY;
			return give_log ? value : exp(value);
		}
		if (ncp == 0)
			return df > 0 ? ChiSquare.density(x, df, give_log)
				: (give_log ? Double.NEGATIVE_INFINITY : 0.);

		/* Locate the largest term of the Poisson/chi-square mixture without
		 * squaring df or forming ncp*x. Rationalize the positive root when
		 * subtracting it from df would lose its significant digits. */
		double ncp2 = 0.5 * ncp;
		boolean subnormalLambda = ncp2 < Double.MIN_NORMAL;
		double logLambda = subnormalLambda ? log(ncp) - M_LN2 : log(ncp2);
		if (ncp2 == 0) {
			double value = df == 0 ? log(ncp) - M_LN2 + ChiSquare.density(x, 2, true)
				: ChiSquare.density(x, df, true);
			return give_log ? value : exp(value);
		}
		double d = 0.25 * df - 0.5;
		double z = (0.5 * sqrt(ncp)) * sqrt(x);
		double root = hypot(d, z);
		double index = root == 0 ? 0 : d >= 0 ? (z / root) * (z / (1 + d / root)) : root - d;
		double mode = max(df == 0 ? 1 : 0, ceil(index - 1));
		if (!Double.isFinite(mode) || mode >= 0x1.0p52) {
			/* At these parameters individual mixture indices are no longer
			 * distinguishable in double precision. Retain the central moment
			 * approximation, including its density change of scale. */
			double total = df + ncp;
			double scale = 1 / (1 + ncp / total);
			double value = ChiSquare.density(x * scale, total * scale, true) + log(scale);
			return give_log ? value : exp(value);
		}
		double dfmid = df + 2 * mode;
		double logMid = (subnormalLambda ? -ncp2 + mode * logLambda - lgamma1p(mode)
			: Poisson.density_raw(mode, ncp2, true))
			+ ChiSquare.density(x, dfmid, true);
		/* Scaling the largest term to one preserves both log densities and
		 * relative accuracy when the unscaled terms would underflow. */
		double sum = 1;
		double term = 1;
		double i = mode;
		double degrees = dfmid;
		final double eps = 2 * DBL_EPSILON;
		for (;;) {
			i++;
			double ratio = (ncp2 / i) * (x / degrees);
			if (subnormalLambda || !Double.isFinite(ratio) || ratio == 0)
				ratio = exp(logLambda + log(x) - log(i) - log(degrees));
			degrees += 2;
			term *= ratio;
			sum += term;
			if (ratio < 1 && term * ratio <= (1 - ratio) * eps * sum) break;
		}
		term = 1;
		i = mode;
		degrees = dfmid;
		while (i > (df == 0 ? 1 : 0)) {
			degrees -= 2;
			double ratio = (i / ncp2) * (degrees / x);
			if (subnormalLambda || !Double.isFinite(ratio) || ratio == 0)
				ratio = exp(log(i) + log(degrees) - logLambda - log(x));
			i--;
			term *= ratio;
			sum += term;
			if (ratio < 1 && term * ratio <= (1 - ratio) * eps * sum) break;
		}
		double value = logMid + log(sum);
		return give_log ? value : exp(value);
	}
	private static boolean usesUpperLogMixture(double x, double df, double ncp) {
		return ncp > 0 && ncp < 80 && x < 1e8
				&& x > df + ncp + 8 * sqrt(2 * (df + 2 * ncp));
	}

	/* The upper-tail mixture can peak far above the Poisson mode. A bound
	 * on omitted Poisson mass alone does not control relative tail error. */
	private static double smallNoncentralityUpperLog(double x, double df, double ncp) {
		double lambda = ncp * 0.5;
		// Dividing an odd subnormal ncp by two rounds its Poisson mean.
		// Preserve the unrounded mean in logarithmic mixture weights.
		double logLambda = lambda < Double.MIN_NORMAL ? log(ncp) - M_LN2 : log(lambda);
		double d = df * 0.25 - 0.5;
		double z = (0.5 * sqrt(ncp)) * sqrt(x);
		double root = hypot(d, z);
		double index = d >= 0 ? (z / root) * (z / (1 + d / root)) : root - d;
		double mode = max(df == 0 ? 1 : 0, ceil(index - 1));
		double logWeight = lambda < Double.MIN_NORMAL
			? -lambda + mode * logLambda - lgamma1p(mode)
			: Poisson.density_raw(mode, lambda, true);
		double middle = logWeight + ChiSquare.cumulative(x, df + 2 * mode, false, true);
		double sum = middle;
		double weight = logWeight;
		double previous = middle;
		for (double k = mode + 1; ; k++) {
			weight += logLambda - log(k);
			double term = weight + ChiSquare.cumulative(x, df + 2 * k, false, true);
			sum = logspace_add(sum, term);
			double ratio = exp(term - previous);
			if (ratio < 1 && term - sum + log(ratio) - log1p(-ratio) < log(DBL_EPSILON))
				break;
			previous = term;
		}
		weight = logWeight;
		previous = middle;
		for (double k = mode - 1; k >= 0; k--) {
			weight += log(k + 1) - logLambda;
			double term = weight + ChiSquare.cumulative(x, df + 2 * k, false, true);
			sum = logspace_add(sum, term);
			double ratio = exp(term - previous);
			if (ratio < 1 && term - sum + log(ratio) - log1p(-ratio) < log(DBL_EPSILON))
				break;
			previous = term;
		}
		return min(0, sum);
	}

	@SuppressWarnings("unused")
	public static final double cumulative_raw(double x, double f, double theta, double errmax, double reltol, int itrmax, boolean lower_tail, boolean log_p) {
		double lam, x2, f2, term, bound, f_x_2n, f_2n;
		double l_lam = -1., l_x = -1.; /* initialized for -Wall */
		int n;
		boolean lamSml, tSml, is_r, is_b, is_it;
		/* long */ double ans, u, v, t, lt, lu =-1; // TODO long double

		final double _dbl_min_exp = M_LN2 * DBL_MIN_EXP;
		/*= -708.3964 for IEEE double precision */

		if (x <= 0.) {
			if(x == 0. && f == 0.) {
				if (!lower_tail && log_p && theta > 0 && theta * 0.5 < Double.MIN_NORMAL)
					return log(theta) - M_LN2;
				double _L = -0.5*theta;
				// return lower_tail ? R_D_exp(_L) : (log_p ? R_Log1_Exp(_L) : -expm1(_L));
				return lower_tail ? (log_p	?  (_L)	 : exp(_L)) : (log_p ? ((_L) > -M_LN2 ? log(-expm1(_L)) : log1p(-exp(_L))) : -expm1(_L));
			}
			/* x < 0  or {x==0, f > 0} */
			// return R_DT_0;
			return (lower_tail ? (log_p ? Double.NEGATIVE_INFINITY : 0.) : (log_p ? 0. : 1.));
		}
		// if(!R_FINITE(x))	return R_DT_1;
		if(MathFunctions.isInfinite(x)) return (lower_tail ? (log_p ? 0. : 1.) : (log_p ? Double.NEGATIVE_INFINITY : 0.));
		if (theta == 0) return ChiSquare.cumulative(x, f, lower_tail, log_p);
		if (usesUpperLogMixture(x, f, theta)) {
			double upper = smallNoncentralityUpperLog(x, f, theta);
			return lower_tail ? (log_p ? log1p(-exp(upper)) : -expm1(upper))
				: (log_p ? upper : exp(upper));
		}

		if(theta < 80) { /* use 110 for Inf, as ppois(110, 80/2, lower.tail=false) is 2e-20 */
			//double ans;
			int i;
			// Have  pgamma(x,s) < x^s / Gamma(s+1) (< and ~= for small x)
			// ==> pchisq(x, f) = pgamma(x, f/2, 2) = pgamma(x/2, f/2)
			//          <  (x/2)^(f/2) / Gamma(f/2+1) < eps
			// <==>  f/2 * log(x/2) - log(Gamma(f/2+1)) < log(eps) ( ~= -708.3964 )
			// <==>        log(x/2) < 2/f*(log(Gamma(f/2+1)) + log(eps))
			// <==> log(x) < log(2) + 2/f*(log(Gamma(f/2+1)) + log(eps))
			if(lower_tail && f > 0. &&
				log(x) < M_LN2 + 2/f*(lgammafn(f/2. + 1) + _dbl_min_exp)) {
				// all  pchisq(x, f+2*i, lower_tail, false), i=0,...,110 would underflow to 0.
				// ==> work in log scale
				double sum, sum2, lambda = 0.5*theta, pr = -lambda; 
				sum = sum2 = Double.NEGATIVE_INFINITY;
				/* we need to renormalize here: the result could be very close to 1 */
				for(i = 0; i < 110;  pr += log(lambda) - log(++i)) {
					sum2 = logspace_add(sum2, pr);
					sum = logspace_add(sum, pr + ChiSquare.cumulative(x, f+2*i, lower_tail, true));
					if (sum2 >= -1e-15) /*<=> EXP(sum2) >= 1-1e-15 */ break;
				}
				ans = sum - sum2;
				//#ifdef DEBUG_pnch
				//	    REprintf("pnchisq(x=%g, f=%g, th.=%g); th. < 80, logspace: i=%d, ans=(sum=%g)-(sum2=%g)\n",
				//		     x,f,theta, i, (double)sum, (double)sum2);
				//#endif
				return (double) (log_p ? ans : exp(ans));
			}
			else {
				double lambda = 0.5*theta, sum, sum2, pr; // TODO long double
			    sum = sum2 = 0;
			    pr = exp(-lambda); // does this need a feature test? // TODO long double exp
			    /* we need to renormalize here: the result could be very close to 1 */
			    for(i = 0; i < 110;  pr *= lambda/++i) {
			    	// pr == exp(-lambda) lambda^i / i!  ==  dpois(i, lambda)
			    	sum2 += pr;
			    	// pchisq(*, i, *) is  strictly decreasing to 0 for lower_tail=true
			    	//                 and strictly increasing to 1 for lower_tail=false
			    	sum += pr * ChiSquare.cumulative(x, f+2*i, lower_tail, false);
			    	if (sum2 >= 1-1e-15) break;
				}
				ans = sum/sum2;
				//#ifdef DEBUG_pnch
				//	    REprintf("pnchisq(x=%g, f=%g, theta=%g); theta < 80: i=%d, sum=%g, sum2=%g\n",
				//		     x,f,theta, i, (double)sum, (double)sum2);
				//#endif
				return (double) (log_p ? log(ans) : ans); // TODO long double log
			}
		} // if(theta < 80)

		lam = .5 * theta;
		lamSml = (-lam < _dbl_min_exp);
		if(lamSml) {
			/* MATHLIB_ERROR(
		   "non centrality parameter (= %g) too large for current algorithm",
		   theta) */
			u = 0;
			lu = -lam;/* == ln(u) */
			l_lam = log(lam);
		} else {
			u = exp(-lam);
		}

		/* evaluate the first term */
		v = u;
		x2 = .5 * x;
		f2 = .5 * f;
		f_x_2n = f - x;

		if(f2 * DBL_EPSILON > 0.125 && /* very large f and x ~= f: probably needs */
				abs(t = x2 - f2) <         /* another algorithm anyway */ // TODO long abs
				sqrt(DBL_EPSILON) * f2) {
			/* evade cancellation error */
			/* t = exp((1 - t)*(2 - t/(f2 + 1))) / sqrt(2*M_PI*(f2 + 1));*/
			lt = (1 - t)*(2 - t/(f2 + 1)) - M_LN_SQRT_2PI - 0.5 * log(f2 + 1);
		}
		else {
			/* Usual case 2: careful not to overflow .. : */
			lt = f2*log(x2) -x2 - lgammafn(f2 + 1);
		}

		tSml = (lt < _dbl_min_exp);
		if(tSml) {
			if (x > f + theta +  5* sqrt( 2*(f + 2*theta))) {
				/* x > E[X] + 5* sigma(X) */
				return lower_tail ? (log_p ? 0. : 1.) : (log_p ? Double.NEGATIVE_INFINITY : 0.); /* FIXME: could be more accurate than 0. */
			} /* else */
			l_x = log(x);
			ans = term = t = 0.;
		}
		else {
			t = exp(lt); // TODO long double exp
			ans = term = v * t;
		}

		for (n = 1, f_2n = f + 2., f_x_2n += 2.; n <= itrmax; n++, f_2n += 2, f_x_2n += 2) {
			/* f_2n    === f + 2*n
			 * f_x_2n  === f - x + 2*n   > 0  <==> (f+2n)  >   x */
			if (f_x_2n > 0) {
				/* find the error bound and check for convergence */

				bound = t * x / f_x_2n;
				is_r = is_it = false;
				/* convergence only if BOTH absolute and relative error < 'bnd' */
				if (((is_b = (bound <= errmax)) &&
						(is_r = (term <= reltol * ans))))
				{
					break; /* out completely */
				}

			}

			/* evaluate the next term of the */
			/* expansion and then the partial sum */

			if(lamSml) {
				lu += l_lam - log(n); /* u = u* lam / n */
				if(lu >= _dbl_min_exp) {
					/* no underflow anymore ==> change regime */
					v = u = exp(lu); /* the first non-0 'u' */
					lamSml = false;
				}
			} else {
				u *= lam / n;
				v += u;
			}
			if(tSml) {
				lt += l_x - log(f_2n);/* t <- t * (x / f2n) */
				if(lt >= _dbl_min_exp) {
					/* no underflow anymore ==> change regime */
					t = exp(lt); /* the first non-0 't' */ // TODO long double exp
					tSml = false;
				}
			} else {
				t *= x / f_2n;
			}
			if(!lamSml && !tSml) {
				term = v * t;
				ans += term;
			}

		} /* for(n ...) */
		is_it = n > itrmax;

		if (is_it) {
			// MATHLIB_WARNING2(_("pnchisq(x=%g, ..): not converged in %d iter."), x, itrmax);
			System.err.println("NonCentralChiSquare.cumulative_raw non-convergence error");
			if (Debug.warningAsError) throw new PrecisionException("NonCentralChiSquare.cumulative_raw non-convergence error", (lower_tail ? (log_p	? log(ans) : (ans))  : (log_p ? log1p(-(ans)) : (0.5 - (ans) + 0.5))));
		}
		//return R_DT_val(ans);
		return (lower_tail ? (log_p	? log(ans) : (ans))  : (log_p ? log1p(-(ans)) : (0.5 - (ans) + 0.5)));
	}

	/*
	 *  Algorithm AS 275 Appl.Statist. (1992), vol.41, no.2
	 *  original  (C) 1992	     Royal Statistical Society
	 *
	 *  Computes the noncentral chi-squared distribution function with
	 *  positive real degrees of freedom df and nonnegative noncentrality
	 *  parameter ncp.
	 *
	 *    Ding, C. G. (1992)
	 *    Algorithm AS275: Computing the non-central chi-squared
	 *    distribution function. Appl.Statist., 41, 478-482.
	 */
	@SuppressWarnings("unused")
	public static final double cumulative(double x, double df, double ncp, boolean lower_tail, boolean log_p) {
		double ans;
		boolean exception = false;
		PrecisionException ee = null;
		if (Double.isNaN(x) || Double.isNaN(df) || Double.isNaN(ncp)) return x + df + ncp;
		if (MathFunctions.isInfinite(df) || MathFunctions.isInfinite(ncp)) return Double.NaN;

		if (df < 0. || ncp < 0.) return Double.NaN;

		if (Debug.warningAsError) {
			try {
				ans = cumulative_raw(x, df, ncp, 1e-12, 8*DBL_EPSILON, 1000000, lower_tail, log_p);				
			} catch (PrecisionException e) {
				ee = e;
				exception = true;
			}
		} else {
			ans = cumulative_raw(x, df, ncp, 1e-12, 8*DBL_EPSILON, 1000000, lower_tail, log_p);
		}
		if(ncp >= 80) {
			if(lower_tail) {
				ans = min(ans, log_p ? 0. : 1.);  /* e.g., pchisq(555, 1.01, ncp = 80) */
			} else { /* !lower_tail */
				/* since we computed the other tail cancellation is likely */
				if(ans < (log_p ? (-10. * M_LN10) : 1e-10)) {
					//ML_ERROR(ME_PRECISION, "pnchisq");
					System.err.println("Precision error NonCentralChiSquare.cumulative");
					if (Debug.warningAsError) exception = true;
				}
				if (!log_p) ans = max(ans, 0.0);  /* Precaution PR#7099 */
			}
		}
		if (!log_p || ans <= -M_LN2)
			return ans;
		// The upper-log mixture already produced this log CDF with log1p(-upper).
		if (!exception && lower_tail && usesUpperLogMixture(x, df, ncp))
			return ans;
		// The requested log probability is in the larger tail: compute its
		// complement directly instead of taking log of a value near one.
		// FIXME: (sum,sum2) will be the same (=> return them as well and reuse here ?)
		if (Debug.warningAsError) {
			try {
				ans = cumulative_raw(x, df, ncp, 1e-12, 8*DBL_EPSILON, 1000000, !lower_tail, false);
			} catch (PrecisionException e) {
				ee = new PrecisionException(e.getMessage(), ee, e.getValue());
				exception = true;
			}
		} else {
			ans = cumulative_raw(x, df, ncp, 1e-12, 8*DBL_EPSILON, 1000000, !lower_tail, false);
		}
		ans = log1p(-ans);
		if (exception) {
			if (ee == null)
				throw new PrecisionException("Precision error NonCentralChiSquare.cumulative", ans);
			throw new PrecisionException("Precision error NonCentralChiSquare.cumulative", ee, ans);
		}
		return ans;
	}

	public static final double quantile(double p, double df, double ncp, boolean lower_tail, boolean log_p) {
	    final double accu = 1e-13;
	    final double racc = 4*DBL_EPSILON;
	    /* these two are for the "search" loops, can have less accuracy: */
	    final double Eps = 1e-11; /* must be > accu */
	    final double rEps= 1e-10; /* relative tolerance ... */
		double ux, lx, ux0, nx, pp;

		if (Double.isNaN(p) || Double.isNaN(df) || Double.isNaN(ncp)) return p + df + ncp;
		if (MathFunctions.isInfinite(df)) return Double.NaN;

		/* Was
		 * df = floor(df + 0.5);
		 * if (df < 1 || ncp < 0) return Double.NaN;
		 */
		if (df < 0 || ncp < 0) return Double.NaN;

		// R_Q_P01_boundaries(p, 0, ML_POSINF);
		if (log_p) {
			if(p > 0)
				return Double.NaN;
			if(p == 0) /* upper bound*/
				return lower_tail ? Double.POSITIVE_INFINITY : 0;
			if(p == Double.NEGATIVE_INFINITY)
				return lower_tail ? 0 : Double.POSITIVE_INFINITY;
		}
		else { /* !log_p */
			if(p < 0 || p > 1)
				return Double.NaN;
			if(p == 0)
				return lower_tail ? 0 : Double.POSITIVE_INFINITY;
			if(p == 1)
				return lower_tail ? Double.POSITIVE_INFINITY : 0;
		}
		/* Always invert the smaller tail.  This avoids searching with a CDF
		 * rounded close to one and preserves log probabilities near zero. */
		if (log_p) {
			if (p > -M_LN2) {
				p = -expm1(p);
				lower_tail = !lower_tail;
			} else {
				p = exp(p);
			}
		} else if (p > 0.5) {
			p = 0.5 - p + 0.5;
			lower_tail = !lower_tail;
		}
		pp = p;

		/* Invert pnchisq(.) :
		 * 1. finding an upper and lower bound */
		{
			/* This is Pearson's (1959) approximation,
	          which is usually good to 4 figs or so.  */
			double b, c, ff;
			b = (ncp*ncp)/(df + 3*ncp);
			c = (df + 3*ncp)/(df + 2*ncp);
			ff = (df + 2 * ncp)/(c*c);
			ux = b + c * ChiSquare.quantile(p, ff, lower_tail, false);
			if(ux <= 0) ux = 1;
			ux0 = ux;
		}

		if(!lower_tail && ncp >= 80) {
			/* in this case, pnchisq() works via lower_tail = TRUE */
			if(pp < 1e-10) {
				System.err.println("Precision loss detected in NonCentralChiSquare.quantile");
				if (Debug.warningAsError) throw new RuntimeException("Precision loss detected in NonCentralChiSquare.quantile");
			}
			p = 0.5 - p + 0.5;
			lower_tail = true;
		} else {
			p = pp;
		}

	    pp = min(1 - DBL_EPSILON, p * (1 + Eps));
	    if(lower_tail) {
	        for(; ux < DBL_MAX &&
			cumulative_raw(ux, df, ncp, Eps, rEps, 10000, true, false) < pp;
		    ux *= 2);
		pp = p * (1 - Eps);
	        for(lx = min(ux0, DBL_MAX);
		    lx > DBL_MIN &&
		    cumulative_raw(lx, df, ncp, Eps, rEps, 10000, true, false) > pp;
		    lx *= 0.5);
	    }
	    else {
	        for(; ux < DBL_MAX &&
	        		cumulative_raw(ux, df, ncp, Eps, rEps, 10000, false, false) > pp;
		    ux *= 2);
		pp = p * (1 - Eps);
	        for(lx = min(ux0, DBL_MAX);
		    lx > DBL_MIN &&
		    cumulative_raw(lx, df, ncp, Eps, rEps, 10000, false, false) < pp;
		    lx *= 0.5);
	    }

	    /* 2. interval (lx,ux)  halving.  Among subnormals the relative-width
	     * test may never pass, so also stop when no double remains between the
	     * endpoints. */
	    if(lower_tail) {
		do {
		    nx = 0.5 * (lx + ux);
		    if (nx == lx || nx == ux) break;
		    if (cumulative_raw(nx, df, ncp, accu, racc, 100000, true, false) > p)
			ux = nx;
		    else
			lx = nx;
		}
		while ((ux - lx) / nx > accu);
	    } else {
		do {
		    nx = 0.5 * (lx + ux);
		    if (nx == lx || nx == ux) break;
		    if (cumulative_raw(nx, df, ncp, accu, racc, 100000, false, false) < p)
			ux = nx;
		    else
			lx = nx;
		}
		while ((ux - lx) / nx > accu);
	    }
	    return 0.5 * (ux + lx);
	}

	/**<pre>
	 According to Hans R. Kuensch's suggestion (30 sep 2002):

	  It should be easy to do the general case (ncp > 0) by decomposing it
	  as the sum of a central chisquare with df degrees of freedom plus a
	  noncentral chisquare with zero degrees of freedom (which is a Poisson
	  mixture of central chisquares with integer degrees of freedom),
	  see Formula (29.5b-c) in Johnson, Kotz, Balakrishnan (1995).

	  The noncentral chisquare with arbitary degrees of freedom is of interest
	  for simulating the Cox-Ingersoll-Ross model for interest rates in
	  finance.

	  R code that works is

	    rchisq0 &lt;- function(n, ncp) {
		p &lt;- 0 &lt; (K &lt;- rpois(n, lambda = ncp / 2))
		r &lt;- numeric(n)
		r[p] &lt;- rchisq(sum(p), df = 2*K[p])
		r
	    }

	    rchisq &lt;- function(n, df, ncp=0) {
		if(missing(ncp)) .Internal(rchisq(n, df))
		else rchisq0(n, ncp) + .Internal(rchisq(n, df))
	    }</pre>
	 */
	public static final double random(double df, double lambda, RandomEngine random) {
		if (Double.isNaN(df) || !Double.isFinite(lambda) || df < 0. || lambda < 0.)
			return Double.NaN;

		if(lambda == 0.)
			return (df == 0.) ? 0 : Gamma.random(df / 2., 2., random);
		double r = Poisson.random( lambda / 2., random);
		if (r > 0.)  r = ChiSquare.random(2. * r, random);
		if (df > 0.) r += Gamma.random(df / 2., 2., random);
		return r;
	}

	public static final double[] random(int n, double df, double lambda, RandomEngine random) {
		double[] rand = new double[n];
		for (int i = 0; i < n; i++)
			rand[i] = random(df, lambda, random);
		return rand;
	}

	protected double df, ncp;
	public NonCentralChiSquare(double df, double ncp) {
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
