/*
 * Roby Joehanes
 * 
 * Copyright 2007 Roby Joehanes
 * This file is distributed under the GNU General Public License version 3.0.
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3 of the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package jdistlib.util;

import java.util.Arrays;
import java.util.Collection;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Set;

import jdistlib.rng.MersenneTwister;
import jdistlib.rng.RandomEngine;

/**
 * Utility functions to mimic R
 * @author Roby Joehanes
 *
 */
public class Utilities {
	public enum RankTies { AVERAGE, MAX, MIN }

	public static final int[] colon(int from, int to) {
		return seq(from, to, to >= from ? 1 : -1);
	}

	public static final double[] colon(double from, double to) {
		return seq(from, to, to >= from ? 1.0 : -1.0);
	}

	public static final int[] seq(int from, int to, int by) {
		long span = (long) to - from;
		if (by == 0 || (span != 0 && ((span > 0) != (by > 0))))
			throw new IllegalArgumentException("step must point towards the endpoint");
		int n = Math.toIntExact(span / by + 1);
		int[] d = new int[n];
		for (int i = 0 ; i < n; i++)
			d[i] = from + i * by;
		return d;
	}

	public static final double[] seq_int(double from, double to, int length_out) {
		double[] d = new double[length_out];
		if (length_out == 0) return d;
		d[0] = from;
		if (length_out == 1) return d;
		double span = to - from;
		for (int i = 1 ; i < length_out - 1; i++) {
			double t = i / (length_out - 1.0);
			d[i] = Double.isFinite(span) ? from + t * span : (1 - t) * from + t * to;
		}
		d[length_out - 1] = to;
		return d;
	}

	public static final double[] seq(double from, double to, double by) {
		if (!Double.isFinite(from) || !Double.isFinite(to) || !Double.isFinite(by) || by == 0
				|| (from < to && by < 0) || (from > to && by > 0))
			throw new IllegalArgumentException("finite endpoints and a directed nonzero step required");
		double span = to - from;
		double steps = Double.isFinite(span) ? span / by : to / by - from / by;
		if (steps >= Integer.MAX_VALUE) throw new IllegalArgumentException("sequence too long");
		int n = (int) Math.floor(steps + Math.ulp(steps)) + 1;
		double[] d = new double[n];
		for (int i = 0 ; i < n; i++) {
			double offset = i * by;
			double value = Double.isFinite(offset) ? from + offset : (from * 0.5 + i * (by * 0.5)) * 2;
			d[i] = by > 0 ? Math.min(to, value) : Math.max(to, value);
		}
		return d;
	}

	public static final int[] c(int[]... x) {
		int n = 0;
		for (int i = 0; i < x.length; i++)
			n += x[i].length;
		int[] v = new int[n];
		int w = 0;
		for (int i = 0; i < x.length; i++) {
			System.arraycopy(x[i], 0, v, w, x[i].length);
			w += x[i].length;
		}
		return v;
	}

	public static final int[] c(int... x) {
		return x;
	}

	public static final double[] c(double[]... x) {
		int n = 0;
		for (int i = 0; i < x.length; i++)
			n += x[i].length;
		double[] v = new double[n];
		int w = 0;
		for (int i = 0; i < x.length; i++) {
			System.arraycopy(x[i], 0, v, w, x[i].length);
			w += x[i].length;
		}
		return v;
	}

	public static final double[] c(double... x) {
		return x;
	}

	public static final double[] rep(double v, int n) {
		double[] r = new double[n];
		Arrays.fill(r, v);
		return r;
	}

	public static final double[] rep(double[] v, int n) {
		double[] r = new double[Math.multiplyExact(n, v.length)];
		for (int i = 0; i < n; i++)
			System.arraycopy(v, 0, r, i * v.length, v.length);
		return r;
	}

	public static final double[] rep_each(double[] v, int n) {
		int vn = v.length;
		double[] r = new double[Math.multiplyExact(vn, n)];
		for (int i = 0; i < vn; i++) {
			double vi = v[i];
			for (int j = 0; j < n; j++)
				r[i*n + j] = vi;
		}
		return r;
	}

	public static final int[] rep_each(int[] v, int n) {
		int vn = v.length;
		int[] r = new int[Math.multiplyExact(vn, n)];
		for (int i = 0; i < vn; i++) {
			int vi = v[i];
			for (int j = 0; j < n; j++)
				r[i*n + j] = vi;
		}
		return r;
	}

	public static final double[] rec(double[] e) {
		double[] v = new double[e.length];
		for (int i = 0; i < e.length; i++)
			v[i] = 1.0/e[i];
		return v;
	}

	public static final double[] rev(double[] e) {
		double[] v = new double[e.length];
		for (int i = 0; i < e.length; i++)
			v[e.length - i - 1] = e[i];
		return v;
	}

	public static final void print(double... val) {
		print(" %g", val);
	}

	public static final void print(String format, double... val) {
		int n = val.length;
		for (int i = 0; i < n; i++) {
			System.out.print(String.format(format, val[i]));
			if ((i + 1) % 6 == 0) System.out.println();
		}
		System.out.println();
	}

	/**
	 * Stable byte-wise radix sort on unsigned 64-bit keys. Eight passes leave
	 * the final result in the original arrays.
	 */
	private static void radixSort(long[] keys, int[] index) {
		int n = keys.length;
		if (n < 2) return;
		long[] nextKeys = new long[n];
		int[] nextIndex = index == null ? null : new int[n];
		int[] counts = new int[256];
		for (int shift = 0; shift < 64; shift += 8) {
			Arrays.fill(counts, 0);
			for (long key : keys) counts[(int) (key >>> shift) & 255]++;
			for (int i = 1; i < counts.length; i++) counts[i] += counts[i - 1];
			for (int i = n - 1; i >= 0; i--) {
				int position = --counts[(int) (keys[i] >>> shift) & 255];
				nextKeys[position] = keys[i];
				if (index != null) nextIndex[position] = index[i];
			}
			long[] swap = keys;
			keys = nextKeys;
			nextKeys = swap;
			int[] swapIndex = index;
			index = nextIndex;
			nextIndex = swapIndex;
		}
	}

	private static void checkLength(int size, int[] index) {
		if (index != null && index.length < size)
			throw new IllegalArgumentException("index must have at least as many elements as data");
	}

	public static final void sort(double[] data) {
		if (data.length < 256) Arrays.sort(data);
		else sort(data, (int[]) null);
	}

	public static final void sort(double[] data, int[] index) {
		checkLength(data.length, index);
		int first = 1;
		while (first < data.length && Double.compare(data[first - 1], data[first]) <= 0) first++;
		if (first >= data.length) return;
		if (data.length <= 32) {
			for (int i = first; i < data.length; i++) {
				double value = data[i];
				int tag = index == null ? 0 : index[i];
				int j = i;
				while (j > 0 && Double.compare(data[j - 1], value) > 0) {
					data[j] = data[j - 1];
					if (index != null) index[j] = index[j - 1];
					j--;
				}
				data[j] = value;
				if (index != null) index[j] = tag;
			}
			return;
		}
		long[] keys = new long[data.length];
		for (int i = 0; i < data.length; i++) {
			long bits = Double.doubleToLongBits(data[i]);
			keys[i] = bits ^ (bits < 0 ? -1L : Long.MIN_VALUE);
		}
		radixSort(keys, index);
		for (int i = 0; i < data.length; i++) {
			long bits = keys[i] ^ (keys[i] < 0 ? Long.MIN_VALUE : -1L);
			data[i] = Double.longBitsToDouble(bits);
		}
	}

	public static final void sort(int[] data) {
		if (data.length < 256) Arrays.sort(data);
		else sort(data, (int[]) null);
	}

	public static final void sort(int[] data, int[] index) {
		checkLength(data.length, index);
		int[] source = data, next = new int[data.length];
		if (index == data) index = null;
		int[] nextIndex = index == null ? null : new int[data.length];
		int[] counts = new int[256];
		for (int shift = 0; shift < 32; shift += 8) {
			Arrays.fill(counts, 0);
			for (int key : source) counts[((key ^ Integer.MIN_VALUE) >>> shift) & 255]++;
			for (int i = 1; i < counts.length; i++) counts[i] += counts[i - 1];
			for (int i = data.length - 1; i >= 0; i--) {
				int position = --counts[((source[i] ^ Integer.MIN_VALUE) >>> shift) & 255];
				next[position] = source[i];
				if (index != null) nextIndex[position] = index[i];
			}
			int[] swap = source;
			source = next;
			next = swap;
			swap = index;
			index = nextIndex;
			nextIndex = swap;
		}
	}

	public static final void sort(long[] data) {
		if (data.length < 256) Arrays.sort(data);
		else sort(data, (int[]) null);
	}

	public static final void sort(long[] data, int[] index) {
		checkLength(data.length, index);
		for (int i = 0; i < data.length; i++) data[i] ^= Long.MIN_VALUE;
		radixSort(data, index);
		for (int i = 0; i < data.length; i++) data[i] ^= Long.MIN_VALUE;
	}

	private static int[] indices(int length) {
		int[] result = new int[length];
		for (int i = 0; i < length; i++) result[i] = i;
		return result;
	}

	private static <T> void reorder(T[] objects, int[] order) {
		T[] original = Arrays.copyOf(objects, order.length);
		for (int i = 0; i < order.length; i++) objects[i] = original[order[i]];
	}

	public static final <T> void sort(double[] data, T[] objects) {
		if (objects.length < data.length) throw new IllegalArgumentException("object array too short");
		int[] order = indices(data.length);
		sort(data, order);
		reorder(objects, order);
	}

	public static final <T> void sort(int[] data, T[] objects) {
		if (objects.length < data.length) throw new IllegalArgumentException("object array too short");
		int[] order = indices(data.length);
		sort(data, order);
		reorder(objects, order);
	}

	public static final <T> void sort(long[] data, T[] objects) {
		if (objects.length < data.length) throw new IllegalArgumentException("object array too short");
		int[] order = indices(data.length);
		sort(data, order);
		reorder(objects, order);
	}

	/**
	 * Converts the integer array e into a double array
	 * @param e
	 * @return a double array
	 */
	public static final double[] to_double(int[] e) {
		int n = e.length;
		double[] r = new double[n];
		for (int i = 0; i < n; i++)
			r[i] = e[i];
		return r;
	}

	/**
	 * Returns the order of the elements of array e
	 * @param e
	 */
	public static final int[] order(double[] e) {
		int n = e.length;
		int[] order = new int[n];
		double[] v = new double[n];
		System.arraycopy(e, 0, v, 0, n);
		for (int i = 0; i < n; i++)
			order[i] = i;
		sort(v, order);
		return order;
	}

	/**
	 * Returns the ranks of the elements of array e, resolve ties by averaging
	 * @param e
	 */
	public static final double[] rank(double[] e) {
		return rank(e, RankTies.AVERAGE);
	}

	/**
	 * Returns the ranks of the elements of array e.
	 * @param e
	 * @param ties Ties resolution: Average, Min, or Max
	 * @return NOTE: Rank is index 1-based!
	 */
	public static final double[] rank(double[] e, RankTies ties) {
		int n = e.length;
		int[] order = new int[n];
		double[] rank = new double[n];
		double[] v = new double[n];
		System.arraycopy(e, 0, v, 0, n);
		for (int i = 0; i < n; i++)
			order[i] = i;
		sort(v, order);
		int j;
		for (int i = 0; i < n; i = j+1) {
			j = i;
			while ((j < n - 1) && (v[j] == v[j+1])) j++;
			switch (ties) {
				case AVERAGE:
					double avg = i + (j - i) / 2.;
					for (int k = i; k <= j; k++)
						rank[order[k]] = avg + 1;
					break;
				case MAX:
					for (int k = i; k <= j; k++)
						rank[order[k]] = j + 1;
					break;
				case MIN:
					for (int k = i; k <= j; k++)
						rank[order[k]] = i + 1;
					break;
			}
		}
		return rank;
	}

	/**
	 * Permute the array e
	 * @param e
	 */
	public static final void permute(double[] e) {
		permute(e, new MersenneTwister());
	}

	/**
	 * Permute the array e
	 * @param e
	 * @param random
	 */
	public static final void permute(double[] e, RandomEngine random) {
		for (int i = e.length - 1; i > 0; i--) {
			int other = random.nextInt(i + 1);
			double t = e[i]; e[i] = e[other]; e[other] = t;
		}
	}

	/**
	 * Sample from 1 to n, with size s, without replacement---with default random engine
	 * @param n
	 * @param s
	 * @return a sampled array of size s
	 */
	public static final double[] sample_int(int n, int s) {
		return sample_int(n, s, new MersenneTwister());
	}

	/**
	 * Sample from 1 to n, with size s, without replacement
	 * @param n
	 * @param s
	 * @param random random engine
	 * @return a sampled array of size s
	 */
	public static final double[] sample_int(int n, int s, RandomEngine random) {
		if (n < 0 || s < 0 || s > n) throw new IllegalArgumentException("invalid sample or population size");
		double[] rand = new double[s];
		Set<Integer> set = new HashSet<Integer>();
		for (int i = 0; i < s; i++) {
			int draw;
			do {
				draw = (int) (random.random() * n) + 1;
			} while (!set.add(draw));
			rand[i] = draw;
		}
		return rand;
	}

	public static final double[] unique(double[] e) {
		LinkedHashSet<Double> set = new LinkedHashSet<Double>(e.length);
		for (double _e : e)
			set.add(_e);
		int n = set.size(), i = 0;
		double[] r = new double[n];
		for (double _e: set)
			r[i++] = _e;
		return r;
	}

	public static final <S> S[] unique(S[] e) {
		LinkedHashSet<S> set = new LinkedHashSet<S>(e.length);
		for (S _e : e)
			set.add(_e);
		return set.toArray(Arrays.copyOf(e, set.size()));
	}

	public static final boolean[] is_duplicated(double[] e) {
		LinkedHashSet<Double> set = new LinkedHashSet<Double>(e.length);
		int n = e.length, i = 0;
		boolean[] r = new boolean[n];
		for (double _e : e) {
			r[i++] = set.contains(_e);
			set.add(_e);
		}
		return r;
	}

	public static final <S> boolean[] is_duplicated(S[] e) {
		LinkedHashSet<S> set = new LinkedHashSet<S>(e.length);
		int n = e.length, i = 0;
		boolean[] r = new boolean[n];
		for (S _e : e) {
			r[i++] = set.contains(_e);
			set.add(_e);
		}
		return r;
	}

	public static final int[] which(boolean[] e) {
		int n = e.length, n_true = 0, j = 0;
		for (boolean _e : e)
			if (_e) n_true++;
		int[] idx = new int[n_true];
		for (int i = 0; i < n; i++)
			if (e[i])
				idx[j++] = i;
		return idx;
	}

	/**
	 * Compute RLE
	 * @param e
	 * @return Double dimension array of 2 x e.length. The first contains the values. The second contains the lengths.
	 */
	public static final double[][] rle(double[] e) {
		int runs = e.length > 0 ? 1 : 0;
		for (int i = 1; i < e.length; i++) if (e[i] != e[i - 1]) runs++;
		double[][] result = new double[2][runs];
		int run = -1;
		for (int i = 0; i < e.length; i++) {
			if (i == 0 || e[i] != e[i - 1]) result[0][++run] = e[i];
			result[1][run]++;
		}
		return result;
	}

	/**
	 * Mimic the behavior of match function in R.
	 * @param x
	 * @param y
	 * @return match index
	 */
	public static final int[] match(double[] x, double[] y) {
		int nx = x.length, ny = y.length;
		int[] r = new int[nx];
		for (int i = 0; i < nx; i++) {
			r[i] = -1;
			for (int j = 0; j < ny; j++)
				if (x[i] == y[j]) {
					r[i] = j;
					break;
				}
		}
		return r;
	}

	public static final int[] match(int[] x, int[] y) {
		int nx = x.length, ny = y.length;
		int[] r = new int[nx];
		for (int i = 0; i < nx; i++) {
			r[i] = -1;
			for (int j = 0; j < ny; j++)
				if (x[i] == y[j]) {
					r[i] = j;
					break;
				}
		}
		return r;
	}

	public static final <S> int[] match(S[] x, S[] y) {
		int nx = x.length, ny = y.length;
		int[] r = new int[nx];
		for (int i = 0; i < nx; i++) {
			r[i] = -1;
			for (int j = 0; j < ny; j++)
				if (java.util.Objects.equals(x[i], y[j])) {
					r[i] = j;
					break;
				}
		}
		return r;
	}

	/**
	 * Mimic the tabulate function in R
	 * @param x
	 * @param n
	 * @return tabulate
	 */
	public static final int[] tabulate(int[] x, int n) {
		int nx = x.length;
		int[] r = new int[n];
		for (int i = 0; i < nx; i++) r[x[i]]++;
		return r;
	}

	public static final int[] seq_along(double[] z) {
		return z.length == 0 ? new int[0] : colon(1, z.length);
	}

	/**
	 * Mimic x[idx] behavior of R
	 * @param x
	 * @param idx
	 * @return array
	 */
	public static final double[] index(double[] x, int[] idx) {
		int n = idx.length;
		double[] r = new double[n];
		for (int i = 0; i < n; i++)
			r[i] = x[idx[i]];
		return r;
	}

	/**
	 * Mimic x[idx] behavior of R
	 * @param x
	 * @param idx
	 * @return array
	 */
	public static final double[] index_min1(double[] x, int[] idx) {
		int n = idx.length;
		double[] r = new double[n];
		for (int i = 0; i < n; i++)
			r[i] = x[idx[i] - 1];
		return r;
	}

	public static final int[] to_int_array(Collection<Integer> s) {
		int n = s.size();
		int[] r = new int[n];
		int i = 0;
		for (int _s : s)
			r[i++] = _s;
		return r;
	}

	public static final double[] to_double_array(Collection<Double> s) {
		int n = s.size();
		double[] r = new double[n];
		int i = 0;
		for (double _s : s)
			r[i++] = _s;
		return r;
	}

	public static final boolean any(boolean... x) {
		for (boolean _x: x)
			if (_x)
				return true;
		return false;
	}

	public static final boolean anyNA(double... x) {
		for (double _x: x)
			if (Double.isNaN(_x))
				return true;
		return false;
	}

	/*
	public static final void main (String[] args) {
		int n = 100;
		double[] x = new double[n];
		for (int i = 0; i < n; i++)
			x[i] = Math.random() * 100 - 50;
		sort(x);
		boolean sorted = true;
		for (int i = 1; i < n; i++)
			if (x[i-1] > x[i]) {
				sorted = false;
				break;
			}
		System.out.println(sorted);
	}
	//*/
}
