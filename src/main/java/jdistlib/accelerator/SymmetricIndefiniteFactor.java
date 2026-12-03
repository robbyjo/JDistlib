/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib.accelerator;

import java.math.BigDecimal;
import java.math.MathContext;

/** Immutable pivoted {@code P*A*P' = L*D*L'} factorization with 1x1/2x2 D blocks. */
public final class SymmetricIndefiniteFactor {
	private final int dimension;
	private final double[] lower, diagonal;
	private final int[] permutation, blockSizes;
	public SymmetricIndefiniteFactor(int dimension, double[] lower, double[] diagonal,
			int[] permutation, int[] blockSizes) {
		if (dimension < 1 || lower == null || lower.length != (long) dimension * dimension
				|| diagonal == null || diagonal.length != (long) dimension * dimension
				|| permutation == null || permutation.length != dimension
				|| blockSizes == null || blockSizes.length != dimension)
			throw new IllegalArgumentException("invalid symmetric-indefinite factorization");
		boolean[] seen = new boolean[dimension];
		for (int value : permutation) {
			if (value < 0 || value >= dimension || seen[value])
				throw new IllegalArgumentException("LDL permutation must contain each row once");
			seen[value] = true;
		}
		for (int i = 0; i < dimension;) {
			if (blockSizes[i] != 1 && blockSizes[i] != 2)
				throw new IllegalArgumentException("LDL block starts must have size one or two");
			if (blockSizes[i] == 2 && (i + 1 >= dimension || blockSizes[i + 1] != 0))
				throw new IllegalArgumentException("invalid LDL 2x2 block marker");
			i += blockSizes[i];
		}
		this.dimension = dimension; this.lower = lower.clone(); this.diagonal = diagonal.clone();
		this.permutation = permutation.clone(); this.blockSizes = blockSizes.clone();
	}
	public int dimension() { return dimension; }
	public double[] lower() { return lower.clone(); }
	public double[] diagonalBlocks() { return diagonal.clone(); }
	public int[] permutation() { return permutation.clone(); }
	public int[] blockSizes() { return blockSizes.clone(); }
	// Normalize each row separately so that taking a 2x2 determinant does not
	// square the input scale. The same block equations give the multipliers
	// used in factorization and the diagonal solves for multiple right sides.
	static final class Block2x2 {
		final double firstScale, secondScale, determinant;
		private final double a, b, c;
		private final double aa, ab, ba, bb;

		Block2x2(double a, double b, double c) {
			this.a = a; this.b = b; this.c = c;
			double first = Math.max(Math.abs(a), Math.abs(b));
			double second = Math.max(Math.abs(b), Math.abs(c));
			firstScale = first == 0.0 ? 1.0 : first;
			secondScale = second == 0.0 ? 1.0 : second;
			aa = a / firstScale;
			ab = b / firstScale;
			ba = b / secondScale;
			bb = c / secondScale;
			determinant = aa * bb - ab * ba;
		}

		void solve(double first, double second, double[] output, int firstIndex, int secondIndex) {
			double x = first / firstScale, y = second / secondScale;
			output[firstIndex] = (bb * x - ab * y) / determinant;
			output[secondIndex] = (aa * y - ba * x) / determinant;
			if ((!Double.isFinite(output[firstIndex]) || !Double.isFinite(output[secondIndex]))
					&& determinant != 0 && Double.isFinite(determinant)
					&& Double.isFinite(first) && Double.isFinite(second)) {
				// A finite solution can outlive an overflowing normalized RHS or numerator.
				BigDecimal da = new BigDecimal(a), db = new BigDecimal(b), dc = new BigDecimal(c);
				BigDecimal u = new BigDecimal(first), v = new BigDecimal(second);
				BigDecimal det = da.multiply(dc).subtract(db.multiply(db));
				if (det.signum() != 0) {
					output[firstIndex] = dc.multiply(u).subtract(db.multiply(v))
							.divide(det, MathContext.DECIMAL128).doubleValue();
					output[secondIndex] = da.multiply(v).subtract(db.multiply(u))
							.divide(det, MathContext.DECIMAL128).doubleValue();
				}
			}
		}
	}

	private Block2x2 block(int i) {
		int index = i * dimension + i;
		return new Block2x2(diagonal[index], diagonal[index + 1], diagonal[index + dimension + 1]);
	}

	public int determinantSign() {
		int sign = 1;
		for (int i = 0; i < dimension; i += blockSizes[i]) {
			double determinant = blockSizes[i] == 2 ? block(i).determinant : diagonal[i * dimension + i];
			if (determinant == 0.0) return 0;
			if (determinant < 0.0) sign = -sign;
		}
		return sign;
	}

	public double logAbsDeterminant() {
		double value = 0.0;
		for (int i = 0; i < dimension; i += blockSizes[i]) {
			if (blockSizes[i] == 2) {
				Block2x2 block = block(i);
				value += Math.log(Math.abs(block.determinant)) + Math.log(block.firstScale)
						+ Math.log(block.secondScale);
			} else value += Math.log(Math.abs(diagonal[i * dimension + i]));
		}
		return value;
	}
	public double[] solve(double[] right) { return solve(right, 1); }
	public double[] solve(double[] right, int columns) {
		if (columns < 1 || right == null || right.length != (long) dimension * columns)
			throw new IllegalArgumentException("invalid symmetric-indefinite right side");
		double[] work = new double[right.length];
		for (int row = 0; row < dimension; row++)
			System.arraycopy(right, permutation[row] * columns, work, row * columns, columns);
		for (int row = 0; row < dimension; row++) for (int column = 0; column < columns; column++) {
			double value = work[row * columns + column];
			for (int k = 0; k < row; k++) value -= lower[row * dimension + k] * work[k * columns + column];
			work[row * columns + column] = value;
		}
		for (int i = 0; i < dimension;) {
			if (blockSizes[i] == 2) {
				Block2x2 block = block(i);
				for (int column = 0; column < columns; column++) {
					int first = i * columns + column, second = first + columns;
					block.solve(work[first], work[second], work, first, second);
				}
				i += 2;
			} else {
				for (int column = 0; column < columns; column++)
					work[i * columns + column] /= diagonal[i * dimension + i];
				i++;
			}
		}
		for (int row = dimension - 1; row >= 0; row--) for (int column = 0; column < columns; column++) {
			double value = work[row * columns + column];
			for (int k = row + 1; k < dimension; k++) value -= lower[k * dimension + row] * work[k * columns + column];
			work[row * columns + column] = value;
		}
		double[] result = new double[work.length];
		for (int row = 0; row < dimension; row++)
			System.arraycopy(work, row * columns, result, permutation[row] * columns, columns);
		return result;
	}
}
