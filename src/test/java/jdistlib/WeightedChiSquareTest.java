package jdistlib;

import java.util.Arrays;
import jdistlib.finance.NumericalEstimate;
import org.junit.Test;
import static org.junit.Assert.*;

public class WeightedChiSquareTest {
	@Test public void zeroAndRepeatedRootsReduceToKnownLaws() {
		assertEquals(0, WeightedChiSquare.survival(0, new double[]{0}).valueOrThrow(), 0);
		assertEquals(1, WeightedChiSquare.survival(-1, new double[0]).valueOrThrow(), 0);
		assertEquals(1, WeightedChiSquare.survival(0, new double[]{0, 2}).valueOrThrow(), 0);
		assertEquals(Math.exp(-2), WeightedChiSquare.survival(12, new double[]{3, 0, 3}).valueOrThrow(), 1e-15);
		assertThrows(IllegalArgumentException.class, () -> WeightedChiSquare.survival(2, new double[]{-1}));
	}

	@Test public void twoUnequalExponentialScalesGiveAnalyticTail() {
		for (double q : new double[]{1, 12, 80, 160}) {
			double expected = 2 * Math.exp(-q / 4) - Math.exp(-q / 2);
			NumericalEstimate result = WeightedChiSquare.survival(q, new double[]{2, 1, 1, 2});
			assertEquals(expected, result.valueOrThrow(), 1e-8 * expected);
			assertTrue(Math.abs(expected - result.getValue()) <= result.getAbsoluteError());
		}
	}

	@Test public void nearlyRankOneSpectrumRetainsSmallTail() {
		double expected = ChiSquare.cumulative(40, 1, false, false);
		NumericalEstimate tail = WeightedChiSquare.survival(40, new double[]{1e-18, 1});
		assertEquals(expected, tail.valueOrThrow(), 1e-13 * expected);
		assertFalse(WeightedChiSquare.survival(2, new double[]{1e-5, 1}, 1e-12, 1).isConverged());
	}

	@Test public void daviesMatchesIndependentGammaConvolutionAndRescaling() {
		// Independent 60-digit quadrature of the sum of two Erlang laws.
		double[] roots = new double[16];
		Arrays.fill(roots, 1);
		Arrays.fill(roots, 8, 16, 0.125);
		NumericalEstimate ordinary = WeightedChiSquare.survival(16, roots, 1e-8, 100000);
		assertEquals("Davies inversion", ordinary.getStrategy());
		assertEquals(0.059908558648977906, ordinary.valueOrThrow(), ordinary.getAbsoluteError());
		Arrays.fill(roots, 8, 16, 2);
		for (int i = 0; i < roots.length; i++) roots[i] *= 1e-150;
		NumericalEstimate rare = WeightedChiSquare.survival(120e-150, roots, 1e-13, 100000);
		assertEquals(5.011194252273775e-9, rare.valueOrThrow(), rare.getAbsoluteError());
		NumericalEstimate limited = WeightedChiSquare.survival(60e-150, roots, 1e-12, 1);
		assertFalse(limited.isConverged());
		assertThrows(IllegalStateException.class, limited::valueOrThrow);
	}
}
