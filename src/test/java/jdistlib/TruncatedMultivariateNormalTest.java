package jdistlib;

import jdistlib.rng.MersenneTwister;
import org.junit.Test;
import static org.junit.Assert.*;

public class TruncatedMultivariateNormalTest {
	private static final double INF = Double.POSITIVE_INFINITY;
	private static final double[][] CORRELATED = {{1, 0.5}, {0.5, 1}};

	@Test public void independentCoordinatesRetainUnderflowedMassAndCallerOrder() {
		double[] upper = {INF, 41};
		TruncatedMultivariateNormal box = new TruncatedMultivariateNormal(new double[]{2, 0},
				new double[][]{{4, 0}, {0, 1}}, new double[]{2, 40}, upper);
		upper[1] = -1;
		assertEquals(Math.log(0.5) - 804.6084420137538, box.getLogProbability(), 2e-12);
		assertEquals(1, box.getAcceptanceEstimate().probability, 0);
		assertEquals(0, box.density(new double[]{1, 40}, false), 0);
		assertTrue(Double.isFinite(box.density(new double[]{3, 40.1}, true)));
		MersenneTwister a = new MersenneTwister(74), b = new MersenneTwister(74);
		for (int i = 0; i < 64; i++) {
			double[] x = box.random(a, 1);
			assertArrayEquals(x, box.random(b, 1), 0);
			assertTrue(x[0] >= 2 && x[1] >= 40 && x[1] <= 41);
		}
	}

	@Test public void positiveQuadrantHasKnownMassDensityAndMean() {
		TruncatedMultivariateNormal box = new TruncatedMultivariateNormal(new double[2], CORRELATED,
				new double[2], new double[]{INF, INF});
		assertEquals(1.0 / 3, Math.exp(box.getLogProbability()), 2e-5);
		assertEquals(3 / (Math.PI * Math.sqrt(3)), box.density(new double[2], false), 4e-5);
		MersenneTwister random = new MersenneTwister(197);
		double sum = 0;
		for (int i = 0; i < 6000; i++) {
			double[] x = box.random(random);
			assertTrue(x[0] >= 0 && x[1] >= 0);
			sum += x[1];
		}
		assertEquals(4.5 / (2 * Math.sqrt(2 * Math.PI)), sum / 6000, 0.03);
	}

	@Test public void tiltedProposalHandlesCorrelatedFortySigmaBox() {
		TruncatedMultivariateNormal box = new TruncatedMultivariateNormal(new double[2], CORRELATED,
				new double[]{40, 40}, new double[]{INF, INF});
		// 60-digit quadrature of phi(x) * P(Y > 40 | X=x), integrated from 40.
		assertEquals(-1074.9303321285276, box.getLogProbability(), 2e-5);
		assertTrue(box.getAcceptanceEstimate().probability > 0.9);
		assertTrue(Double.isFinite(box.density(new double[]{40, 40}, true)));
		double[] x = box.random(new MersenneTwister(43), 10);
		assertTrue(x[0] >= 40 && x[1] >= 40);
	}

	@Test public void rejectsDegenerateBoxesAndInvalidCovariance() {
		assertThrows(IllegalArgumentException.class, () -> new TruncatedMultivariateNormal(
				new double[2], CORRELATED, new double[2], new double[]{1, 0}));
		assertThrows(IllegalArgumentException.class, () -> new TruncatedMultivariateNormal(
				new double[2], new double[][]{{1, 2}, {2, 1}}, new double[2], new double[]{1, 1}));
	}

	@Test public void rareBoxWithOpposingCorrelation() {
		TruncatedMultivariateNormal box = new TruncatedMultivariateNormal(new double[2],
				new double[][]{{1, -0.99}, {-0.99, 1}}, new double[]{9, 9}, new double[]{INF, INF});
		assertEquals(-8113.484334274683, box.getLogProbability(), 3e-5);
		assertTrue(box.getAcceptanceEstimate().isConverged());
		double[] x = box.random(new MersenneTwister(3), 20);
		assertTrue(x[0] >= 9 && x[1] >= 9);
	}

	@Test public void quadratureBudgetIsIndependentOfSampling() {
		TruncatedMultivariateNormal box = new TruncatedMultivariateNormal(new double[2], CORRELATED,
				new double[2], new double[]{INF, INF}, new MultivariateProbabilityOptions(0, 1e-15, 8, 4),
				new MersenneTwister(17));
		assertFalse(box.getAcceptanceEstimate().isConverged());
		assertThrows(IllegalStateException.class, () -> box.density(new double[2], true));
		double[] draw = box.random(new MersenneTwister(31));
		assertTrue(draw[0] >= 0 && draw[1] >= 0);
	}
}
