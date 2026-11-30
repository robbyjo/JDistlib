package jdistlib;

import jdistlib.finance.DistributionFit;
import jdistlib.generic.GenericDistribution;
import org.junit.Test;
import static org.junit.Assert.*;

public class IntervalProbabilityTest {
	@Test public void normalIntervalsRetainBothTailsAndNarrowCentralMass() {
		Normal normal = new Normal();
		assertEquals(1.128512207423599e-19, normal.intervalProbability(9, 10), 3e-33);
		assertEquals(normal.logIntervalProbability(9, 10), normal.logIntervalProbability(-10, -9), 1e-14);
		assertEquals(-804.6084420137538, normal.logIntervalProbability(40, 41), 2e-12);
		assertEquals(-1.523970604832105e-23, normal.logIntervalProbability(-10, 10), 3e-37);
		assertEquals(Math.log(Double.MIN_VALUE) - 0.5 * Math.log(2 * Math.PI),
				normal.logIntervalProbability(0, Double.MIN_VALUE), 1e-12);
	}

	@Test public void discreteIntervalsRespectAtomsAndBoundaries() {
		Binomial law = new Binomial(2, 0.5);
		assertEquals(0.5, law.intervalProbability(0, 1), 1e-15);
		assertEquals(0, law.intervalProbability(0, 0.99), 0);
		assertEquals(0, law.intervalProbability(2, 3), 0);
		assertEquals(0, law.intervalProbability(1, 1), 0);
		assertEquals(1, law.intervalProbability(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY), 0);
		assertTrue(Double.isNaN(law.intervalProbability(1, 0)));
		assertTrue(Double.isNaN(law.intervalProbability(Double.NaN, 0)));
	}

	@Test public void intervalCensoredFitRecoversLocationFromOppositeTails() {
		DistributionFit.ParametricFamily family = new DistributionFit.ParametricFamily() {
			public int parameterCount() { return 1; }
			public double lowerBound(int index) { return -1; }
			public double upperBound(int index) { return 1; }
			public GenericDistribution distribution(double[] parameters) { return new Normal(parameters[0], 1); }
		};
		DistributionFit.Result result = DistributionFit.maximumLikelihood(new DistributionFit.Observation[]{
				DistributionFit.Observation.interval(-10, -9), DistributionFit.Observation.interval(9, 10)
		}, family, new double[]{0.4});
		assertTrue(result.isConverged());
		assertEquals(0, result.getParameters()[0], 3e-7);
		assertEquals(-2 * Math.log(1.128512207423599e-19), result.getObjective(), 1e-12);
	}
}
