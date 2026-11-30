package jdistlib.disttest;

import org.junit.Test;
import static org.junit.Assert.*;

public class PValueCombinationTest {
	@Test public void weightedResultMatchesHighPrecisionCotangents() {
		double[] p = {0.01, 0.2, 0.9};
		assertEquals(0.029437901408123837, PValueCombination.acat(p, new double[]{2, 3, 1}), 1e-16);
		assertEquals(0.029437901408123837, PValueCombination.acat(p, new double[]{2e307, 3e307, 1e307}), 5e-15);
		assertEquals(0.5, PValueCombination.acat(new double[]{0.25, 0.75}, null), 3e-16);
	}

	@Test public void extremeLogTailsAndEndpoints() {
		assertEquals(-1000 + Math.log(3), PValueCombination.logAcat(
				new double[]{-1000, Math.log(0.5), Math.log(0.8)}, null), 3e-13);
		assertEquals(-1e-300, PValueCombination.logAcat(new double[]{-1e-300}, null), 1e-313);
		assertEquals(0, PValueCombination.acat(new double[]{0, 1}, new double[]{1, 0}), 0);
		assertEquals(1, PValueCombination.acat(new double[]{1, 0.2}, null), 0);
		assertThrows(IllegalArgumentException.class, () -> PValueCombination.acat(new double[]{0, 1}, null));
		assertThrows(IllegalArgumentException.class, () -> PValueCombination.acat(new double[]{0.1}, new double[]{0}));
		assertThrows(IllegalArgumentException.class, () -> PValueCombination.logAcat(new double[]{1}, null));
	}
}
