package jdistlib.math.spline;

import java.util.function.IntToDoubleFunction;
import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class SmoothSplineIntervalTest {
	@Test(timeout = 5000)
	public void searchesAboveTwoToTheThirtiethWithoutOverflow() {
		int knotCount = 1_500_000_000;
		IntToDoubleFunction knotAt = index -> {
			assertTrue("knot index " + index, index >= 0 && index < knotCount);
			return index;
		};
		int[] flag = new int[1];
		int firstLargeIndex = 1 << 30;
		assertEquals(firstLargeIndex,
			SmoothSpline.determineInterval(knotCount, knotAt, firstLargeIndex + 0.5, 0, flag));
		assertEquals(knotCount - 2,
			SmoothSpline.determineInterval(knotCount, knotAt, knotCount - 1.5, knotCount - 10, flag));
		assertEquals(0, flag[0]);
		assertEquals(knotCount - 1,
			SmoothSpline.determineInterval(knotCount, knotAt, knotCount - 1.0, 0, flag));
		assertEquals(1, flag[0]);
	}
}
