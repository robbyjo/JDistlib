package jdistlib.util;

import java.util.Arrays;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

public class UtilitiesTest {
	@Test public void radixSortMatchesStableOrderForAllOverloads() {
		Random random = new Random(154);
		for (int n : new int[]{0, 1, 20, 257, 2048}) {
			int[] integers = new int[n];
			long[] longs = new long[n];
			double[] doubles = new double[n];
			Integer[] payload = new Integer[n];
			int[] indices = new int[n];
			for (int i = 0; i < n; i++) {
				integers[i] = i % 3 == 0 ? -1 : random.nextInt();
				longs[i] = i % 3 == 0 ? -1L : random.nextLong();
				doubles[i] = i % 3 == 0 ? -1 : Double.longBitsToDouble(longs[i]);
				payload[i] = indices[i] = i;
			}
			if (n >= 4) {
				doubles[0] = Double.NaN;
				doubles[1] = -0.0;
				doubles[2] = 0.0;
				doubles[3] = Double.NEGATIVE_INFINITY;
			}
			int[] iExpected = integers.clone(), iPlain = integers.clone(), iPaired = integers.clone();
			long[] lExpected = longs.clone(), lPlain = longs.clone(), lPaired = longs.clone();
			double[] dExpected = doubles.clone(), dPlain = doubles.clone(), dPaired = doubles.clone();
			Arrays.sort(iExpected); Arrays.sort(lExpected); Arrays.sort(dExpected);
			Utilities.sort(iPlain); Utilities.sort(lPlain); Utilities.sort(dPlain);
			assertArrayEquals(iExpected, iPlain); assertArrayEquals(lExpected, lPlain);
			assertArrayEquals(dExpected, dPlain, 0);
			Integer[] iOrder = payload.clone(), lOrder = payload.clone(), dOrder = payload.clone();
			Arrays.sort(iOrder, (a,b) -> Integer.compare(integers[a], integers[b]));
			Arrays.sort(lOrder, (a,b) -> Long.compare(longs[a], longs[b]));
			Arrays.sort(dOrder, (a,b) -> Double.compare(doubles[a], doubles[b]));
			Integer[] iPayload = payload.clone(), lPayload = payload.clone(), dPayload = payload.clone();
			Utilities.sort(iPaired, iPayload); Utilities.sort(lPaired, lPayload); Utilities.sort(dPaired, dPayload);
			assertArrayEquals(iExpected, iPaired); assertArrayEquals(iOrder, iPayload);
			assertArrayEquals(lExpected, lPaired); assertArrayEquals(lOrder, lPayload);
			assertArrayEquals(dExpected, dPaired, 0); assertArrayEquals(dOrder, dPayload);
			int[] iIndex = indices.clone(), lIndex = indices.clone(), dIndex = indices.clone();
			Utilities.sort(integers, iIndex); Utilities.sort(longs, lIndex); Utilities.sort(doubles, dIndex);
			for (int i = 0; i < n; i++) {
				assertEquals(iOrder[i].intValue(), iIndex[i]);
				assertEquals(lOrder[i].intValue(), lIndex[i]);
				assertEquals(dOrder[i].intValue(), dIndex[i]);
			}
		}
	}

	@Test public void sequenceAndVectorUtilitiesHandleEmptyAndUnequalLengths() {
		assertArrayEquals(new double[]{1,2,3,1,2,3}, Utilities.rep(new double[]{1,2,3}, 2), 0);
		assertArrayEquals(new String[]{"b", "a"}, Utilities.unique(new String[]{"b", "a", "b"}));
		assertArrayEquals(new double[]{5}, Utilities.seq_int(5, 8, 1), 0);
		assertArrayEquals(new double[]{3, 2, 1}, Utilities.seq(3., 1., -1), 0);
		assertArrayEquals(new double[]{0, .1, .2, .3}, Utilities.seq(0., .3, .1), 1e-16);
		assertArrayEquals(new double[]{-Double.MAX_VALUE, 0, Double.MAX_VALUE},
				Utilities.seq_int(-Double.MAX_VALUE, Double.MAX_VALUE, 3), 0);
		assertArrayEquals(new int[]{Integer.MIN_VALUE, -1, Integer.MAX_VALUE - 1},
				Utilities.seq(Integer.MIN_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE));
		assertArrayEquals(new int[0], Utilities.seq_along(new double[0]));
		double[][] empty = Utilities.rle(new double[0]);
		assertEquals(0, empty[0].length); assertEquals(0, empty[1].length);
		double[][] runs = Utilities.rle(new double[]{1, 1, 2, 3, 3});
		assertArrayEquals(new double[]{1,2,3}, runs[0], 0);
		assertArrayEquals(new double[]{2,1,2}, runs[1], 0);
	}

	@Test(expected=IllegalArgumentException.class, timeout=2000)
	public void oversizedSampleFailsImmediately() {
		Utilities.sample_int(2, 3);
	}
}
