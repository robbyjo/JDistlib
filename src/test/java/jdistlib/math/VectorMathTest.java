/*
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
package jdistlib.math;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import jdistlib.Poisson;

public class VectorMathTest {
    @Test public void finitePredicatesAndProductsRespectIeeeValues() {
        double[] nan = {Double.NaN};
        assertFalse(VectorMath.allFinite(nan));
        assertFalse(VectorMath.allLt(nan, 0));
        assertFalse(VectorMath.allGt(nan, 0));
        org.junit.Assert.assertEquals(-24, VectorMath.prod(new double[]{-2,-3,-4}), 0);
        org.junit.Assert.assertEquals(Double.MAX_VALUE, VectorMath.prod(
                new double[]{Double.MAX_VALUE, 2, .5}), 0);
        org.junit.Assert.assertEquals(Double.MIN_VALUE, VectorMath.prod(
                new double[]{Double.MIN_VALUE, .5, 2}), 0);
        assertTrue(Double.isNaN(VectorMath.prod(new double[]{0, Double.POSITIVE_INFINITY})));
        org.junit.Assert.assertEquals(1, VectorMath.geom_sd(new double[]{1e300,1e300,1e300}), 0);
        org.junit.Assert.assertEquals(0, VectorMath.diff(new double[]{1}, 2, 1).length);
        for (double x : VectorMath.summary(new double[0])) assertTrue(Double.isNaN(x));
    }
    @Test
    public void scaledEqualityIsSymmetricForNegativeValues() {
        assertTrue(VectorMath.isEqualScaled(-1.0e100, -1.0e100 * (1 + 1e-14), 2e-14));
        assertFalse(VectorMath.isEqualScaled(-1.0e100, -2.0e100, 1e-12));
    }

    @Test
    public void vectorEqualityHandlesScaleAndSpecialValues() {
        assertTrue(VectorMath.allEqual(
                new double[] {-5000, Double.POSITIVE_INFINITY, Double.NaN},
                new double[] {-5000 + 5e-13, Double.POSITIVE_INFINITY, Double.NaN},
                2e-16));
        assertFalse(VectorMath.allEqual(
                new double[] {Double.POSITIVE_INFINITY},
                new double[] {Double.NEGATIVE_INFINITY}, 1e-12));
    }

    @Test
    public void poissonDensityDoesNotNarrowLargeIntegerValuedDoubles() {
        assertTrue(VectorMath.isEqualScaled(
                -7.1280137882815411781632e22,
                Poisson.density(1e20, 1e-290, true), 2e-15));
    }
}
