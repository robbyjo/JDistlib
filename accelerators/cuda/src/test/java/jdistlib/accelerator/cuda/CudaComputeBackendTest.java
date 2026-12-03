/* Copyright (C) 2026 Roby Joehanes; GPL-2.0-or-later */
package jdistlib.accelerator.cuda;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Assume;
import org.junit.Test;

import jdistlib.accelerator.CpuComputeBackend;
import jdistlib.accelerator.FloatSingularValueDecomposition;
import jdistlib.accelerator.FloatSymmetricEigenDecomposition;
import jdistlib.accelerator.Compute;
import jdistlib.accelerator.ComputeBackend;
import jdistlib.accelerator.ComputeApi;
import jdistlib.accelerator.ComputeBackends;
import jdistlib.accelerator.ComputeSelection;
import jdistlib.accelerator.LogisticRegressionBatchResult;
import jdistlib.accelerator.MatrixTranspose;
import jdistlib.accelerator.MatrixTriangle;
import jdistlib.accelerator.MatrixDiagonal;
import jdistlib.accelerator.MatrixSide;
import jdistlib.accelerator.PreparedTransposeProduct;
import jdistlib.accelerator.PreparedCsrMatrix;
import jdistlib.accelerator.PreparedFloatCsrMatrix;
import jdistlib.accelerator.SingularValueDecomposition;
import jdistlib.accelerator.SymmetricEigenDecomposition;
import jdistlib.accelerator.UnaryOperation;
import jdistlib.inference.AcceleratedLogisticRegression;
import jdistlib.inference.AdaptiveStaticHamiltonianMonteCarlo;
import jdistlib.inference.AdaptiveStaticHmcOptions;
import jdistlib.inference.AdaptiveStaticHmcResult;
import jdistlib.inference.ComputeNuts;
import jdistlib.inference.SamplingOptions;
import jdistlib.matrix.CsrMatrix;
import jdistlib.matrix.FloatCsrMatrix;

public class CudaComputeBackendTest {
	@Test public void cudaServiceCanBeRequiredBySamplingOptions() {
		CudaComputeBackend probe = new CudaComputeBackend(); Assume.assumeTrue(probe.available()); probe.close();
		SamplingOptions options = SamplingOptions.builder().warmupIterations(1).sampleIterations(1)
				.backend(Compute.CUDA).nutsBackend(ComputeNuts.FORCE).build();
		double[][] design = {{1, -1}, {1, 0}, {1, 1}}; double[] outcomes = {0, 0, 1};
		try (AcceleratedLogisticRegression target = AcceleratedLogisticRegression.forNuts(
				options, design, outcomes, 1.0)) {
			assertEquals("cuda", target.computeBackend().id());
		}
		try (ComputeSelection selection = ComputeBackends.select(Compute.CUDA)) {
			assertEquals("cuda", selection.selectedBackend());
			assertEquals(ComputeApi.CUDA, selection.deviceInfo().api());
			assertTrue(!"unknown".equals(selection.deviceInfo().driverVersion()));
		}
	}
	@Test public void cudaMatchesCpuReference() {
		CudaComputeBackend cuda = new CudaComputeBackend();
		Assume.assumeTrue(cuda.available());
		try {
			CpuComputeBackend cpu = new CpuComputeBackend();
			double[] x = {0.2, -0.7, 1.1, 2.0}, y = {1.0, 2.0, -1.0, 0.5};
			assertArrayEquals(new double[] {2}, cuda.axpy(0, new double[] {Double.NaN},
					new double[] {2}), 0);
			float[] singleAxpy = {1, 2};
			cuda.saxpy(1, -0.0f, new float[] {Float.POSITIVE_INFINITY}, 0, 1, singleAxpy, 1, 1);
			assertArrayEquals(new float[] {1, 2}, singleAxpy, 0);
			assertEquals(1, cuda.dgeqp3(new double[] {0, 1e-200}, 1, 2).rank());
			assertEquals(1, cuda.sgeqp3(new float[] {0, 1e-30f}, 1, 2).rank());
			double[] zeroSolve = {Double.NaN};
			cuda.dtrsm(MatrixSide.LEFT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
					MatrixDiagonal.NON_UNIT, 1, 1, 0, new double[] {Double.NaN}, zeroSolve);
			assertEquals(0, zeroSolve[0], 0);
			double[] symmetric = {1, Double.NaN, 2, 3};
			cuda.dsyrk(MatrixTranspose.NONE, 2, 1, 1, new double[] {2, 4}, 1, symmetric);
			assertArrayEquals(new double[] {5, 10, 10, 19}, symmetric, 0);
			double[] emptyProduct = {Double.NaN};
			cuda.dcsrmv(1, new CsrMatrix(1, 1, new double[0], new int[0], new int[] {1, 1}),
					new double[] {2}, 0, emptyProduct);
			assertEquals(0, emptyProduct[0], 0);
			assertEquals(Double.POSITIVE_INFINITY, cuda.dnrm2(2,
					new double[] {Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY}, 0, 1), 0);
			assertTrue(Float.isNaN(cuda.snrm2(1, new float[] {Float.NaN}, 0, 1)));
			LogisticRegressionBatchResult saturated = cuda.logisticRegression(
					new double[][] {{1}}, new double[] {1}, new double[][] {{40}}, 0);
			assertEquals(-Math.log1p(Math.exp(-40)), saturated.logDensities()[0], 1e-30);
			assertEquals(Math.exp(-40), saturated.gradients()[0][0], 1e-30);
			assertArrayEquals(cpu.unary(UnaryOperation.LOGISTIC, x),
					cuda.unary(UnaryOperation.LOGISTIC, x), 1e-14);
			assertArrayEquals(cpu.axpy(0.4, x, y), cuda.axpy(0.4, x, y), 1e-14);
			assertEquals(cpu.dot(x, y), cuda.dot(x, y), 1e-13);
			double[][] a = {{1, 2, 3}, {4, 5, 6}}, b = {{2, 1}, {0, 3}, {-1, 2}};
			assertMatrix(cpu.matrixMultiply(a, b), cuda.matrixMultiply(a, b), 1e-13);
			double[][] scoreDesign = {{1, 2, 3}, {4, 5, 6}, {-1, 0.5, 2}};
			double[][] scoreVectors = {{2, -1, 0.25}, {-3, 4, 1}};
			try (PreparedTransposeProduct expectedProduct = cpu.prepareTransposeProduct(scoreDesign);
					PreparedTransposeProduct actualProduct = cuda.prepareTransposeProduct(scoreDesign)) {
				assertMatrix(expectedProduct.multiply(scoreVectors), actualProduct.multiply(scoreVectors), 1e-12);
			}
			double[][] design = {{1, -1}, {0.5, 2}, {-2, 0.25}, {1.5, 0.3}};
			double[] outcomes = {1, 0, 1, 0};
			double[][] states = {{0.2, -0.3}, {1.0, 0.5}, {-0.7, 0.1}};
			LogisticRegressionBatchResult expected = cpu.logisticRegression(design, outcomes, states, 1.0);
			LogisticRegressionBatchResult actual = cuda.logisticRegression(design, outcomes, states, 1.0);
			assertArrayEquals(expected.logDensities(), actual.logDensities(), 1e-12);
			assertMatrix(expected.gradients(), actual.gradients(), 1e-12);
			assertTrue(cuda.capabilities().doublePrecision());
			assertPortableLinearAlgebra(cpu, cuda, 2e-12);
			assertPortableSinglePrecision(cpu, cuda, 3e-5f);
		} finally { cuda.close(); }
	}
	@Test public void cudaLikelihoodFeedsBatchedAdaptiveStaticHmc() {
		CudaComputeBackend cuda = new CudaComputeBackend(); Assume.assumeTrue(cuda.available());
		double[][] design = new double[64][2]; double[] outcomes = new double[64];
		for (int i = 0; i < design.length; i++) { design[i][0] = 1.0; design[i][1] = (i - 31.5) / 16.0; outcomes[i] = i >= 32 ? 1.0 : 0.0; }
		try (AcceleratedLogisticRegression target = new AcceleratedLogisticRegression(cuda, design, outcomes, 0.5)) {
			AdaptiveStaticHmcResult result = AdaptiveStaticHamiltonianMonteCarlo.sample(target,
					new double[][] {{0, -0.2}, {0, 0.2}, {-0.2, 0}, {0.2, 0}},
					AdaptiveStaticHmcOptions.builder().warmupIterations(20).sampleIterations(20).maximumLeapfrogSteps(4).build(), 810L);
			assertEquals(4, result.chains().length); assertEquals(20, result.chains()[0].size());
			for (int chain = 0; chain < result.chains().length; chain++) assertEquals(jdistlib.inference.ChainResult.Status.SUCCESS, result.chains()[chain].status());
		} finally { cuda.close(); }
	}
	@Test public void cudaRunsFp64AndFp32DecompositionsOnDevice() {
		CudaComputeBackend cuda=new CudaComputeBackend();Assume.assumeTrue(cuda.available());try{
			double[] spd={4,2,2,3};assertArrayEquals(new double[]{2,0,1,Math.sqrt(2)},cuda.dpotrf(spd,2).lower(),2e-13);
			assertArrayEquals(new double[]{1,2},cuda.dgeqp3(new double[]{1,1,1,2,1,3,1,4},4,2).solveLeastSquares(new double[]{3,5,7,9}),3e-13);
			double[] symmetric={4,1,1,1,3,0,1,0,2};assertArrayEquals(symmetric,reconstruct(cuda.dsyev(symmetric,3)),4e-12);
			double[] tall={1,2,3,4,5,6,-1,2,0,3,1,2},wide={1,2,3,4,-1,0,2,5};
			assertArrayEquals(tall,reconstruct(cuda.dgesvd(tall,4,3)),8e-12);assertArrayEquals(wide,reconstruct(cuda.dgesvd(wide,2,4)),8e-12);
			float[] fspd={4,2,2,3};assertArrayEquals(new float[]{2,0,1,(float)Math.sqrt(2)},cuda.spotrf(fspd,2).lower(),3e-5f);
			assertArrayEquals(new float[]{1,2},cuda.sgeqp3(new float[]{1,1,1,2,1,3,1,4},4,2).solveLeastSquares(new float[]{3,5,7,9}),8e-5f);
			float[] fsymmetric={4,1,1,1,3,0,1,0,2};assertArrayEquals(fsymmetric,reconstruct(cuda.ssyev(fsymmetric,3)),2e-4f);
			float[] ftall={1,2,3,4,5,6,-1,2,0,3,1,2},fwide={1,2,3,4,-1,0,2,5};
			assertArrayEquals(ftall,reconstruct(cuda.sgesvd(ftall,4,3)),4e-4f);assertArrayEquals(fwide,reconstruct(cuda.sgesvd(fwide,2,4)),4e-4f);
			assertTrue(cuda.capabilities().nativeFactorizations());
		}finally{cuda.close();}}
	private static double[] reconstruct(SymmetricEigenDecomposition d){int n=d.dimension();double[]s=d.eigenvalues(),v=d.eigenvectors(),r=new double[n*n];for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++)r[i*n+j]+=v[i*n+k]*s[k]*v[j*n+k];return r;}
	private static float[] reconstruct(FloatSymmetricEigenDecomposition d){int n=d.dimension();float[]s=d.eigenvalues(),v=d.eigenvectors(),r=new float[n*n];for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++)r[i*n+j]+=v[i*n+k]*s[k]*v[j*n+k];return r;}
	private static double[] reconstruct(SingularValueDecomposition d){int m=d.rows(),n=d.columns(),q=d.components();double[]s=d.singularValues(),u=d.leftSingularVectors(),v=d.rightSingularVectorsTransposed(),r=new double[m*n];for(int i=0;i<m;i++)for(int j=0;j<n;j++)for(int k=0;k<q;k++)r[i*n+j]+=u[i*q+k]*s[k]*v[k*n+j];return r;}
	private static float[] reconstruct(FloatSingularValueDecomposition d){int m=d.rows(),n=d.columns(),q=d.components();float[]s=d.singularValues(),u=d.leftSingularVectors(),v=d.rightSingularVectorsTransposed(),r=new float[m*n];for(int i=0;i<m;i++)for(int j=0;j<n;j++)for(int k=0;k<q;k++)r[i*n+j]+=u[i*q+k]*s[k]*v[k*n+j];return r;}
	private static void assertMatrix(double[][] expected, double[][] actual, double tolerance) {
		assertEquals(expected.length, actual.length);
		for (int i = 0; i < expected.length; i++) assertArrayEquals(expected[i], actual[i], tolerance);
	}
	private static void assertPortableLinearAlgebra(ComputeBackend cpu,
			ComputeBackend actual, double tolerance) {
		double[] x = {99, 1, 99, -2, 99, 3}, expectedY = {5, 99, 6, 99, 7, 99};
		double[] actualY = expectedY.clone(); cpu.daxpy(3, 0.5, x, 1, 2, expectedY, 0, 2);
		actual.daxpy(3, 0.5, x, 1, 2, actualY, 0, 2); assertArrayEquals(expectedY, actualY, tolerance);
		assertEquals(cpu.ddot(3, x, 1, 2, expectedY, 0, 2),
				actual.ddot(3, x, 1, 2, actualY, 0, 2), tolerance);
		assertEquals(cpu.dnrm2(3, x, 1, 2), actual.dnrm2(3, x, 1, 2), tolerance);
		double[] matrix = {1, 2, 3, 4, 5, 6}, vector = {2, -1}, expectedV = {1, 1, 1}, actualV = expectedV.clone();
		cpu.dgemv(MatrixTranspose.TRANSPOSE, 2, 3, 1.2, matrix, vector, 0.3, expectedV);
		actual.dgemv(MatrixTranspose.TRANSPOSE, 2, 3, 1.2, matrix, vector, 0.3, actualV);
		assertArrayEquals(expectedV, actualV, tolerance);
		double[] right = {2, 0, -1, 1, 3, 2}, expectedM = {1, 1, 1, 1}, actualM = expectedM.clone();
		cpu.dgemm(MatrixTranspose.NONE, MatrixTranspose.TRANSPOSE, 2, 2, 3,
				0.7, matrix, right, -0.2, expectedM);
		actual.dgemm(MatrixTranspose.NONE, MatrixTranspose.TRANSPOSE, 2, 2, 3,
				0.7, matrix, right, -0.2, actualM); assertArrayEquals(expectedM, actualM, tolerance);
		double[] storedTranspose = {1,4,2,5,3,6}, ordinaryRight = {2,1,0,3,-1,2};
		double[] expectedMt = new double[4], actualMt = new double[4];
		cpu.dgemm(MatrixTranspose.TRANSPOSE, MatrixTranspose.NONE, 2, 2, 3,
				1.0, storedTranspose, ordinaryRight, 0.0, expectedMt);
		actual.dgemm(MatrixTranspose.TRANSPOSE, MatrixTranspose.NONE, 2, 2, 3,
				1.0, storedTranspose, ordinaryRight, 0.0, actualMt); assertArrayEquals(expectedMt, actualMt, tolerance);
		double[] expectedRank = new double[4], actualRank = new double[4];
		cpu.dsyrk(MatrixTranspose.NONE, 2, 3, 1.0, matrix, 0.0, expectedRank);
		actual.dsyrk(MatrixTranspose.NONE, 2, 3, 1.0, matrix, 0.0, actualRank);
		assertArrayEquals(expectedRank, actualRank, tolerance);
		double[] triangular = {2,0,1,3}, expectedSolve = {2,10}, actualSolve = expectedSolve.clone();
		cpu.dtrsv(MatrixTriangle.LOWER, MatrixTranspose.NONE, MatrixDiagonal.NON_UNIT, 2, triangular, expectedSolve);
		actual.dtrsv(MatrixTriangle.LOWER, MatrixTranspose.NONE, MatrixDiagonal.NON_UNIT, 2, triangular, actualSolve);
		assertArrayEquals(expectedSolve, actualSolve, tolerance);
		double[] expectedMulti = {2,4,10,14}, actualMulti = expectedMulti.clone();
		cpu.dtrsm(MatrixSide.LEFT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
				MatrixDiagonal.NON_UNIT, 2, 2, 1.0, triangular, expectedMulti);
		actual.dtrsm(MatrixSide.LEFT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
				MatrixDiagonal.NON_UNIT, 2, 2, 1.0, triangular, actualMulti);
		assertArrayEquals(expectedMulti, actualMulti, tolerance);
		double[] expectedRight = {2,10,4,14}, actualRight = expectedRight.clone();
		cpu.dtrsm(MatrixSide.RIGHT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
				MatrixDiagonal.NON_UNIT, 2, 2, 1.0, triangular, expectedRight);
		actual.dtrsm(MatrixSide.RIGHT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
				MatrixDiagonal.NON_UNIT, 2, 2, 1.0, triangular, actualRight);
		assertArrayEquals(expectedRight, actualRight, tolerance);
		CsrMatrix sparse = new CsrMatrix(3, 3, new double[] {2, -1, 3, 4},
				new int[] {1, 3, 2, 3}, new int[] {1, 3, 4, 5});
		double[] expectedS = {1, 1, 1}, actualS = expectedS.clone();
		cpu.dcsrmv(1.3, sparse, new double[] {3, 5, 7}, 0.2, expectedS);
		actual.dcsrmv(1.3, sparse, new double[] {3, 5, 7}, 0.2, actualS);
		assertArrayEquals(expectedS, actualS, tolerance);
		double[] dense = {1, 2, 3, 4, 5, 6}, expectedSm = new double[6], actualSm = new double[6];
		cpu.dcsrmm(0.8, sparse, dense, 2, 0.0, expectedSm);
		actual.dcsrmm(0.8, sparse, dense, 2, 0.0, actualSm); assertArrayEquals(expectedSm, actualSm, tolerance);
		try (PreparedCsrMatrix prepared = actual.prepareDcsr(sparse)) {
			double[] preparedVector = {1,1,1};
			prepared.multiply(1.3, new double[] {3,5,7}, 0.2, preparedVector);
			assertArrayEquals(expectedS, preparedVector, tolerance);
			double[] preparedMatrix = new double[6];
			prepared.multiply(0.8, dense, 2, 0.0, preparedMatrix);
			assertArrayEquals(expectedSm, preparedMatrix, tolerance);
		}
		CsrMatrix empty = new CsrMatrix(2, 3, new double[0], new int[0], new int[] {1,1,1});
		double[] emptyResult = {2,3}; actual.dcsrmv(1.0, empty, new double[3], 0.5, emptyResult);
		assertArrayEquals(new double[] {1,1.5}, emptyResult, 0.0);
		assertTrue(actual.capabilities().denseLinearAlgebra());
		assertTrue(actual.capabilities().sparseLinearAlgebra());
		assertTrue(actual.capabilities().preparedSparseMatrices());
	}
	private static void assertPortableSinglePrecision(ComputeBackend cpu,
			ComputeBackend actual, float tolerance) {
		float[] x = {99, 1, 99, -2, 99, 3}, expectedY = {5, 99, 6, 99, 7, 99};
		float[] actualY = expectedY.clone(); cpu.saxpy(3, 0.5f, x, 1, 2, expectedY, 0, 2);
		actual.saxpy(3, 0.5f, x, 1, 2, actualY, 0, 2); assertArrayEquals(expectedY, actualY, tolerance);
		assertEquals(cpu.sdot(3, x, 1, 2, expectedY, 0, 2),
				actual.sdot(3, x, 1, 2, actualY, 0, 2), tolerance);
		assertEquals(cpu.snrm2(3, x, 1, 2), actual.snrm2(3, x, 1, 2), tolerance);
		float[] matrix = {1, 2, 3, 4, 5, 6}, vector = {2, -1};
		float[] expectedV = {1, 1, 1}, actualV = expectedV.clone();
		cpu.sgemv(MatrixTranspose.TRANSPOSE, 2, 3, 1.2f, matrix, vector, 0.3f, expectedV);
		actual.sgemv(MatrixTranspose.TRANSPOSE, 2, 3, 1.2f, matrix, vector, 0.3f, actualV);
		assertArrayEquals(expectedV, actualV, tolerance);
		float[] right = {2, 0, -1, 1, 3, 2}, expectedM = {1, 1, 1, 1}, actualM = expectedM.clone();
		cpu.sgemm(MatrixTranspose.NONE, MatrixTranspose.TRANSPOSE, 2, 2, 3,
				0.7f, matrix, right, -0.2f, expectedM);
		actual.sgemm(MatrixTranspose.NONE, MatrixTranspose.TRANSPOSE, 2, 2, 3,
				0.7f, matrix, right, -0.2f, actualM); assertArrayEquals(expectedM, actualM, tolerance);
		float[] expectedRank = new float[4], actualRank = new float[4];
		cpu.ssyrk(MatrixTranspose.NONE, 2, 3, 1.0f, matrix, 0.0f, expectedRank);
		actual.ssyrk(MatrixTranspose.NONE, 2, 3, 1.0f, matrix, 0.0f, actualRank);
		assertArrayEquals(expectedRank, actualRank, tolerance);
		float[] triangular = {2,0,1,3}, expectedSolve = {2,10}, actualSolve = expectedSolve.clone();
		cpu.strsv(MatrixTriangle.LOWER, MatrixTranspose.NONE, MatrixDiagonal.NON_UNIT, 2, triangular, expectedSolve);
		actual.strsv(MatrixTriangle.LOWER, MatrixTranspose.NONE, MatrixDiagonal.NON_UNIT, 2, triangular, actualSolve);
		assertArrayEquals(expectedSolve, actualSolve, tolerance);
		float[] expectedMulti = {2,4,10,14}, actualMulti = expectedMulti.clone();
		cpu.strsm(MatrixSide.LEFT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
				MatrixDiagonal.NON_UNIT, 2, 2, 1.0f, triangular, expectedMulti);
		actual.strsm(MatrixSide.LEFT, MatrixTriangle.LOWER, MatrixTranspose.NONE,
				MatrixDiagonal.NON_UNIT, 2, 2, 1.0f, triangular, actualMulti);
		assertArrayEquals(expectedMulti, actualMulti, tolerance);
		FloatCsrMatrix sparse = new FloatCsrMatrix(3, 3, new float[] {2, -1, 3, 4},
				new int[] {1, 3, 2, 3}, new int[] {1, 3, 4, 5});
		float[] expectedS = {1, 1, 1}, actualS = expectedS.clone();
		cpu.scsrmv(1.3f, sparse, new float[] {3, 5, 7}, 0.2f, expectedS);
		actual.scsrmv(1.3f, sparse, new float[] {3, 5, 7}, 0.2f, actualS);
		assertArrayEquals(expectedS, actualS, tolerance);
		float[] dense = {1, 2, 3, 4, 5, 6}, expectedSm = new float[6], actualSm = new float[6];
		cpu.scsrmm(0.8f, sparse, dense, 2, 0.0f, expectedSm);
		actual.scsrmm(0.8f, sparse, dense, 2, 0.0f, actualSm);
		assertArrayEquals(expectedSm, actualSm, tolerance);
		try (PreparedFloatCsrMatrix prepared = actual.prepareScsr(sparse)) {
			float[] preparedVector = {1,1,1};
			prepared.multiply(1.3f, new float[] {3,5,7}, 0.2f, preparedVector);
			assertArrayEquals(expectedS, preparedVector, tolerance);
			float[] preparedMatrix = new float[6];
			prepared.multiply(0.8f, dense, 2, 0.0f, preparedMatrix);
			assertArrayEquals(expectedSm, preparedMatrix, tolerance);
		}
	}
	@Test public void preparedDenseMatricesRemainOnCudaDevice(){CudaComputeBackend backend=new CudaComputeBackend();Assume.assumeTrue(backend.available());try{try(jdistlib.accelerator.PreparedDenseMatrix prepared=backend.prepareDge(new double[]{1,2,3,4,5,6},2,3)){double[]result=new double[4];prepared.multiply(MatrixTranspose.NONE,1,new double[]{1,0,0,1,1,1},2,0,result);assertArrayEquals(new double[]{4,5,10,11},result,1e-12);}try(jdistlib.accelerator.PreparedFloatDenseMatrix prepared=backend.prepareSge(new float[]{1,2,3,4},2,2)){float[]result=new float[2];prepared.multiply(MatrixTranspose.NONE,1,new float[]{1,1},1,0,result);assertArrayEquals(new float[]{3,7},result,2e-5f);}assertTrue(backend.capabilities().preparedDenseMatrices());assertTrue(backend.capabilities().batchedLinearAlgebra());}finally{backend.close();}}
	@Test public void preparedSparseFactorsRemainOnCudaDevice(){CudaComputeBackend backend=new CudaComputeBackend();Assume.assumeTrue(backend.available());try{
		CsrMatrix matrix=new CsrMatrix(2,2,new double[]{4,1,3},new int[]{1,1,2},new int[]{1,2,4});
		try(jdistlib.accelerator.PreparedSparseCholesky factor=backend.prepareDcsrpotrf(matrix,MatrixTriangle.LOWER)){
			assertArrayEquals(new double[]{1,2},factor.solve(new double[]{6,7}),2e-12);assertEquals(Math.log(11),factor.logDeterminant(),2e-12);
			boolean rejected=false;try{factor.refactor(new CsrMatrix(2,2,new double[]{1,2,1},new int[]{1,1,2},new int[]{1,2,4}));}catch(IllegalArgumentException expected){rejected=true;}assertTrue(rejected);assertArrayEquals(new double[]{1,2},factor.solve(new double[]{6,7}),2e-12);
			factor.refactor(new CsrMatrix(2,2,new double[]{5,1,4},new int[]{1,1,2},new int[]{1,2,4}));assertArrayEquals(new double[]{1,2},factor.solve(new double[]{7,9}),2e-12);}
		CsrMatrix fill=new CsrMatrix(3,3,new double[]{4,1,3,1,3},new int[]{1,1,2,1,3},new int[]{1,2,4,6});
		try(jdistlib.accelerator.PreparedSparseCholesky factor=backend.prepareDcsrpotrf(fill,MatrixTriangle.LOWER,jdistlib.accelerator.SparseOrdering.NATURAL)){assertArrayEquals(new double[]{1,4,2,5,3,6},factor.solve(new double[]{9,27,7,19,10,22},2),3e-12);assertEquals(6,factor.factorNonzeroCount());}
		FloatCsrMatrix floats=new FloatCsrMatrix(2,2,new float[]{4,1,3},new int[]{1,1,2},new int[]{1,2,4});
		try(jdistlib.accelerator.PreparedFloatSparseCholesky factor=backend.prepareScsrpotrf(floats,MatrixTriangle.LOWER)){assertArrayEquals(new float[]{1,2},factor.solve(new float[]{6,7}),3e-5f);}
		assertTrue(backend.capabilities().nativeSparseFactorizations());
	}finally{backend.close();}}
	@Test public void decompositionsPreserveExtremeGlobalScale() {
		CudaComputeBackend backend=new CudaComputeBackend();Assume.assumeTrue(backend.available());
		try {
			for(double scale:new double[]{1e-200,1e200}) {
				double[] values=backend.dsyev(new double[]{2*scale,scale,scale,2*scale},2).eigenvalues();
				assertEquals(1,values[0]/scale,2e-11);assertEquals(3,values[1]/scale,2e-11);
				double[] singular=backend.dgesvd(new double[]{scale,2*scale,3*scale,4*scale,5*scale,6*scale},3,2).singularValues();
				assertEquals(9.525518091565107,singular[0]/scale,2e-11);assertEquals(.5143005806586443,singular[1]/scale,2e-11);
			}
			for(float scale:new float[]{1e-25f,1e25f}) {
				float[] values=backend.ssyev(new float[]{2*scale,scale,scale,2*scale},2).eigenvalues();
				assertEquals(1,values[0]/scale,2e-5);assertEquals(3,values[1]/scale,2e-5);
				float[] singular=backend.sgesvd(new float[]{scale,2*scale,3*scale,4*scale,5*scale,6*scale},3,2).singularValues();
				assertEquals(9.525518091565107,singular[0]/scale,2e-5);assertEquals(.5143005806586443,singular[1]/scale,2e-5);
			}
		} finally {backend.close();}
	}
	@Test public void zeroMatrixProductCoefficientsIgnoreNaNOperands() {
		CudaComputeBackend backend=new CudaComputeBackend();Assume.assumeTrue(backend.available());
		try {
			double[] out={Double.NaN,Double.POSITIVE_INFINITY};
			backend.dgemv(MatrixTranspose.NONE,2,2,1,new double[]{1,2,3,4},new double[]{1,2},0,out);
			assertArrayEquals(new double[]{5,11},out,1e-12);
			backend.dgemv(MatrixTranspose.NONE,2,2,0,new double[]{Double.NaN,2,3,4},new double[]{1,2},2,out);
			assertArrayEquals(new double[]{10,22},out,1e-12);
			double[] product={Double.NaN};
			backend.dgemm(MatrixTranspose.NONE,MatrixTranspose.NONE,1,1,1,1,new double[]{2},new double[]{3},0,product);
			assertEquals(6,product[0],1e-12);
			float[] single={Float.NaN};
			backend.sgemm(MatrixTranspose.NONE,MatrixTranspose.NONE,1,1,1,1,new float[]{2},new float[]{3},0,single);
			assertEquals(6,single[0],1e-5);
		} finally {backend.close();}
	}
}
