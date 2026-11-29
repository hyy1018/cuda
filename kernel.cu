#include <iostream>
#include <stdio.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <random>
#include <chrono>
#include <algorithm>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

constexpr int NUM_RUNS = 3;
constexpr int SCALABILITY_N = 2048;
constexpr int PIVOT_THREADS = 256;
constexpr int DEFAULT_BLOCK = 16;

int matrix_sizes[] = { 256, 512, 1024, 2048, 4096 };
int block_sizes[] = { 8, 16, 32 };

double wall_time() {
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// sequential

void generate_system(double* A_orig, double* x_true, int n) {

	int m = n + 1;
	std::mt19937 gen(100);
	std::uniform_real_distribution<double> dist(-10.0, 10.0);

	for (int i = 0; i < n; i++) {
		x_true[i] = 1.0 + (i % 10);
	}

	for (int i = 0; i < n; i++) {
		double b = 0.0;
		for (int j = 0; j < n; j++) {
			A_orig[i * m + j] = dist(gen);
			b += A_orig[i * m + j] * x_true[j];
		}
		A_orig[i * m + n] = b;
	}
}

double residual(double* A_orig, double* x, int n) {

	int m = n + 1;
	double max_r = 0.0;

	for (int i = 0; i < n; i++) {
		double sum = 0.0;
		for (int j = 0; j < n; j++) {
			sum += A_orig[i * m + j] * x[j];
		}
		double r = fabs(sum - A_orig[i * m + n]);
		if (r > max_r) max_r = r;
	}
	return max_r;
}

double max_difference(double* x1, double* x2, int n) {

	double max_d = 0.0;

	for (int i = 0; i < n; i++) {
		double d = fabs(x1[i] - x2[i]);
		if (d > max_d) max_d = d;
	}
	return max_d;
}

void swap_rows(double* A, int m, int n, int k, int p) {

	double* row_k = &A[(size_t)k * m];
	double* row_p = &A[(size_t)p * m];

	for (int j = k; j <= n; j++) {
		double temp = row_k[j];
		row_k[j] = row_p[j];
		row_p[j] = temp;
	}
}

void eliminate_row(double* A, int m, int n, int k, int i) {

	double* row_i = &A[(size_t)i * m];
	const double* row_k = &A[(size_t)k * m];
	double factor = row_i[k] / row_k[k];

	for (int j = k; j <= n; j++) {
		row_i[j] -= factor * row_k[j];
	}
}

double gaussian_serial(double* A, double* x, int n) {

	int m = n + 1;
	double time = wall_time();

	for (int k = 0; k < n; k++) {

		int pivot_row = k;
		double max_val = fabs(A[k * m + k]);

		for (int i = k + 1; i < n; i++) {
			if (fabs(A[i * m + k]) > max_val) {
				max_val = fabs(A[i * m + k]);
				pivot_row = i;
			}
		}

		if (pivot_row != k) {
			swap_rows(A, m, n, k, pivot_row);
		}

		for (int i = k + 1; i < n; i++) {
			eliminate_row(A, m, n, k, i);
		}
	}

	for (int k = n - 1; k >= 0; k--) {
		x[k] = A[k * m + n] / A[k * m + k];
		for (int i = 0; i < k; i++) {
			A[i * m + n] -= A[i * m + k] * x[k];
		}
	}

	time = wall_time() - time;
	return time;
}

////// cuda

void check(cudaError_t err, const char* where) {

	if (err != cudaSuccess) {
		printf("CUDA error at %s: %s\n", where, cudaGetErrorString(err));
		exit(-1);
	}
}

__global__ void find_pivot_kernel(const double* A, int n, int k, int* pivot) {

	__shared__ double s_val[PIVOT_THREADS];
	__shared__ int s_idx[PIVOT_THREADS];

	int tid = threadIdx.x;
	int m = n + 1;

	double best = -1.0;
	int best_i = k;

	for (int i = k + tid; i < n; i += blockDim.x) {
		double v = fabs(A[(size_t)i * m + k]);
		if (v > best) {
			best = v;
			best_i = i;
		}
	}

	s_val[tid] = best;
	s_idx[tid] = best_i;
	__syncthreads();

	for (int s = blockDim.x / 2; s > 0; s >>= 1) {
		if (tid < s) {
			if (s_val[tid + s] > s_val[tid] ||
				(s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
				s_val[tid] = s_val[tid + s];
				s_idx[tid] = s_idx[tid + s];
			}
		}
		__syncthreads();
	}

	if (tid == 0) {
		*pivot = s_idx[0];
	}
}

__global__ void swap_rows_kernel(double* A, int n, int k, const int* pivot) {

	int m = n + 1;
	int p = *pivot;
	int j = k + blockIdx.x * blockDim.x + threadIdx.x;

	if (p != k && j <= n) {
		double temp = A[(size_t)k * m + j];
		A[(size_t)k * m + j] = A[(size_t)p * m + j];
		A[(size_t)p * m + j] = temp;
	}
}

__global__ void eliminate_row_kernel(double* A, int n, int k) {

	int m = n + 1;
	int i = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;

	if (i < n) {
		double factor = A[(size_t)i * m + k] / A[(size_t)k * m + k];
		for (int j = k + 1; j <= n; j++) {
			A[(size_t)i * m + j] -= factor * A[(size_t)k * m + j];
		}
	}
}

__global__ void eliminate_2d_kernel(double* A, int n, int k) {

	int m = n + 1;
	int i = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
	int j = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;

	if (i < n && j <= n) {
		double factor = A[(size_t)i * m + k] / A[(size_t)k * m + k];
		A[(size_t)i * m + j] -= factor * A[(size_t)k * m + j];
	}
}

__global__ void eliminate_shared_kernel(double* A, int n, int k) {

	extern __shared__ double s[];
	double* s_pivot = s;
	double* s_factor = s + blockDim.x;

	int m = n + 1;
	int tx = threadIdx.x;
	int ty = threadIdx.y;
	int i = k + 1 + blockIdx.y * blockDim.y + ty;
	int j = k + 1 + blockIdx.x * blockDim.x + tx;

	if (ty == 0) {
		s_pivot[tx] = (j <= n) ? A[(size_t)k * m + j] : 0.0;
	}
	if (tx == 0) {
		s_factor[ty] = (i < n) ? A[(size_t)i * m + k] / A[(size_t)k * m + k] : 0.0;
	}
	__syncthreads();

	if (i < n && j <= n) {
		A[(size_t)i * m + j] -= s_factor[ty] * s_pivot[tx];
	}
}

__global__ void back_substitution_kernel(double* A, double* x, int n, int k) {

	int m = n + 1;
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	double xk = A[(size_t)k * m + n] / A[(size_t)k * m + k];

	if (i == 0) {
		x[k] = xk;
	}
	if (i < k) {
		A[(size_t)i * m + n] -= A[(size_t)i * m + k] * xk;
	}
}

double gaussian_cuda(double* A, double* x, int n, int version, int bs, double* kernel_time) {

	int m = n + 1;
	size_t bytes = (size_t)n * m * sizeof(double);

	double* d_A;
	double* d_x;
	int* d_pivot;

	check(cudaMalloc(&d_A, bytes), "cudaMalloc A");
	check(cudaMalloc(&d_x, n * sizeof(double)), "cudaMalloc x");
	check(cudaMalloc(&d_pivot, sizeof(int)), "cudaMalloc pivot");

	cudaEvent_t start, copied_in, computed, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&copied_in);
	cudaEventCreate(&computed);
	cudaEventCreate(&stop);

	cudaEventRecord(start);
	check(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice), "copy A to GPU");
	cudaEventRecord(copied_in);

	for (int k = 0; k < n; k++) {

		find_pivot_kernel << <1, PIVOT_THREADS >> > (d_A, n, k, d_pivot);

		int swap_blocks = (n - k + 1 + 255) / 256;
		swap_rows_kernel << <swap_blocks, 256 >> > (d_A, n, k, d_pivot);

		int rows = n - k - 1;
		int cols = n - k;

		if (rows > 0) {
			if (version == 0) {
				int threads = bs * bs;
				eliminate_row_kernel << <(rows + threads - 1) / threads, threads >> > (d_A, n, k);
			}
			else {
				dim3 block(bs, bs);
				dim3 grid((cols + bs - 1) / bs, (rows + bs - 1) / bs);

				if (version == 1) {
					eliminate_2d_kernel << <grid, block >> > (d_A, n, k);
				}
				else {
					eliminate_shared_kernel << <grid, block, 2 * bs * sizeof(double) >> > (d_A, n, k);
				}
			}
		}
	}

	for (int k = n - 1; k >= 0; k--) {
		int blocks = std::max(1, (k + 255) / 256);
		back_substitution_kernel << <blocks, 256 >> > (d_A, d_x, n, k);
	}

	check(cudaGetLastError(), "kernel launch");
	cudaEventRecord(computed);

	check(cudaMemcpy(x, d_x, n * sizeof(double), cudaMemcpyDeviceToHost), "copy x to CPU");
	cudaEventRecord(stop);
	cudaEventSynchronize(stop);

	float total_ms = 0.0f, kernel_ms = 0.0f;
	cudaEventElapsedTime(&total_ms, start, stop);
	cudaEventElapsedTime(&kernel_ms, copied_in, computed);
	*kernel_time = kernel_ms / 1000.0;

	cudaEventDestroy(start);
	cudaEventDestroy(copied_in);
	cudaEventDestroy(computed);
	cudaEventDestroy(stop);
	cudaFree(d_A);
	cudaFree(d_x);
	cudaFree(d_pivot);

	return total_ms / 1000.0;
}

////// main

const char* version_names[] = { "CUDA row per thread", "CUDA 2D grid", "CUDA 2D shared mem" };
int num_versions = 3;

double run_serial(double* A_orig, double* A, double* x, int n) {

	size_t bytes = (size_t)n * (n + 1) * sizeof(double);
	double total = 0.0;

	for (int r = 0; r < NUM_RUNS; r++) {
		memcpy(A, A_orig, bytes);
		total += gaussian_serial(A, x, n);
	}
	return total / NUM_RUNS;
}

double run_cuda(int v, double* A_orig, double* x, int n, int bs, double* kernel_avg) {

	double total = 0.0, kernel_total = 0.0, kernel_time = 0.0;

	for (int r = 0; r < NUM_RUNS; r++) {
		total += gaussian_cuda(A_orig, x, n, v, bs, &kernel_time);
		kernel_total += kernel_time;
	}
	*kernel_avg = kernel_total / NUM_RUNS;
	return total / NUM_RUNS;
}

int main() {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);
	int num_blocks = sizeof(block_sizes) / sizeof(block_sizes[0]);

	cudaDeviceProp prop;
	check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
	check(cudaFree(0), "CUDA init");

	FILE* csv = nullptr;
	fopen_s(&csv, "results_cuda.csv", "w");
	if (csv) fprintf(csv, "test,n,version,block,total_time,kernel_time,transfer_time,speedup,max_diff_vs_serial,residual\n");

	printf("==========================================================================================\n");
	printf("  Gaussian Elimination with Partial Pivoting : Sequential vs CUDA\n");
	printf("  GPU = %s, compute %d.%d, %d SMs, %.1f GB memory\n",
		prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);
	printf("  Average of %d runs, GPU time includes CPU <-> GPU transfer\n", NUM_RUNS);
	printf("==========================================================================================\n");

	{
		int n = matrix_sizes[0];
		double* A_warm = new double[(size_t)n * (n + 1)];
		double* x_warm = new double[n];
		double* x_true = new double[n];
		double kt;
		generate_system(A_warm, x_true, n);
		for (int v = 0; v < num_versions; v++) {
			gaussian_cuda(A_warm, x_warm, n, v, DEFAULT_BLOCK, &kt);
		}
		delete[] A_warm;
		delete[] x_warm;
		delete[] x_true;
	}

	printf("\n[Test 1] Different matrix sizes, block = %d x %d\n", DEFAULT_BLOCK, DEFAULT_BLOCK);

	for (int s = 0; s < num_sizes; s++) {

		int n = matrix_sizes[s];
		size_t elems = (size_t)n * (n + 1);

		double* A_orig = new double[elems];
		double* A = new double[elems];
		double* x_true = new double[n];
		double* x_serial = new double[n];
		double* x_gpu = new double[n];

		generate_system(A_orig, x_true, n);
		double ts = run_serial(A_orig, A, x_serial, n);

		printf("\n------------------------------------------------------------------------------------------\n");
		printf(" n = %d\n", n);
		printf("------------------------------------------------------------------------------------------\n");
		printf(" %-22s %7s %12s %12s %12s %9s %14s %11s\n",
			"Version", "Block", "Total (s)", "Kernel (s)", "Transfer (s)", "Speedup", "Diff vs serial", "Residual");
		printf(" %-22s %7s %12.6f %12s %12s %9s %14s %11.3e\n",
			"Sequential", "-", ts, "-", "-", "1.000", "-", residual(A_orig, x_serial, n));
		printf("   (error vs exact solution = %.3e)\n", max_difference(x_serial, x_true, n));

		if (csv) fprintf(csv, "size,%d,Sequential,0,%f,%f,0,1,0,%e\n", n, ts, ts, residual(A_orig, x_serial, n));

		for (int v = 0; v < num_versions; v++) {

			double kernel_t;
			double tp = run_cuda(v, A_orig, x_gpu, n, DEFAULT_BLOCK, &kernel_t);
			double S = ts / tp;
			double diff = max_difference(x_serial, x_gpu, n);
			double res = residual(A_orig, x_gpu, n);
			char block_str[16];
			sprintf_s(block_str, "%dx%d", DEFAULT_BLOCK, DEFAULT_BLOCK);

			printf(" %-22s %7s %12.6f %12.6f %12.6f %9.3f %14.3e %11.3e\n",
				version_names[v], v == 0 ? "256" : block_str, tp, kernel_t, tp - kernel_t, S, diff, res);

			if (csv) fprintf(csv, "size,%d,%s,%d,%f,%f,%f,%f,%e,%e\n",
				n, version_names[v], DEFAULT_BLOCK * DEFAULT_BLOCK, tp, kernel_t, tp - kernel_t, S, diff, res);
		}

		delete[] A_orig;
		delete[] A;
		delete[] x_true;
		delete[] x_serial;
		delete[] x_gpu;
	}

	int n = SCALABILITY_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = new double[elems];
	double* A = new double[elems];
	double* x_true = new double[n];
	double* x_serial = new double[n];
	double* x_gpu = new double[n];

	generate_system(A_orig, x_true, n);
	double ts = run_serial(A_orig, A, x_serial, n);

	printf("\n\n[Test 2] Scalability: n = %d, different threads per block (sequential time = %.6f s)\n", n, ts);
	printf("------------------------------------------------------------------------------------------\n");
	printf(" %-22s %7s %9s %12s %12s %9s %14s\n",
		"Version", "Block", "Threads", "Total (s)", "Kernel (s)", "Speedup", "Diff vs serial");

	for (int v = 0; v < num_versions; v++) {
		for (int b = 0; b < num_blocks; b++) {

			int bs = block_sizes[b];
			double kernel_t;
			double tp = run_cuda(v, A_orig, x_gpu, n, bs, &kernel_t);
			double S = ts / tp;
			double diff = max_difference(x_serial, x_gpu, n);
			char block_str[16];

			if (v == 0) sprintf_s(block_str, "%d", bs * bs);
			else sprintf_s(block_str, "%dx%d", bs, bs);

			printf(" %-22s %7s %9d %12.6f %12.6f %9.3f %14.3e\n",
				version_names[v], block_str, bs * bs, tp, kernel_t, S, diff);

			if (csv) fprintf(csv, "block,%d,%s,%d,%f,%f,%f,%f,%e,%e\n",
				n, version_names[v], bs * bs, tp, kernel_t, tp - kernel_t, S, diff, residual(A_orig, x_gpu, n));
		}
		printf("\n");
	}

	if (csv) {
		fclose(csv);
		printf("Results saved to results_cuda.csv\n");
	}

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x_serial;
	delete[] x_gpu;

	return 0;
}
