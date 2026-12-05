#include <stdio.h>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "./cuda_kernel.cuh"

constexpr int PIVOT_THREADS = 256;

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

void cuda_init() {

	check(cudaFree(0), "CUDA init");
}

void get_gpu_info(char* name, int size, int* major, int* minor, int* sm, double* memory_gb) {

	cudaDeviceProp prop;
	check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");

	strncpy_s(name, size, prop.name, _TRUNCATE);
	*major = prop.major;
	*minor = prop.minor;
	*sm = prop.multiProcessorCount;
	*memory_gb = prop.totalGlobalMem / 1073741824.0;
}
