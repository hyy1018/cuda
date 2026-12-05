#include <iostream>
#include <stdio.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <random>
#include <chrono>
#include <algorithm>
#include "./cuda_kernel.cuh"

constexpr int NUM_RUNS = 3;
constexpr int SCALABILITY_N = 2048;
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

void forward_elimination(double* A, int n) {

	int m = n + 1;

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
}

void back_substitution(double* A, double* x, int n) {

	int m = n + 1;

	for (int k = n - 1; k >= 0; k--) {
		x[k] = A[k * m + n] / A[k * m + k];
		for (int i = 0; i < k; i++) {
			A[i * m + n] -= A[i * m + k] * x[k];
		}
	}
}

double gaussian_serial(double* A, double* x, int n) {

	double time = wall_time();

	forward_elimination(A, n);
	back_substitution(A, x, n);

	time = wall_time() - time;
	return time;
}

////// main

constexpr int LINE_WIDTH = 112;
constexpr int DEMO_N = 4;
constexpr double TOLERANCE = 1e-6;

const char* version_names[] = { "CUDA row per thread", "CUDA 2D grid", "CUDA 2D shared mem" };
int num_versions = 3;

FILE* csv = nullptr;
char gpu_name[256];
int gpu_major, gpu_minor, gpu_sm;
double gpu_memory;

struct Summary {
	int total_checks;
	int passed_checks;
	double best_size_speedup;
	const char* best_size_version;
	int best_size_n;
	double best_scal_speedup;
	const char* best_scal_version;
	int best_scal_block;
};

void print_line(char c) {

	for (int i = 0; i < LINE_WIDTH; i++) putchar(c);
	putchar('\n');
}

void print_center(const char* text) {

	int pad = (LINE_WIDTH - (int)strlen(text)) / 2;
	if (pad < 0) pad = 0;
	printf("%*s%s\n", pad, "", text);
}

void print_title(const char* text) {

	printf("\n");
	print_line('=');
	print_center(text);
	print_line('=');
}

void print_subtitle(const char* text) {

	printf("\n %s\n", text);
	print_line('-');
}

void print_progress(const char* text) {

	printf(" Running %-40s\r", text);
	fflush(stdout);
}

const char* pass_fail(double error) {
	return error < TOLERANCE ? "PASS" : "FAIL";
}

void record_check(Summary& sum, double error) {

	sum.total_checks++;
	if (error < TOLERANCE) sum.passed_checks++;
}

void print_equations(double* A, int n) {

	int m = n + 1;

	for (int i = 0; i < n; i++) {
		printf("   ");
		for (int j = 0; j < n; j++) {
			double v = A[i * m + j];
			if (j == 0) printf("%8.3f x%d", v, j + 1);
			else printf("  %c %7.3f x%d", v < 0 ? '-' : '+', fabs(v), j + 1);
		}
		printf("  = %9.3f\n", A[i * m + n]);
	}
}

void print_matrix(double* A, int n) {

	int m = n + 1;

	for (int i = 0; i < n; i++) {
		printf("   [");
		for (int j = 0; j < n; j++) {
			double v = A[i * m + j];
			printf(" %9.3f", fabs(v) < 1e-12 ? 0.0 : v);
		}
		printf("   | %10.3f ]\n", A[i * m + n]);
	}
}

void print_solution(const char* name, double* x, double* x_true, int n, bool show_check) {

	printf("   %-24s x = [", name);
	for (int i = 0; i < n; i++) printf(" %10.6f", x[i]);
	printf(" ]");
	if (show_check) printf("   %s", pass_fail(max_difference(x, x_true, n)));
	printf("\n");
}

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

void block_label(char* buffer, size_t size, int v, int bs) {

	if (v == 0) sprintf_s(buffer, size, "%d", bs * bs);
	else sprintf_s(buffer, size, "%dx%d", bs, bs);
}

void warm_up() {

	int n = DEMO_N;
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

void run_demo(Summary& sum) {

	int n = DEMO_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = new double[elems];
	double* A = new double[elems];
	double* x_true = new double[n];
	double* x_serial = new double[n];
	double* x_gpu = new double[n];
	double kt;

	generate_system(A_orig, x_true, n);

	print_title("PART 1 : SMALL EXAMPLE (4 x 4 SYSTEM OF LINEAR EQUATIONS)");

	printf("\n Solve the following system of linear equations:\n\n");
	print_equations(A_orig, n);

	print_subtitle("Augmented matrix [ A | b ]");
	print_matrix(A_orig, n);

	memcpy(A, A_orig, elems * sizeof(double));
	forward_elimination(A, n);

	print_subtitle("After forward elimination with partial pivoting (upper triangular matrix)");
	print_matrix(A, n);

	back_substitution(A, x_serial, n);

	print_subtitle("Solution after back substitution");
	print_solution("Exact solution", x_true, x_true, n, false);
	print_solution("Sequential", x_serial, x_true, n, true);
	record_check(sum, max_difference(x_serial, x_true, n));

	for (int v = 0; v < num_versions; v++) {
		gaussian_cuda(A_orig, x_gpu, n, v, DEFAULT_BLOCK, &kt);
		print_solution(version_names[v], x_gpu, x_true, n, true);
		record_check(sum, max_difference(x_gpu, x_true, n));
	}

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x_serial;
	delete[] x_gpu;
}

void run_size_test(Summary& sum) {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

	char title[128];
	sprintf_s(title, "PART 2 : PERFORMANCE TEST - DIFFERENT MATRIX SIZES (BLOCK %d x %d)", DEFAULT_BLOCK, DEFAULT_BLOCK);
	print_title(title);

	for (int s = 0; s < num_sizes; s++) {

		int n = matrix_sizes[s];
		size_t elems = (size_t)n * (n + 1);

		double* A_orig = new double[elems];
		double* A = new double[elems];
		double* x_true = new double[n];
		double* x_serial = new double[n];
		double* x_gpu = new double[n];

		generate_system(A_orig, x_true, n);

		char subtitle[64];
		sprintf_s(subtitle, "Matrix size : %d x %d", n, n);
		print_subtitle(subtitle);
		printf(" %-22s %7s %11s %11s %12s %9s %11s %11s %7s\n",
			"Version", "Block", "Total (s)", "Kernel (s)", "Transfer (s)", "Speedup", "Max error", "Residual", "Check");
		print_line('-');

		print_progress("Sequential ...");
		double ts = run_serial(A_orig, A, x_serial, n);
		double err = max_difference(x_serial, x_true, n);
		double res = residual(A_orig, x_serial, n);

		printf(" %-22s %7s %11.6f %11s %12s %9s %11.3e %11.3e %7s\n",
			"Sequential", "-", ts, "-", "-", "1.000", err, res, pass_fail(err));
		record_check(sum, err);

		if (csv) fprintf(csv, "size,%d,Sequential,0,%f,%f,0,1,%e,%e\n", n, ts, ts, err, res);

		for (int v = 0; v < num_versions; v++) {

			char progress[64];
			sprintf_s(progress, "%s ...", version_names[v]);
			print_progress(progress);

			double kernel_t;
			double tp = run_cuda(v, A_orig, x_gpu, n, DEFAULT_BLOCK, &kernel_t);
			double S = ts / tp;
			double diff = max_difference(x_serial, x_gpu, n);
			res = residual(A_orig, x_gpu, n);

			char block_str[16];
			block_label(block_str, sizeof(block_str), v, DEFAULT_BLOCK);

			printf(" %-22s %7s %11.6f %11.6f %12.6f %9.3f %11.3e %11.3e %7s\n",
				version_names[v], block_str, tp, kernel_t, tp - kernel_t, S, diff, res, pass_fail(diff));
			record_check(sum, diff);

			if (S > sum.best_size_speedup) {
				sum.best_size_speedup = S;
				sum.best_size_version = version_names[v];
				sum.best_size_n = n;
			}

			if (csv) fprintf(csv, "size,%d,%s,%d,%f,%f,%f,%f,%e,%e\n",
				n, version_names[v], DEFAULT_BLOCK * DEFAULT_BLOCK, tp, kernel_t, tp - kernel_t, S, diff, res);
		}

		delete[] A_orig;
		delete[] A;
		delete[] x_true;
		delete[] x_serial;
		delete[] x_gpu;
	}

	printf("\n Total = kernel + CPU <-> GPU transfer. Max error : Sequential vs exact solution, CUDA versions vs Sequential.\n");
}

void run_scalability_test(Summary& sum) {

	int num_blocks = sizeof(block_sizes) / sizeof(block_sizes[0]);
	int n = SCALABILITY_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = new double[elems];
	double* A = new double[elems];
	double* x_true = new double[n];
	double* x_serial = new double[n];
	double* x_gpu = new double[n];

	generate_system(A_orig, x_true, n);

	char title[128];
	sprintf_s(title, "PART 3 : SCALABILITY TEST - DIFFERENT THREADS PER BLOCK (n = %d)", n);
	print_title(title);

	print_progress("Sequential ...");
	double ts = run_serial(A_orig, A, x_serial, n);
	printf(" Sequential time (baseline) : %.6f s%40s\n", ts, "");

	for (int v = 0; v < num_versions; v++) {

		char subtitle[64];
		sprintf_s(subtitle, "Version : %s", version_names[v]);
		print_subtitle(subtitle);
		printf(" %-22s %7s %9s %11s %11s %9s %11s %7s\n",
			"Version", "Block", "Threads", "Total (s)", "Kernel (s)", "Speedup", "Max error", "Check");
		print_line('-');

		for (int b = 0; b < num_blocks; b++) {

			int bs = block_sizes[b];
			char block_str[16];
			block_label(block_str, sizeof(block_str), v, bs);

			char progress[64];
			sprintf_s(progress, "%s with block %s ...", version_names[v], block_str);
			print_progress(progress);

			double kernel_t;
			double tp = run_cuda(v, A_orig, x_gpu, n, bs, &kernel_t);
			double S = ts / tp;
			double diff = max_difference(x_serial, x_gpu, n);

			printf(" %-22s %7s %9d %11.6f %11.6f %9.3f %11.3e %7s\n",
				version_names[v], block_str, bs * bs, tp, kernel_t, S, diff, pass_fail(diff));
			record_check(sum, diff);

			if (S > sum.best_scal_speedup) {
				sum.best_scal_speedup = S;
				sum.best_scal_version = version_names[v];
				sum.best_scal_block = bs;
			}

			if (csv) fprintf(csv, "block,%d,%s,%d,%f,%f,%f,%f,%e,%e\n",
				n, version_names[v], bs * bs, tp, kernel_t, tp - kernel_t, S, diff, residual(A_orig, x_gpu, n));
		}
	}

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x_serial;
	delete[] x_gpu;
}

void print_summary(Summary& sum, double total_time) {

	print_title("SUMMARY");

	printf("\n   %-32s : %.3fx  (%s, n = %d, block %d x %d)\n",
		"Highest speedup (Part 2)", sum.best_size_speedup, sum.best_size_version, sum.best_size_n, DEFAULT_BLOCK, DEFAULT_BLOCK);
	printf("   %-32s : %d x %d = %d threads  (%s, n = %d, speedup %.3fx)\n",
		"Best block size (Part 3)", sum.best_scal_block, sum.best_scal_block, sum.best_scal_block * sum.best_scal_block,
		sum.best_scal_version, SCALABILITY_N, sum.best_scal_speedup);
	printf("   %-32s : %s  (%d / %d results correct)\n",
		"Verification", sum.passed_checks == sum.total_checks ? "ALL PASS" : "SOME FAILED",
		sum.passed_checks, sum.total_checks);
	printf("   %-32s : results_cuda.csv\n", "Results saved to");
	printf("   %-32s : %.1f s\n", "Total running time", total_time);

	print_title("COMPUTATION COMPLETED");
}

void run_gaussian_cuda() {

	Summary sum = { 0, 0, 0.0, "-", 0, 0.0, "-", 0 };
	double start = wall_time();

	fopen_s(&csv, "results_cuda.csv", "w");
	if (csv) fprintf(csv, "test,n,version,block,total_time,kernel_time,transfer_time,speedup,max_error,residual\n");

	warm_up();
	run_demo(sum);
	run_size_test(sum);
	run_scalability_test(sum);

	if (csv) {
		fclose(csv);
		csv = nullptr;
	}

	print_summary(sum, wall_time() - start);
}

void print_banner() {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

	printf("\n");
	print_line('=');
	print_center("GAUSSIAN ELIMINATION SYSTEM");
	print_center("Sequential vs CUDA  |  Gaussian Elimination with Partial Pivoting");
	print_line('=');

	printf(" System information\n");
	printf("   %-22s : %s\n", "GPU", gpu_name);
	printf("   %-22s : %d.%d\n", "Compute capability", gpu_major, gpu_minor);
	printf("   %-22s : %d\n", "Multiprocessors (SM)", gpu_sm);
	printf("   %-22s : %.1f GB\n", "GPU memory", gpu_memory);
	printf("   %-22s :", "Matrix sizes");
	for (int s = 0; s < num_sizes; s++) printf(" %d", matrix_sizes[s]);
	printf("\n");
	printf("   %-22s : %d (average time is reported)\n", "Runs per result", NUM_RUNS);
	print_line('=');
}

int show_menu() {

	int choice = 0;

	printf("\n");
	print_line('-');
	print_center("MAIN MENU");
	print_line('-');
	printf("   [1] START GAUSSIAN WITH CUDA\n");
	printf("   [2] END\n");
	print_line('-');
	printf(" Enter your choice: ");
	fflush(stdout);

	int result = scanf_s("%d", &choice);

	if (result == EOF) {
		return 2;
	}
	if (result != 1) {
		int c;
		while ((c = getchar()) != '\n' && c != EOF);
		return 0;
	}
	return choice;
}

int main() {

	int choice = 0;

	get_gpu_info(gpu_name, sizeof(gpu_name), &gpu_major, &gpu_minor, &gpu_sm, &gpu_memory);
	cuda_init();

	print_banner();

	do {
		choice = show_menu();

		if (choice == 1) {
			run_gaussian_cuda();
		}
		else if (choice == 2) {
			print_title("PROGRAM ENDED");
		}
		else {
			printf(" Invalid choice, please enter 1 or 2.\n");
		}

	} while (choice != 2);

	return 0;
}
