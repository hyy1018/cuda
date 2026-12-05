#pragma once

////// cuda

void cuda_init();
void get_gpu_info(char* name, int size, int* major, int* minor, int* sm, double* memory_gb);
double gaussian_cuda(double* A, double* x, int n, int version, int bs, double* kernel_time);
