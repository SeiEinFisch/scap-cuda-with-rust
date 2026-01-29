#include <stdio.h>

#define CUDA_CHECK(err) {if (err != cudaSuccess){printf("%s in %s at line %d \n", cudaGetErrorString(err), __FILE__, __LINE__);exit(EXIT_FAILURE);}}

// General matrix multiplication kernel
// A: N1 x N2, B: N2 x N3, C: N1 x N3
__global__ void mat_mul_kernel(float* A, float* B, float* C, int N1, int N2, int N3)
{
    // Working on C[i,j]
    int i = blockDim.y*blockIdx.y + threadIdx.y;  // row in C (0 to N1-1)
    int j = blockDim.x*blockIdx.x + threadIdx.x;  // col in C (0 to N3-1)

    // Parallel mat mul
    if (i < N1 && j < N3)
    {
        // Value at C[i,j]
        float value = 0;
        for (int k = 0; k < N2; k++)
        {
            value += A[i*N2+k] * B[k*N3+j];
        }

        // Assigning calculated value
        C[i*N3+j] = value;
    }
}

// BLAS-style kernel: C = alpha * (A * B) + beta * C
__global__ void mat_mul_kernel_blas(float* A, float* B, float* C, int N1, int N2, int N3, float alpha, float beta)
{
    // Working on C[i,j]
    int i = blockDim.y*blockIdx.y + threadIdx.y;  // row in C
    int j = blockDim.x*blockIdx.x + threadIdx.x;  // col in C

    // Parallel mat mul
    if (i < N1 && j < N3)
    {
        // Value at C[i,j]
        float value = 0;
        for (int k = 0; k < N2; k++)
        {
            value += A[i*N2+k] * B[k*N3+j];
        }

        // BLAS-style: C = alpha * (A*B) + beta * C
        C[i*N3+j] = alpha * value + beta * C[i*N3+j];
    }
}

// Kernel-only version - assumes memory is already allocated and transferred
void mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3)
{
    // Kernel execution
    dim3 dim_block(32, 32, 1);
    dim3 dim_grid(ceil(N3/32.0), ceil(N1/32.0), 1);  // (cols, rows)
    mat_mul_kernel<<<dim_grid, dim_block>>>(d_A, d_B, d_C, N1, N2, N3);
}

// BLAS kernel-only version - assumes memory is already allocated and transferred
void mat_mul_gpu_kernel_only_blas(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3, float alpha, float beta)
{
    // Kernel execution
    dim3 dim_block(32, 32, 1);
    dim3 dim_grid(ceil(N3/32.0), ceil(N1/32.0), 1);  // (cols, rows)
    mat_mul_kernel_blas<<<dim_grid, dim_block>>>(d_A, d_B, d_C, N1, N2, N3, alpha, beta);
}
