#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(err) {if (err != cudaSuccess){printf("%s in %s at line %d \n", cudaGetErrorString(err), __FILE__, __LINE__);exit(EXIT_FAILURE);}}

//Cuda kernel function to perform matrix multiplication
__global__ void matrixMulKernel(const float *A, const float *B, float *C, int N) {
    // Calculate the row index of the C element and A
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    // Calculate the column index of C and B
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    //check bounds
    if (row < N && col < N) {
        //Value at C[row][col]
        float value = 0;
        // Looop over elements of the two vectors
        for (int k = 0; k < N; ++k) {
            //Multiply and add
            value += A[row * N + k] * B[k * N + col];
        }
        // Store the result in C
        C[row * N + col] = value;
    }
}

void sq_mat_mul_gpu(float* A, float* B, float* C, int N)
{
    // Device array pointers
    float* d_A;
    float* d_B;
    float* d_C;

    // Device memory allocation
    cudaError_t err_A = cudaMalloc((void**) &d_A, N*N*sizeof(float));
    CUDA_CHECK(err_A);

    cudaError_t err_B = cudaMalloc((void**) &d_B, N*N*sizeof(float));
    CUDA_CHECK(err_B);

    cudaError_t err_C = cudaMalloc((void**) &d_C, N*N*sizeof(float));
    CUDA_CHECK(err_C);

    // Copying A and B to device memory
    cudaError_t err_A_ = cudaMemcpy(d_A, A, N*N*sizeof(float), cudaMemcpyHostToDevice);
    CUDA_CHECK(err_A_);

    cudaError_t err_B_ = cudaMemcpy(d_B, B, N*N*sizeof(float), cudaMemcpyHostToDevice);
    CUDA_CHECK(err_B_);

    // Kernel execution
    dim3 dim_block(32, 32, 1);
    dim3 dim_grid(ceil(N/32.0), ceil(N/32.0), 1);
    matrixMulKernel<<<dim_grid, dim_block>>>(d_A, d_B, d_C, N);

    // Copy back results
    cudaError_t err_C_ = cudaMemcpy(C, d_C, N*N*sizeof(float), cudaMemcpyDeviceToHost);
    CUDA_CHECK(err_C_);

    // Free memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}