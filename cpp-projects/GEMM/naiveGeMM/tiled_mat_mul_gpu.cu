#include <stdio.h>
#include <assert.h>

#define TILE_WIDTH 32

#define CUDA_CHECK(err) {if (err != cudaSuccess){printf("%s in %s at line %d \n", cudaGetErrorString(err), __FILE__, __LINE__);exit(EXIT_FAILURE);}}

// Tiled matrix multiplication kernel for arbitrary sizes
// A: N1 x N2, B: N2 x N3, C: N1 x N3
__global__ void tiled_mat_mul_kernel(float* A, float* B, float* C, int N1, int N2, int N3)
{
    // Ensure that TILE_WIDTH = BLOCK_SIZE
    assert(TILE_WIDTH == blockDim.x);
    assert(TILE_WIDTH == blockDim.y);
    
    // Details regarding this thread
    int by = blockIdx.y;
    int bx = blockIdx.x; 

    int ty = threadIdx.y;
    int tx = threadIdx.x; 

    // Working on C[i,j]
    int i = TILE_WIDTH*by + ty;  // row in C (0 to N1-1)
    int j = TILE_WIDTH*bx + tx;  // col in C (0 to N3-1)

    // Allocating shared memory
    __shared__ float sh_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float sh_B[TILE_WIDTH][TILE_WIDTH];

    // Parallel mat mul
    float value = 0;
    for (int phase = 0; phase < ceil((float)N2/TILE_WIDTH); phase++)
    {
        // Load Tiles into shared memory
        // A tile: row i, col phase*TILE_WIDTH+tx
        if ((i < N1) && ((phase*TILE_WIDTH+tx) < N2))
          sh_A[ty][tx] = A[(i)*N2 + phase*TILE_WIDTH+tx];
        else
          sh_A[ty][tx] = 0.0f;

        // B tile: row phase*TILE_WIDTH+ty, col j
        if (((phase*TILE_WIDTH + ty) < N2) && (j < N3))
          sh_B[ty][tx] = B[(phase*TILE_WIDTH + ty)*N3+j];
        else
          sh_B[ty][tx] = 0.0f;
        __syncthreads();

        // Dot product
        for (int k = 0; k < TILE_WIDTH; k++)
            value += sh_A[ty][k] * sh_B[k][tx];
        __syncthreads();
    }
    // Assigning calculated value
    if ((i < N1) && (j < N3))
      C[i*N3+j] = value;
}

// BLAS-style kernel: C = alpha * (A * B) + beta * C
__global__ void tiled_mat_mul_kernel_blas(float* A, float* B, float* C, int N1, int N2, int N3, float alpha, float beta)
{
    // Ensure that TILE_WIDTH = BLOCK_SIZE
    assert(TILE_WIDTH == blockDim.x);
    assert(TILE_WIDTH == blockDim.y);
    
    // Details regarding this thread
    int by = blockIdx.y;
    int bx = blockIdx.x; 

    int ty = threadIdx.y;
    int tx = threadIdx.x; 

    // Working on C[i,j]
    int i = TILE_WIDTH*by + ty;  // row in C
    int j = TILE_WIDTH*bx + tx;  // col in C

    // Allocating shared memory
    __shared__ float sh_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float sh_B[TILE_WIDTH][TILE_WIDTH];

    // Parallel mat mul
    float value = 0;
    for (int phase = 0; phase < ceil((float)N2/TILE_WIDTH); phase++)
    {
        // Load Tiles into shared memory
        if ((i < N1) && ((phase*TILE_WIDTH+tx) < N2))
          sh_A[ty][tx] = A[(i)*N2 + phase*TILE_WIDTH+tx];
        else
          sh_A[ty][tx] = 0.0f;

        if (((phase*TILE_WIDTH + ty) < N2) && (j < N3))
          sh_B[ty][tx] = B[(phase*TILE_WIDTH + ty)*N3+j];
        else
          sh_B[ty][tx] = 0.0f;
        __syncthreads();

        // Dot product
        for (int k = 0; k < TILE_WIDTH; k++)
            value += sh_A[ty][k] * sh_B[k][tx];
        __syncthreads();
    }
    // BLAS-style: C = alpha * (A*B) + beta * C
    if ((i < N1) && (j < N3))
      C[i*N3+j] = alpha * value + beta * C[i*N3+j];
}

// Kernel-only version - assumes memory is already allocated and transferred
void tiled_mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3)
{
    // Kernel execution
    dim3 dim_block(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 dim_grid(ceil(N3/(float)(TILE_WIDTH)), ceil(N1/(float)(TILE_WIDTH)), 1);  // (cols, rows)
    tiled_mat_mul_kernel<<<dim_grid, dim_block>>>(d_A, d_B, d_C, N1, N2, N3);
}

// BLAS kernel-only version - assumes memory is already allocated and transferred
void tiled_mat_mul_gpu_kernel_only_blas(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3, float alpha, float beta)
{
    // Kernel execution
    dim3 dim_block(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 dim_grid(ceil(N3/(float)(TILE_WIDTH)), ceil(N1/(float)(TILE_WIDTH)), 1);  // (cols, rows)
    tiled_mat_mul_kernel_blas<<<dim_grid, dim_block>>>(d_A, d_B, d_C, N1, N2, N3, alpha, beta);
}
