#include <stdio.h>
#include <stdlib.h>

// CUDA kernel function to add two vectors
// __global__ means this function runs on the GPU and is called from CPU code
__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) {
    // Calculate the unique thread ID for this thread
    // blockIdx.x: which block this thread belongs to (0 to blocksPerGrid-1)
    // blockDim.x: number of threads per block (256 in this case)
    // threadIdx.x: which thread within the block (0 to threadsPerBlock-1)
    // Example: if blockIdx.x=1, blockDim.x=256, threadIdx.x=10, then i = 1*256 + 10 = 266
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // Make sure we don't go out of bounds
    if (i < numElements) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    // Define the number of elements in our vectors
    int numElements = 50000;
    // Calculate the memory size needed (number of elements × size of one float)
    size_t size = numElements * sizeof(float);
    
    printf("Vector addition of %d elements\n", numElements);
    
    // === HOST MEMORY ALLOCATION ===
    // Allocate memory on the CPU (host) for input and output vectors
    // h_ prefix indicates host memory
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);
    
    // Initialize host arrays with random data
    for (int i = 0; i < numElements; ++i) {
        h_A[i] = rand() / (float)RAND_MAX;
        h_B[i] = rand() / (float)RAND_MAX;
    }
    
    // === DEVICE MEMORY ALLOCATION ===
    // Allocate memory on the GPU (device)
    // d_ prefix indicates device memory
    // cudaMalloc returns void**, so we cast the address of the pointer
    float *d_A = NULL;
    float *d_B = NULL;
    float *d_C = NULL;
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_B, size);
    cudaMalloc((void **)&d_C, size);
    
    // === HOST TO DEVICE DATA TRANSFER ===
    // Copy input data from host RAM to GPU memory
    // cudaMemcpyHostToDevice tells CUDA the direction of the copy
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    
    // === KERNEL CONFIGURATION & LAUNCH ===
    // Configure how many threads and blocks to use
    int threadsPerBlock = 256;  // 256 threads per block (good for most GPUs)
    // Calculate how many blocks we need to cover all elements
    // Formula: ceil(numElements / threadsPerBlock)
    // The +threadsPerBlock-1 trick performs ceiling division
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock);
    
    // Launch the kernel with <<< blocks, threads_per_block >>> syntax
    // This is asynchronous - it returns immediately without waiting for GPU to finish
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);
    
    // Check for errors in kernel launch
    // This catches problems like invalid kernel configuration or out of memory
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch kernel: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    
    // === DEVICE TO HOST DATA TRANSFER ===
    // Copy result from GPU memory back to host RAM
    // This call synchronizes (blocks) until the GPU finishes the kernel
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    
    // === VERIFICATION ===
    // Verify the result by checking if A[i] + B[i] ≈ C[i]
    for (int i = 0; i < numElements; ++i) {
        if (fabs(h_A[i] + h_B[i] - h_C[i]) > 1e-5) {
            fprintf(stderr, "Result verification failed at element %d!\n", i);
            exit(EXIT_FAILURE);
        }
    }
    printf("Test PASSED\n");
    
    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    // Free host memory
    free(h_A);
    free(h_B);
    free(h_C);
    
    printf("Done\n");
    return 0;
} 