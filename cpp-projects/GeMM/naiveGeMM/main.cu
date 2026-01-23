#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cublas_v2.h>

#define MAX_NUM 10 
#define MIN_NUM -10 
#define USECPMSEC 1000ULL
#define NUM_RUNS 20
#define CUBLAS_CHECK(err) {if (err != CUBLAS_STATUS_SUCCESS){printf("cuBLAS error: %d\n", err);exit(EXIT_FAILURE);}}

extern "C" {
    void sq_mat_mul_cpu(float* A, float* B, float* C, int N);
    unsigned long long myCPUTimer();
}

void sq_mat_mul_gpu(float* A, float* B, float* C, int N);
void sq_mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N);
void unco_sq_mat_mul_gpu(float* A, float* B, float* C, int N);
void unco_sq_mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N);
void tiled_sq_mat_mul_gpu(float* A, float* B, float* C, int N);
void tiled_sq_mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N);

int main(int argc, char const *argv[])
{
    cudaFree(0); // create context for warm up
    
    // Initialize cuBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);

    // Open CSV file for results
    FILE* csv_file = fopen("../results/cpp_naive_gemm_results.csv", "w");
    if (!csv_file) {
        fprintf(stderr, "Failed to open gemm_results.csv for writing\n");
        return 1;
    }
    fprintf(csv_file, "Method,Size,Time_ms\n");

    // Loop over different matrix sizes: 32x32, 64x64, ..., 8192x8192
    srand(42); // Seed for reproducibility
    for (int N = 32; N <= 8192; N *= 2)
    {
        // Generate NxN square matrices A and B
        float* A = (float*)malloc((size_t)N * N * sizeof(float));
        float* B = (float*)malloc((size_t)N * N * sizeof(float));
        if (!A || !B) {
            fprintf(stderr, "malloc failed for N=%d\n", N);
            free(A);
            free(B);
            return 1;
        }

        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                A[i*N+j] = (float)(rand() % (MAX_NUM - MIN_NUM + 1) + MIN_NUM);
                B[i*N+j] = (float)(rand() % (MAX_NUM - MIN_NUM + 1) + MIN_NUM);
            }
        }

        // // Matrix multiplication on a CPU
        // float* C_cpu = (float*)malloc((size_t)N * N * sizeof(float));
        // unsigned long long t1_cpu = myCPUTimer();
        // sq_mat_mul_cpu(A, B, C_cpu, N);
        // unsigned long long t2_cpu = myCPUTimer();
        // printf("CPU execution time (N: %d) : %llu microseconds \n", N, t2_cpu-t1_cpu);

        // Coalesced Matrix multiplication on a GPU
        float* C_gpu = (float*)malloc((size_t)N * N * sizeof(float));
        if (!C_gpu) {
            fprintf(stderr, "malloc failed for C_gpu at N=%d\n", N);
            free(A);
            free(B);
            return 1;
        }

        // Allocate GPU memory ONCE per matrix size
        float* d_A;
        float* d_B;
        float* d_C;
        cudaMalloc((void**) &d_A, N*N*sizeof(float));
        cudaMalloc((void**) &d_B, N*N*sizeof(float));
        cudaMalloc((void**) &d_C, N*N*sizeof(float));

        // Copy data to GPU ONCE
        cudaMemcpy(d_A, A, N*N*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B, N*N*sizeof(float), cudaMemcpyHostToDevice);

        // Create CUDA events for timing
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // Warm up
        for (int run = 0; run < 2; run++) {
            sq_mat_mul_gpu_kernel_only(d_A, d_B, d_C, N);
        }
        cudaDeviceSynchronize();

        // Time the kernel execution ONLY
        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            sq_mat_mul_gpu_kernel_only(d_A, d_B, d_C, N);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms = 0.0f;
        cudaEventElapsedTime(&elapsed_ms, start, stop);
        elapsed_ms /= NUM_RUNS;

        printf("Coalesced GPU execution time (N: %d): %.4f ms\n", N, elapsed_ms);
        fprintf(csv_file, "gemm_naive,%d,%.4f\n", N, elapsed_ms);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Copy results back (for verification if needed)
        cudaMemcpy(C_gpu, d_C, N*N*sizeof(float), cudaMemcpyDeviceToHost);

        // Free GPU memory
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);

        // ===== cuBLAS benchmark =====
        // Allocate GPU memory for cuBLAS
        float* d_A_cublas;
        float* d_B_cublas;
        float* d_C_cublas;
        cudaMalloc((void**) &d_A_cublas, N*N*sizeof(float));
        cudaMalloc((void**) &d_B_cublas, N*N*sizeof(float));
        cudaMalloc((void**) &d_C_cublas, N*N*sizeof(float));

        // Copy data to GPU
        cudaMemcpy(d_A_cublas, A, N*N*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_cublas, B, N*N*sizeof(float), cudaMemcpyHostToDevice);
        
        // Initialize C to zero on GPU
        cudaMemset(d_C_cublas, 0, N*N*sizeof(float));

        // Warm up
        float alpha = 1.0f, beta = 0.0f;
        for (int run = 0; run < 2; run++) {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                       N, N, N,
                       &alpha,
                       d_A_cublas, N,
                       d_B_cublas, N,
                       &beta,
                       d_C_cublas, N);
        }
        cudaDeviceSynchronize();

        // Time cuBLAS
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                       N, N, N,
                       &alpha,
                       d_A_cublas, N,
                       d_B_cublas, N,
                       &beta,
                       d_C_cublas, N);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms_cublas = 0.0f;
        cudaEventElapsedTime(&elapsed_ms_cublas, start, stop);
        elapsed_ms_cublas /= NUM_RUNS;

        printf("cuBLAS execution time (N: %d): %.4f ms\n", N, elapsed_ms_cublas);
        fprintf(csv_file, "cuBLAS,%d,%.4f\n", N, elapsed_ms_cublas);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Free cuBLAS GPU memory
        cudaFree(d_A_cublas);
        cudaFree(d_B_cublas);
        cudaFree(d_C_cublas);

        // ===== Uncoalesced Matrix multiplication on a GPU =====
        float* d_A_unco;
        float* d_B_unco;
        float* d_C_unco;
        cudaMalloc((void**) &d_A_unco, N*N*sizeof(float));
        cudaMalloc((void**) &d_B_unco, N*N*sizeof(float));
        cudaMalloc((void**) &d_C_unco, N*N*sizeof(float));

        // Copy data to GPU
        cudaMemcpy(d_A_unco, A, N*N*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_unco, B, N*N*sizeof(float), cudaMemcpyHostToDevice);

        // Warm up
        for (int run = 0; run < 2; run++) {
            unco_sq_mat_mul_gpu_kernel_only(d_A_unco, d_B_unco, d_C_unco, N);
        }
        cudaDeviceSynchronize();

        // Time the uncoalesced kernel
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            unco_sq_mat_mul_gpu_kernel_only(d_A_unco, d_B_unco, d_C_unco, N);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms_unco = 0.0f;
        cudaEventElapsedTime(&elapsed_ms_unco, start, stop);
        elapsed_ms_unco /= NUM_RUNS;

        printf("Uncoalesced GPU execution time (N: %d): %.4f ms\n", N, elapsed_ms_unco);
        fprintf(csv_file, "gemm_uncoalesced,%d,%.4f\n", N, elapsed_ms_unco);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Free uncoalesced GPU memory
        cudaFree(d_A_unco);
        cudaFree(d_B_unco);
        cudaFree(d_C_unco);

        // ===== Tiled Matrix multiplication on a GPU =====
        float* d_A_tiled;
        float* d_B_tiled;
        float* d_C_tiled;
        cudaMalloc((void**) &d_A_tiled, N*N*sizeof(float));
        cudaMalloc((void**) &d_B_tiled, N*N*sizeof(float));
        cudaMalloc((void**) &d_C_tiled, N*N*sizeof(float));

        // Copy data to GPU
        cudaMemcpy(d_A_tiled, A, N*N*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_tiled, B, N*N*sizeof(float), cudaMemcpyHostToDevice);

        // Warm up
        for (int run = 0; run < 2; run++) {
            tiled_sq_mat_mul_gpu_kernel_only(d_A_tiled, d_B_tiled, d_C_tiled, N);
        }
        cudaDeviceSynchronize();

        // Time the tiled kernel
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            tiled_sq_mat_mul_gpu_kernel_only(d_A_tiled, d_B_tiled, d_C_tiled, N);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms_tiled = 0.0f;
        cudaEventElapsedTime(&elapsed_ms_tiled, start, stop);
        elapsed_ms_tiled /= NUM_RUNS;

        printf("Tiled GPU execution time (N: %d): %.4f ms\n", N, elapsed_ms_tiled);
        fprintf(csv_file, "gemm_tiled,%d,%.4f\n", N, elapsed_ms_tiled);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Free tiled GPU memory
        cudaFree(d_A_tiled);
        cudaFree(d_B_tiled);
        cudaFree(d_C_tiled);

        // Speedup
        // printf("\n");
        // printf("Speed-up using Coalesced GPU against CPU (N: %d): %.3f x  \n",
        //        N, (double)(t2_cpu-t1_cpu)/(t2_gpu-t1_gpu));
        // printf("Speed-up using Uncoalesced GPU against CPU (N: %d): %.3f x  \n",
        //        N, (double)(t2_cpu-t1_cpu)/(unco_t2_gpu-unco_t1_gpu));
        // printf("Speed-up using Coalesced GPU against Uncoalesced GPU (N: %d): %.3f x  \n",
        //        N, (double)(unco_t2_gpu-unco_t1_gpu)/(t2_gpu-t1_gpu));
        //printf("\n");

        // Asserting Results
        /*
        printf("Asserting Results... \n");
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                // assert(fabs(C_cpu[i*N+j] - C_gpu[i*N+j]) < 0.00000001);
                assert(fabs(C_gpu[i*N+j] - unco_C_gpu[i*N+j]) < 0.00000001);
            }
        }
        printf("Asserting Passed! \n");
        */

        // Free memory
        free(A);
        free(B);
        // free(C_cpu);
        free(C_gpu);
    }

    // Cleanup cuBLAS
    cublasDestroy(handle);

    // Close CSV file
    fclose(csv_file);
    printf("Results saved to cpp_naive_gemm_results.csv\n");

    return 0;
}