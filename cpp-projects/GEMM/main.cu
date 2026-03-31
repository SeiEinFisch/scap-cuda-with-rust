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

size_t get_gpu_memory_usage() {
    size_t free_byte;
    size_t total_byte;
    cudaError_t cuda_status = cudaMemGetInfo(&free_byte, &total_byte);
    if (cudaSuccess != cuda_status){
        printf("Error: cudaMemGetInfo fails, %s \n", cudaGetErrorString(cuda_status));
        return 0;
    }
    return total_byte - free_byte;
}

void mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3);
void mat_mul_gpu_kernel_only_blas(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3, float alpha, float beta);
void unco_sq_mat_mul_gpu(float* A, float* B, float* C, int N);
void unco_sq_mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N);
void tiled_mat_mul_gpu_kernel_only(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3);
void tiled_mat_mul_gpu_kernel_only_blas(float* d_A, float* d_B, float* d_C, int N1, int N2, int N3, float alpha, float beta);

int main(int argc, char const *argv[])
{
    cudaFree(0); // create context for warm up
    
    // Initialize cuBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);

    // Open CSV file for results
    FILE* csv_file = fopen("../../results/cpp_naive_gemm_results.csv", "w");
    if (!csv_file) {
        fprintf(stderr, "Failed to open gemm_results.csv for writing\n");
        return 1;
    }
    fprintf(csv_file, "Method,Size,Time_ms,Memory_KB\n");

    // Loop over different matrix sizes: 32x32, 64x64, ..., 8192x8192
    // For arbitrary matrices: A is N1xN2, B is N2xN3, C is N1xN3
    srand(42); // Seed for reproducibility
    for (int N = 32; N <= 8192; N *= 2)
    {
        // For square matrices, N1=N2=N3=N
        // Change these to different values for non-square matrices
        int N1 = N;  // rows of A, rows of C
        int N2 = N;  // cols of A, rows of B
        int N3 = N;  // cols of B, cols of C

        // Generate matrices A (N1xN2) and B (N2xN3)
        float* A = (float*)malloc((size_t)N1 * N2 * sizeof(float));
        float* B = (float*)malloc((size_t)N2 * N3 * sizeof(float));
        if (!A || !B) {
            fprintf(stderr, "malloc failed for N=%d\n", N);
            free(A);
            free(B);
            return 1;
        }

        for (int i = 0; i < N1; i++)
        {
            for (int j = 0; j < N2; j++)
            {
                A[i*N2+j] = (float)(rand() % (MAX_NUM - MIN_NUM + 1) + MIN_NUM);
            }
        }
        for (int i = 0; i < N2; i++)
        {
            for (int j = 0; j < N3; j++)
            {
                B[i*N3+j] = (float)(rand() % (MAX_NUM - MIN_NUM + 1) + MIN_NUM);
            }
        }

        // // Matrix multiplication on a CPU
        // float* C_cpu = (float*)malloc((size_t)N * N * sizeof(float));
        // unsigned long long t1_cpu = myCPUTimer();
        // sq_mat_mul_cpu(A, B, C_cpu, N);
        // unsigned long long t2_cpu = myCPUTimer();
        // printf("CPU execution time (N: %d) : %llu microseconds \n", N, t2_cpu-t1_cpu);

        // Matrix multiplication on a GPU
        float* C_gpu = (float*)malloc((size_t)N1 * N3 * sizeof(float));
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
        cudaMalloc((void**) &d_A, N1*N2*sizeof(float));
        cudaMalloc((void**) &d_B, N2*N3*sizeof(float));
        cudaMalloc((void**) &d_C, N1*N3*sizeof(float));

        // Copy data to GPU ONCE
        cudaMemcpy(d_A, A, N1*N2*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B, N2*N3*sizeof(float), cudaMemcpyHostToDevice);

        // BLAS coefficients
        float alpha = 1.0f, beta = 0.0f;

        // Create CUDA events for timing
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // Standard Naive Kernel
        /*
        // Warm up
        for (int run = 0; run < 2; run++) {
            mat_mul_gpu_kernel_only(d_A, d_B, d_C, N1, N2, N3);
        }
        cudaDeviceSynchronize();

        // Time the kernel execution ONLY
        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            mat_mul_gpu_kernel_only(d_A, d_B, d_C, N1, N2, N3);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms = 0.0f;
        cudaEventElapsedTime(&elapsed_ms, start, stop);
        elapsed_ms /= NUM_RUNS;

        printf("GeMM GPU execution time (N1: %d, N2: %d, N3: %d): %.4f ms\n", N1, N2, N3, elapsed_ms);
        fprintf(csv_file, "gemm_naive,%d,%.4f\n", N, elapsed_ms);

        
        
        // Copy results back (for verification if needed)
        cudaMemcpy(C_gpu, d_C, N1*N3*sizeof(float), cudaMemcpyDeviceToHost);
        */
        // ===== BLAS-style naive benchmark =====
        // Reuse the same GPU memory
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        // Warm up
        for (int run = 0; run < 2; run++) {
            mat_mul_gpu_kernel_only_blas(d_A, d_B, d_C, N1, N2, N3, alpha, beta);
        }
        cudaDeviceSynchronize();

        // Create CUDA events for timing
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // Time the BLAS kernel execution
        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            mat_mul_gpu_kernel_only_blas(d_A, d_B, d_C, N1, N2, N3, alpha, beta);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms_blas = 0.0f;
        cudaEventElapsedTime(&elapsed_ms_blas, start, stop);
        elapsed_ms_blas /= NUM_RUNS;

        size_t mem_used_blas = get_gpu_memory_usage();
        printf("BLAS naive GPU execution time (N: %d): %.4f ms\n", N, elapsed_ms_blas);
        fprintf(csv_file, "gemm_naive_blas,%d,%.4f,%zu\n", N, elapsed_ms_blas, mem_used_blas / 1024);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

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

        size_t mem_used_cublas = get_gpu_memory_usage();
        printf("cuBLAS execution time (N: %d): %.4f ms\n", N, elapsed_ms_cublas);
        fprintf(csv_file, "cuBLAS,%d,%.4f,%zu\n", N, elapsed_ms_cublas, mem_used_cublas / 1024);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Free cuBLAS GPU memory
        cudaFree(d_A_cublas);
        cudaFree(d_B_cublas);
        cudaFree(d_C_cublas);

        // ===== Uncoalesced Matrix multiplication on a GPU =====
        //Currently not in use, since the kernel is very slow and we want to focus on the optimized versions. 
        // Can be re-enabled for smaller sizes if desired.
        /*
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
        */
        // ===== Tiled Matrix multiplication on a GPU =====
        /*
        float* d_A_tiled;
        float* d_B_tiled;
        float* d_C_tiled;
        cudaMalloc((void**) &d_A_tiled, N1*N2*sizeof(float));
        cudaMalloc((void**) &d_B_tiled, N2*N3*sizeof(float));
        cudaMalloc((void**) &d_C_tiled, N1*N3*sizeof(float));

        // Copy data to GPU
        cudaMemcpy(d_A_tiled, A, N1*N2*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_tiled, B, N2*N3*sizeof(float), cudaMemcpyHostToDevice);

        // Warm up
        for (int run = 0; run < 2; run++) {
            tiled_mat_mul_gpu_kernel_only(d_A_tiled, d_B_tiled, d_C_tiled, N1, N2, N3);
        }
        cudaDeviceSynchronize();

        // Time the tiled kernel
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            tiled_mat_mul_gpu_kernel_only(d_A_tiled, d_B_tiled, d_C_tiled, N1, N2, N3);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms_tiled = 0.0f;
        cudaEventElapsedTime(&elapsed_ms_tiled, start, stop);
        elapsed_ms_tiled /= NUM_RUNS;

        printf("Tiled GPU execution time (N1: %d, N2: %d, N3: %d): %.4f ms\n", N1, N2, N3, elapsed_ms_tiled);
        fprintf(csv_file, "gemm_tiled,%d,%.4f\n", N, elapsed_ms_tiled);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Verify correctness for smaller matrices
        if (N < 1024) {
            float* C_tiled = (float*)malloc((size_t)N1 * N3 * sizeof(float));
            cudaMemcpy(C_tiled, d_C_tiled, N1*N3*sizeof(float), cudaMemcpyDeviceToHost);
            
            printf("Verifying tiled kernel correctness (N1: %d, N2: %d, N3: %d)... ", N1, N2, N3);
            bool correct = true;
            for (int i = 0; i < N1 && correct; i++) {
                for (int j = 0; j < N3 && correct; j++) {
                    float diff = fabs(C_gpu[i*N3+j] - C_tiled[i*N3+j]);
                    if (diff > 0.001f) {
                        printf("FAILED at [%d,%d]: naive=%.6f, tiled=%.6f, diff=%.6f\n", 
                               i, j, C_gpu[i*N3+j], C_tiled[i*N3+j], diff);
                        correct = false;
                    }
                }
            }
            if (correct) {
                printf("PASSED\n");
            }
            free(C_tiled);
        }

        // Free tiled GPU memory
        cudaFree(d_A_tiled);
        cudaFree(d_B_tiled);
        cudaFree(d_C_tiled);
        */
        // ===== BLAS-style tiled benchmark =====
        // Allocate GPU memory for BLAS-style tiled
        float* d_A_tiled_blas;
        float* d_B_tiled_blas;
        float* d_C_tiled_blas;
        cudaMalloc((void**) &d_A_tiled_blas, N1*N2*sizeof(float));
        cudaMalloc((void**) &d_B_tiled_blas, N2*N3*sizeof(float));
        cudaMalloc((void**) &d_C_tiled_blas, N1*N3*sizeof(float));

        // Copy data to GPU
        cudaMemcpy(d_A_tiled_blas, A, N1*N2*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_tiled_blas, B, N2*N3*sizeof(float), cudaMemcpyHostToDevice);

        // Warm up
        for (int run = 0; run < 2; run++) {
            tiled_mat_mul_gpu_kernel_only_blas(d_A_tiled_blas, d_B_tiled_blas, d_C_tiled_blas, N1, N2, N3, alpha, beta);
        }
        cudaDeviceSynchronize();

        // Create CUDA events for timing
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // Time the BLAS tiled kernel
        cudaEventRecord(start);
        for (int run = 0; run < NUM_RUNS; run++) {
            tiled_mat_mul_gpu_kernel_only_blas(d_A_tiled_blas, d_B_tiled_blas, d_C_tiled_blas, N1, N2, N3, alpha, beta);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsed_ms_tiled_blas = 0.0f;
        cudaEventElapsedTime(&elapsed_ms_tiled_blas, start, stop);
        elapsed_ms_tiled_blas /= NUM_RUNS;

        size_t mem_used_tiled_blas = get_gpu_memory_usage();
        printf("BLAS tiled GPU execution time (N1: %d, N2: %d, N3: %d): %.4f ms\n", N1, N2, N3, elapsed_ms_tiled_blas);
        fprintf(csv_file, "gemm_tiled_blas,%d,%.4f,%zu\n", N, elapsed_ms_tiled_blas, mem_used_tiled_blas / 1024);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        // Free BLAS tiled GPU memory
        cudaFree(d_A_tiled_blas);
        cudaFree(d_B_tiled_blas);
        cudaFree(d_C_tiled_blas);

        // Speedup calculations (currently commented out since CPU times are not being measured)
        // printf("\n");
        // printf("Speed-up using Coalesced GPU against CPU (N: %d): %.3f x  \n",
        //        N, (double)(t2_cpu-t1_cpu)/(t2_gpu-t1_gpu));
        // printf("Speed-up using Uncoalesced GPU against CPU (N: %d): %.3f x  \n",
        //        N, (double)(t2_cpu-t1_cpu)/(unco_t2_gpu-unco_t1_gpu));
        // printf("Speed-up using Coalesced GPU against Uncoalesced GPU (N: %d): %.3f x  \n",
        //        N, (double)(unco_t2_gpu-unco_t1_gpu)/(t2_gpu-t1_gpu));
        //printf("\n");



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