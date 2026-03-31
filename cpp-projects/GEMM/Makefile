CC = nvcc

all: mat_mul

mat_mul: main.cu sq_mat_mul_cpu.c sq_mat_mul_gpu.cu mat_mul_gpu.cu unco_sq_mat_mul_gpu.cu tiled_sq_mat_mul_gpu.cu tiled_mat_mul_gpu.cu utils.c
	@echo "Compiling Matrix Multiplication..."
	$(CC) main.cu sq_mat_mul_cpu.c sq_mat_mul_gpu.cu mat_mul_gpu.cu unco_sq_mat_mul_gpu.cu tiled_sq_mat_mul_gpu.cu tiled_mat_mul_gpu.cu utils.c -o mat_mul.out -lcublas

clean: 
	@echo "Removing object files..."
	rm mat_mul.out

ptx: kernels.cu
	@echo "Generating PTX..."
	$(CC) -ptx kernels.cu -o kernels.ptx