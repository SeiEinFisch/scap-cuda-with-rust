# Square Matrix Multiplication
## Problem Statement
### Inputs
- `A`: Input Matrix A of dimensions N x N
- `B`: Input Matrix B of dimensions N x N
- `C_cpu`: Matrix C of dimensions N x N computed on CPU
- `C_cpu`: Matrix C of dimensions N x N computed on GPU

### Operation
Matrix Multiplication:

`c = A * B`

Square Matrix Multiplication using BLAS format:

`C = alpha × (A × B) + beta × C`

with alpha = 1, and beta = 0 for standard matrix multiplication.

### Compilation and execution
To compile run `make` in the terminal. This creates an executable `sq_mat_mul.out`. 
