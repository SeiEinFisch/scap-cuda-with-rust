#include <stdio.h>

// Undefine CUDA_CHECK if it exists to avoid redefinition warnings/errors

#ifdef CUDA_CHECK
#undef CUDA_CHECK
#endif

#include "mat_mul_gpu.cu"

#ifdef CUDA_CHECK
#undef CUDA_CHECK
#endif

#include "tiled_mat_mul_gpu.cu"
