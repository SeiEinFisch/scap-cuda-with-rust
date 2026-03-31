# SCAP CUDA with Rust

This project was done as part of the "Scalable Computing Systems and Applications in AI, Big Data and HPC" seminar at the University of Göttingen for the winter semester 2025(WiSe2526). The project is about the development of HPC applications using the programming language Rust with a focus on CUDA(Compute Unified Device Architecture) by NVIDIA. During this project we will look at different applications that can be done with Rust, evaluate their performance and try to answer if there is any reason to use it over more established languages like C, C++ or Fortran.

We will be using a GPU programming framework that is still in early development called [Rust-CUDA](https://github.com/Rust-GPU/Rust-CUDA). This framework allows us to execute CUDA kernel code in Rust and compiles that to PTX code as well as the use of existing CUDA libraries.

It is recommended to use the Dockerfile for the environment to execute the applications in this repository as the applications require strict versions of the packages.

## Rust implementations

Below you find the Rust implementations of algorithms. In the next section you will find the implementations for the c++/cuda written implementations

### General Matrix Multiplication (GEMM)

Found in the folder "GEMM" is a project that implements multiple GEMM algorithms and benchmarks them against NVIDIA's cuBLAS library.

**Implementations**

- Naive GEMM: Each thread computes one output element 
- Tiled GEMM: Uses shared memory tiling for better performance (currently 16x16)
- cuBLAS: NVIDIA's optimized library



### Vector Addition (VecAdd)

Found in `rust-projects/VecAdd/` is a simple Rust-CUDA vector addition implementation. It adds two float arrays element-wise on the GPU and prints the result. It was mainly used for testing initial usability of the project.

## C++/CUDA implementations

### General Matrix Multiplication (GEMM)

Found in `cpp-projects/GEMM/naiveGeMM/` is a C++/CUDA project implementing multiple GEMM algorithms benchmarked against cuBLAS.

**Implementations**

- Naive GEMM: Each thread computes one output element
- Uncoalesced GEMM: Naive GEMM with non-coalesced memory access pattern
- Tiled GEMM: Uses shared memory tiling for better performance
- cuBLAS: NVIDIA's optimized library

### Vector Addition (VecAdd)

Found in `cpp-projects/VecAdd/` is a simple CUDA vector addition implementation. It was mainly used for testing initial usability of the project.

---

## Running the projects

### Using Docker (recommended)

The project includes a `Dockerfile` that sets up the full environment including CUDA 12.8, LLVM 7, and the required Rust nightly toolchain. This is the easiest way to build and run the Rust-CUDA projects.

```shell
docker build -f ./Dockerfile -t rust-cpp-cuda-ubuntu24 .
```

```shell
docker run --rm --runtime=nvidia --gpus all -it -v "${PWD}:/git_repo" rust-cpp-cuda-ubuntu24
```

### Running the Rust projects manually

Requires: CUDA toolkit, LLVM 7, Rust nightly (`nightly-2025-08-04`)

```bash
cd rust-projects/GEMM
cargo build --release
cargo run --release
```

### Running the C++/CUDA projects manually

Requires: CUDA toolkit with `nvcc` and cuBLAS

**GEMM**

```bash
cd cpp-projects/GEMM/naiveGeMM
make
./mat_mul.out
```

Results are written to `results/cpp_naive_gemm_results.csv`.

To clean the build:

```bash
make clean
```

To generate PTX from the C++ kernels:

```bash
make ptx
```

**VecAdd**

```bash
cd cpp-projects/VecAdd
nvcc src/vecadd.cu -o target/vecadd
./target/vecadd
```

