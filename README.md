# SCAP CUDA with Rust

This project was done as part of the "Scalable Computing Systems and Applications in AI, Big Data and HPC" seminar at the University of Göttingen for the winter semester 2025(WiSe2526). The project is about the development of HPC applications using the programming language Rust with a focus on CUDA(Compute Unified Device Architecture) by NVIDIA. During this project we will look at different applications that can be done with Rust, evaluate their performance and try to answer if there is any reason to use it over more established languages like C, C++ or Fortran.

We will be using a GPU programming framework that is still in early development called [Rust-CUDA](https://github.com/Rust-GPU/Rust-CUDA). This framework allows us to execute CUDA kernel code in Rust and compiles that to PTX code as well as the use of existing CUDA libraries.

**Requirements**: An NVIDIA GPU with CUDA support is required to build and run any project in this repository

It is recommended to use the Dockerfile for the environment to execute the applications in this repository as the applications require strict versions of the packages.

## Table of Contents

- [Project Structure](#project-structure)
- [Rust implementations](#rust-implementations)
  - [General Matrix Multiplication (GEMM)](#general-matrix-multiplication-gemm)
  - [Vector Addition (VecAdd)](#vector-addition-vecadd)
- [C++/CUDA implementations](#ccuda-implementations)
  - [General Matrix Multiplication (GEMM)](#general-matrix-multiplication-gemm-1)
  - [Vector Addition (VecAdd)](#vector-addition-vecadd-1)
- [Results](#results)
- [Running the projects](#running-the-projects)
  - [Using Docker (recommended)](#using-docker-recommended)
  - [Running the Rust projects manually](#running-the-rust-projects-manually)
  - [Running the C++/CUDA projects manually](#running-the-ccuda-projects-manually)
  - [Running on HPC (Slurm)](#running-on-hpc-slurm)

## Project Structure

```
scap-cuda-with-rust/
├── Dockerfile                          # Container environment
├── run_cuda.slurm                      # SLURM job submission script
│
├── cpp-projects/
│   ├── GEMM/                          # C++/CUDA GEMM implementations
│   │   ├── Makefile
│   │   ├── main.cu
│   │   ├── mat_mul_gpu.cu             # Naive GEMM
│   │   ├── tiled_mat_mul_gpu.cu       # Tiled GEMM
│   │   └── unco_sq_mat_mul_gpu.cu     # Uncoalesced GEMM
│   └── VecAdd/
│       └── src/vecadd.cu
│
├── rust-projects/
│   ├── GEMM/                          # Rust/CUDA GEMM implementations
│   │   ├── Cargo.toml
│   │   ├── build.rs
│   │   ├── src/main.rs                # Host code & benchmarking
│   │   └── kernels/src/
│   │       ├── gemm_naive.rs          # Naive GEMM kernel
│   │       └── gemm_tiled.rs          # Tiled GEMM kernel
│   └── VecAdd/
│       ├── Cargo.toml
│       └── src/main.rs
│
├── report_res/                        # Resources used for the report and presentation
│   ├── plots.ipynb                    # Jupyter notebook for plotting
│   ├── data/                          # HPC benchmark CSVs
│   │   ├── hpc_cpp_naive_gemm_results_*.csv
│   │   └── hpc_rust_gemm_results_*.csv
│   └── figures/                       # Generated figures
│       ├── Performance_overview.png
│       ├── Tiled_speedup.png
│       └── naive_comparison.png
│
└── ptx_analysis/                      # Compiled PTX assembly for analysis
    ├── cpp_kernels.ptx
    └── rust_kernels.ptx
```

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

Found in `cpp-projects/GEMM/` is a C++/CUDA project implementing multiple GEMM algorithms benchmarked against cuBLAS.

**Implementations**

- Naive GEMM: Each thread computes one output element
- Uncoalesced GEMM: Naive GEMM with non-coalesced memory access pattern
- Tiled GEMM: Uses shared memory tiling for better performance
- cuBLAS: NVIDIA's optimized library

### Vector Addition (VecAdd)

Found in `cpp-projects/VecAdd/` is a simple CUDA vector addition implementation. It was mainly used for testing initial usability of the project. 

---

## Results

Benchmarks were run on an NVIDIA A100 GPU on the SCC. The chart below compares execution time between all implementations:

- The optimization strategies reached a 1.7x speedup over the basic Naive GEMM approach
- Tiled Rust is not able to reach the speedup of the C++ implementation
- cuBLAS still vastly outperforms our custom implementations

![Performance Overview](report_res/figures/Performance_overview.png)
More results can be found in the [`report_res/`](report_res/) directory.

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
cd cpp-projects/GEMM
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

### Running on HPC (Slurm)

The `run_cuda.slurm` script is provided for running the benchmarks on an HPC cluster using the [SLURM](https://slurm.schedmd.com/) workload manager. It uses [Apptainer](https://apptainer.org/) (formerly Singularity) to run the pre-built container image.

**Requirements**

- Access to an HPC cluster with SLURM and the `scc-gpu` partition
- The repository cloned to `$HOME/scap-cuda-with-rust`

**Setup: build and transfer the container image**

The HPC cluster uses Apptainer to run containers. Since building images directly on the cluster is not always possible, build the Docker image locally, export it as a tar archive, transfer it, and convert it to an Apptainer `.sif` image.

1. Build the Docker image locally:

```shell
docker build -f ./Dockerfile -t rust-cpp-cuda-ubuntu24 .
```

2. Save it as a tar archive:

```shell
docker save rust-cpp-cuda-ubuntu24:latest -o rust-cuda.tar
```

3. Transfer the archive to the HPC:

```shell
scp rust-cuda.tar username@hpc-hostname:/path/to/your/directory/
```

4. On the HPC, convert it to an Apptainer image:

```shell
apptainer build $HOME/rust-cuda.sif docker-archive://rust-cuda.tar
```

**Job configuration**

| Setting | Value |
|---|---|
| Partition | `scc-gpu` |
| GPU | 1x NVIDIA A100 |
| Memory | 8 GB per GPU |
| CPUs | 8 |
| Time limit | 30 minutes |

**Submitting the job**

```bash
mkdir -p slurm_files
sbatch run_cuda.slurm
```

SLURM output and error logs are written to `./slurm_files/slurm-<jobname>-<jobid>.out/err`.

**What it does**

1. Verifies that the Apptainer image and source directory exist
2. Runs `nvidia-smi` to confirm GPU availability
3. Compiles and runs the C++/CUDA GEMM benchmark inside the container
4. Runs the pre-built Rust GEMM benchmark inside the container
5. Renames the result CSV files with a timestamp and saves them to `results/`

