#!/bin/bash
#SBATCH --job-name=run_cuda
#SBATCH -t 00:30:00
#SBATCH -p scc-gpu
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err

# Load Apptainer module
module load apptainer

# Define your Apptainer image
IMAGE="$HOME/rust-cuda.sif"

# Check if image exists
if [ ! -f "$IMAGE" ]; then
  echo "Error: $IMAGE not found!"
  exit 1
fi

# Define your source directory
SOURCE_DIR="$HOME/scap-cuda-with-rust"

# Check if source directory exists
if [ ! -d "$SOURCE_DIR" ]; then
  echo "Error: $SOURCE_DIR not found!"
  exit 1
fi

# Create results directory on host
mkdir -p "$SOURCE_DIR/results"

# Print job info
echo "Running job on: $SLURM_NODELIST"
echo "Job ID: $SLURM_JOB_ID"
echo "Working directory: $PWD"
echo "Source directory: $SOURCE_DIR"

# Get timestamp in format: YYYY-MM-DD_HH-MM-SS
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

# Run the container with GPU access and file binding
apptainer exec \
  --nv \
  --bind "$SOURCE_DIR:/workspace" \
  --bind "$HOME/rust-cuda.sif:/rust-cuda.sif" \
  --bind "$HOME:/home" \
  $HOME/rust-cuda.sif \
  /bin/bash -c "
    echo '=== Test 1: nvidia-smi ==='
    nvidia-smi
    
    echo ''
    echo '=== Test 2: C++ CUDA GEMM ==='
    cd /workspace/cpp-projects/GEMM
    export TMPDIR=/home/tmp
    mkdir -p \$TMPDIR
    
    # Ensure results directory exists
    mkdir -p /workspace/results
    
    echo 'Compiling C++ CUDA code...'
    make clean
    make
    
    echo 'Running C++ GEMM benchmark...'
    ./mat_mul.out
    
    echo ''
    echo '=== Test 3: Rust CUDA GEMM ==='
    cd /workspace/rust-projects/GEMM
    
    echo 'Running Rust GEMM benchmark...'
    /usr/local/bin/gemm
    
    echo ''
    echo '=== Benchmark Results ==='
    ls -lh /workspace/results/*.csv
    echo ''
    echo 'Preview of C++ results:'
    head -n 5 /workspace/results/cpp_naive_gemm_results.csv
    echo ''
    echo 'Preview of Rust results:'
    head -n 5 /workspace/results/rust_gemm_results.csv
    
    # Rename Rust results
    mv /workspace/results/rust_gemm_results.csv /workspace/results/hpc_rust_gemm_results_${TIMESTAMP}.csv
    mv /workspace/results/cpp_naive_gemm_results.csv /workspace/results/hpc_cpp_naive_gemm_results_${TIMESTAMP}.csv
    
  "

# After job completes, show results summary
echo ""
echo "=== All Results Location ==="
echo "$SOURCE_DIR/results/"
echo ""
ls -lh "$SOURCE_DIR/results/"