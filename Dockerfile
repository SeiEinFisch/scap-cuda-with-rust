########################################################################
# build LLVM 7.1 
########################################################################

FROM nvcr.io/nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS llvm-builder

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get -qq -y install \
    build-essential \
    clang \
    curl \
    libffi-dev \
    libedit-dev \
    libncurses5-dev \
    libssl-dev \
    libtinfo-dev \
    libxml2-dev \
    cmake \
    wget \
    ninja-build \
    pkg-config \
    python3 \
    xz-utils \
    zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /data/llvm7

# Download and build LLVM 7.1.0 for all architectures.
RUN curl -sSf -L -O https://github.com/llvm/llvm-project/releases/download/llvmorg-7.1.0/llvm-7.1.0.src.tar.xz && \
    tar -xf llvm-7.1.0.src.tar.xz && \
    cd llvm-7.1.0.src && \
    mkdir build && cd build && \
    ARCH=$(dpkg --print-architecture) && \
    if [ "$ARCH" = "amd64" ]; then \
        TARGETS="X86;NVPTX"; \
    else \
        TARGETS="AArch64;NVPTX"; \
    fi && \
    cmake -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLVM_TARGETS_TO_BUILD="$TARGETS" \
        -DLLVM_BUILD_LLVM_DYLIB=ON \
        -DLLVM_LINK_LLVM_DYLIB=ON \
        -DLLVM_ENABLE_ASSERTIONS=OFF \
        -DLLVM_ENABLE_BINDINGS=OFF \
        -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DLLVM_ENABLE_ZLIB=ON \
        -DLLVM_ENABLE_TERMINFO=ON \
        -DCMAKE_INSTALL_PREFIX=/opt/llvm-7 \
        .. && \
    ninja -j$(nproc) && \
    ninja install && \
    cd ../.. && \
    rm -rf llvm-7.1.0.src*

########################################################################
#Rust-CUDA + C++/CUDA
########################################################################

FROM nvcr.io/nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get -qq -y install \
        build-essential \
        clang \
        curl \
        wget \
        libssl-dev \
        libtinfo-dev \
        pkg-config \
        xz-utils \
        zlib1g-dev \
        cmake \
        libfontconfig-dev \
        libx11-xcb-dev \
        libxcursor-dev \
        libxi-dev \
        libxinerama-dev \
        libxrandr-dev \
        gcc-12 g++-12 \
        gdb \
        git \
        openmpi-bin libopenmpi-dev \
    && \
    
    
    # make gcc-12 the default host compiler so nvcc uses it
    update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 20 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 20 && \
    # clean apt cache
    rm -rf /var/lib/apt/lists/*

COPY --from=llvm-builder /opt/llvm-7 /opt/llvm-7
RUN ln -s /opt/llvm-7/bin/llvm-config /usr/bin/llvm-config && \
    ln -s /opt/llvm-7/bin/llvm-config /usr/bin/llvm-config-7

# Install rustup and nightly toolchain to /opt instead of /root
# ensures it persists when converting to Apptainer/Singularity (hopefully)
ENV RUSTUP_HOME=/opt/rustup
ENV CARGO_HOME=/opt/cargo
ENV PATH="/opt/cargo/bin:${PATH}"

RUN curl -sSf -L https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none --no-modify-path

# Install the specific nightly toolchain with all components
RUN rustup toolchain install nightly-2025-08-04 --component clippy,llvm-tools-preview,rust-src,rustc-dev,rustfmt,rust-analyzer

# Set it as default
RUN rustup default nightly-2025-08-04

# Setup the workspace
WORKDIR /git_repo

# Add nvvm to LD_LIBRARY_PATH.
ENV LD_LIBRARY_PATH="/usr/local/cuda/nvvm/lib64:${LD_LIBRARY_PATH}"
ENV LLVM_LINK_STATIC=1
ENV RUST_LOG=info

# C++
ENV CC=/usr/bin/gcc
ENV CXX=/usr/bin/g++

# Copy the Rust projects (WITHOUT vendor directory)
COPY rust-projects/ /git_repo/rust-projects/

# Build the Rust GeMM project
WORKDIR /git_repo/rust-projects/GEMM

# Build with internet access (no --offline flag)
RUN cargo build --release

# Install the binary to a standard location
RUN mkdir -p /usr/local/bin && \
    cp target/release/gemm /usr/local/bin/gemm && \
    chmod +x /usr/local/bin/gemm

# Set back to a neutral working directory
WORKDIR /git_repo