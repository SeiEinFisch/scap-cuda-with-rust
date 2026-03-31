use core::hint::black_box;
use core::mem::MaybeUninit;
use core::ptr::addr_of_mut;
use cuda_std::address_space;
use cuda_std::kernel;
use cuda_std::thread;
pub const TILE_SIZE: usize = 32;

#[kernel]
#[allow(improper_ctypes_definitions)]
/// Tiled GEMM kernel for C = alpha * A * B + beta * C.
///
/// This kernel uses shared memory tiling to improve memory access patterns and performance.
///
/// # Safety
/// CUDA kernel requires unsafe.
///
/// # Parameters
/// - `mat_a`: Input matrix A, shape (m x k), row-major order.
/// - `mat_b`: Input matrix B, shape (k x n), row-major order.
/// - `mat_c`: Output matrix C, shape (m x n), row-major order. Must be valid for writes.
/// - `m`: Number of rows in A and C.
/// - `n`: Number of columns in B and C.
/// - `k`: Number of columns in A and rows in B.
/// - `alpha`: Scalar multiplier for A * B.
/// - `beta`: Scalar multiplier for C.
///
/// # Tiling
/// Each block computes a TILE_SIZE x TILE_SIZE tile of C using shared memory for A and B tiles.
/// Threads within a block collaboratively load tiles and compute partial sums.
///
/// # Thread Mapping
/// Each thread computes one element of the output tile.
pub unsafe fn gemm_tiled(
    mat_a: *const f32,
    mat_b: *const f32,
    mat_c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    const TILE_SIZE_2D: usize = TILE_SIZE * TILE_SIZE;

    #[address_space(shared)]
    static mut TILE_A: [MaybeUninit<f32>; TILE_SIZE_2D] = [MaybeUninit::uninit(); TILE_SIZE_2D];
    #[address_space(shared)]
    static mut TILE_B: [MaybeUninit<f32>; TILE_SIZE_2D] = [MaybeUninit::uninit(); TILE_SIZE_2D];

    // Raw pointers to shared memory — avoids creating references to static mut.
    let tile_a = addr_of_mut!(TILE_A) as *mut MaybeUninit<f32>;
    let tile_b = addr_of_mut!(TILE_B) as *mut MaybeUninit<f32>;

    // Thread indices within the block.
    let tx = thread::thread_idx_x() as usize;
    let ty = thread::thread_idx_y() as usize;

    // Calculate row and column in the mat_c.
    let row = thread::block_idx_x() as usize * TILE_SIZE + ty;
    let col = thread::block_idx_y() as usize * TILE_SIZE + tx;

    let mut sum = 0.0f32;
    // Loop over tiles of mat_a and mat_b in the k dimension.
    for kk in (0..k).step_by(TILE_SIZE) {
        // Collaborative loading of tiles into shared memory.
        if row < m && (kk + tx) < k {
            tile_a.add(ty * TILE_SIZE + tx).write(MaybeUninit::new(*mat_a.add(row * k + (kk + tx))));
        } else {
            tile_a.add(ty * TILE_SIZE + tx).write(MaybeUninit::new(0.0f32));
        }
        if col < n && (kk + ty) < k {
            tile_b.add(ty * TILE_SIZE + tx).write(MaybeUninit::new(*mat_b.add((kk + ty) * n + col)));
        } else {
            tile_b.add(ty * TILE_SIZE + tx).write(MaybeUninit::new(0.0f32));
        }
        thread::sync_threads();

        // Perform the computation on the tile.
        for i in 0..black_box(TILE_SIZE) {
            sum += (*tile_a.add(ty * TILE_SIZE + i)).assume_init()
                 * (*tile_b.add(i * TILE_SIZE + tx)).assume_init();
        }
        thread::sync_threads();
    }

    // Write the result back to mat_c with alpha and beta scaling.
    if row < m && col < n {
        let c = mat_c.add(row * n + col);
        *c = alpha * sum + beta * *c;
    }
}
