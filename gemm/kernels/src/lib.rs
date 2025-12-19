mod gemm_naive;
mod gemm_tiled;
mod gemm_tiled_16;
mod gemm_tiled_32;
mod gemm_tiled_64;

pub use crate::gemm_naive::gemm_naive;
pub use crate::gemm_tiled::{TILE_SIZE, gemm_tiled};
pub use gemm_tiled_16::gemm_tiled_16;
pub use gemm_tiled_32::gemm_tiled_32;
pub use gemm_tiled_64::gemm_tiled_64;

