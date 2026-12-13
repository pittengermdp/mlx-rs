#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(clippy::all)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

/// Whether the linked MLX has its NAX kernels, the matrix-multiplication, quantized and
/// attention kernels for the matrix units of Metal 4 GPUs.
///
/// MLX's build leaves them out, defining `MLX_METAL_NO_NAX` for its own sources, unless the
/// macOS SDK and deployment target are 26.2 or later and Metal is version 4; they are also absent
/// without the `metal` feature. MLX runs them only when the system and GPU support them as well:
/// `mlx_rs::metal::is_nax_available` combines the three checks.
pub const MLX_HAS_NAX_KERNELS: bool = cfg!(mlx_nax);
