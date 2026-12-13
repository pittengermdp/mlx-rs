//! Whether MLX runs its NAX kernels on this machine.

use std::ffi::CStr;

use crate::{
    error::{Exception, Result},
    Device, DeviceInfoValue,
};

/// Returns whether MLX runs its NAX kernels on this machine: the matrix-multiplication,
/// quantized and attention kernels for the matrix units of Metal 4 GPUs, which MLX picks over
/// its other kernels whenever this is true.
///
/// This is MLX's `metal::is_nax_available()`, which libmlx does not export. It is true when
///
/// - the linked MLX has the NAX kernels ([`mlx_sys::MLX_HAS_NAX_KERNELS`]),
/// - the system is macOS 26.2 or later, and
/// - the GPU architecture is generation 17 or later, or 18 or later for phone GPUs, whose
///   architecture names end in `p`.
///
/// The architecture is the one [`Device::info`] reports, which `MLX_METAL_GPU_ARCH` overrides
/// for MLX as well.
///
/// # Errors
///
/// Returns an error if MLX cannot report the GPU's architecture or the macOS version cannot be
/// read.
pub fn is_nax_available() -> Result<bool> {
    if !mlx_sys::MLX_HAS_NAX_KERNELS || macos_version()? < (26, 2) {
        return Ok(false);
    }
    match Device::gpu().info()?.get("architecture") {
        Some(DeviceInfoValue::String(architecture)) => Ok(nax_architecture(architecture)),
        _ => Err(Exception::custom("MLX reported no GPU architecture")),
    }
}

/// MLX's test of the architecture name, such as `applegpu_g17s`: the two digits before the
/// last character give the generation, and a digit MLX cannot read counts as 0.
fn nax_architecture(architecture: &str) -> bool {
    let bytes = architecture.as_bytes();
    let digit = |byte: u8| match byte.wrapping_sub(b'0') {
        value @ 0..=9 => u32::from(value),
        _ => 0,
    };
    let generation = match bytes {
        [.., tens, ones, _] => digit(*tens) * 10 + digit(*ones),
        _ => 0,
    };
    let required = if bytes.last() == Some(&b'p') { 18 } else { 17 };
    generation >= required
}

fn macos_version() -> Result<(u32, u32)> {
    let mut buffer = [0u8; 32];
    let mut len = buffer.len();
    // SAFETY: the name is NUL-terminated, and `buffer` and `len` describe writable memory.
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.osproductversion".as_ptr(),
            buffer.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return Err(Exception::custom(format!(
            "cannot read the macOS version: {}",
            std::io::Error::last_os_error()
        )));
    }
    CStr::from_bytes_until_nul(&buffer[..len.min(buffer.len())])
        .ok()
        .and_then(|version| version.to_str().ok())
        .and_then(parse_version)
        .ok_or_else(|| Exception::custom("cannot parse the macOS version"))
}

/// Parses `major[.minor[.patch]]`.
fn parse_version(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().map_or(Some(0), |minor| minor.parse().ok())?;
    Some((major, minor))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn architecture_generations_follow_mlx() {
        assert!(nax_architecture("applegpu_g17s"));
        assert!(nax_architecture("applegpu_g17g"));
        assert!(nax_architecture("applegpu_g18d"));
        assert!(!nax_architecture("applegpu_g16s"));
        assert!(!nax_architecture("applegpu_g15g"));
        // Phone GPUs need generation 18.
        assert!(!nax_architecture("applegpu_g17p"));
        assert!(nax_architecture("applegpu_g18p"));
        // Characters MLX cannot read as digits count as 0.
        assert!(!nax_architecture("applegpu_gx7s"));
        assert!(!nax_architecture("g7"));
        assert!(!nax_architecture(""));
    }

    #[test]
    fn versions_parse() {
        assert_eq!(parse_version("26.2"), Some((26, 2)));
        assert_eq!(parse_version("27.2.1"), Some((27, 2)));
        assert_eq!(parse_version("27"), Some((27, 0)));
        assert_eq!(parse_version("x.1"), None);
        assert!(macos_version().unwrap() >= (11, 0));
    }

    #[test]
    fn availability_combines_the_build_system_and_gpu() {
        let available = is_nax_available().unwrap();
        let architecture = match Device::gpu().info().unwrap().remove("architecture") {
            Some(DeviceInfoValue::String(architecture)) => architecture,
            other => panic!("architecture: {other:?}"),
        };
        let expected = mlx_sys::MLX_HAS_NAX_KERNELS
            && macos_version().unwrap() >= (26, 2)
            && nax_architecture(&architecture);
        eprintln!("is_nax_available() = {available} on {architecture}");
        assert_eq!(available, expected, "{architecture}");
    }
}
