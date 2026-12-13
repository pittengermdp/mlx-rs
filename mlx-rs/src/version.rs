//! The version of the MLX library mlx-rs is linked against.

use std::ffi::CStr;

use crate::{
    error::{exception_from_status, Exception, Result},
    utils::SUCCESS,
};

/// Returns the version of the MLX library this program runs, such as `"0.32.2"`.
///
/// With a prebuilt MLX (`MLX_SYS_PREBUILT`) this is the version of the `libmlx.dylib` loaded
/// at run time. This is Python's `mx.__version__`.
///
/// ```rust
/// let version = mlx_rs::mlx_version().unwrap();
/// assert!(version.split('.').next().unwrap().parse::<u32>().is_ok());
/// ```
pub fn mlx_version() -> Result<String> {
    crate::error::ensure_mlx_error_handler();
    let mut version = MlxString::new();
    // SAFETY: `version.0` is a live string handle that MLX fills in place.
    let status = unsafe { mlx_sys::mlx_version(&mut version.0) };
    if status != SUCCESS {
        return Err(exception_from_status(status, "reading the MLX version"));
    }
    // SAFETY: `version.0` is live; MLX returns a NUL-terminated string it owns, or null.
    let data = unsafe { mlx_sys::mlx_string_data(version.0) };
    if data.is_null() {
        return Err(Exception::custom("MLX returned no version string"));
    }
    // SAFETY: `data` is NUL-terminated and stays valid while `version` lives.
    let text = unsafe { CStr::from_ptr(data) };
    text.to_str()
        .map(str::to_owned)
        .map_err(|error| Exception::custom(error.to_string()))
}

struct MlxString(mlx_sys::mlx_string);

impl MlxString {
    fn new() -> Self {
        // SAFETY: creates an empty string handle, freed in `drop`.
        Self(unsafe { mlx_sys::mlx_string_new() })
    }
}

impl Drop for MlxString {
    fn drop(&mut self) {
        // SAFETY: the handle was created in `new` and is freed only here.
        let _ = unsafe { mlx_sys::mlx_string_free(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::mlx_version;

    #[test]
    fn mlx_version_is_the_pinned_release() {
        let version = mlx_version().unwrap();
        let numbers: Vec<u32> = version
            .split(['.', '-', '+'])
            .take(3)
            .map(|part| part.parse().unwrap())
            .collect();
        assert_eq!(numbers.len(), 3, "{version}");
        // mlx-sys builds MLX 0.32.2 from source and refuses other prebuilt versions.
        assert_eq!(numbers, [0, 32, 2], "{version}");
    }
}
