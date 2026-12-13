//! Metal-specific runtime configuration.

use std::{
    ffi::{CStr, CString},
    path::Path,
};

use crate::{
    error::{Exception, Result},
    utils::SUCCESS,
};

struct StringHandle {
    raw: mlx_sys::mlx_string,
}

impl StringHandle {
    fn new() -> Self {
        Self {
            raw: unsafe { mlx_sys::mlx_string_new() },
        }
    }

    fn to_string(&self) -> Result<String> {
        let data = unsafe { mlx_sys::mlx_string_data(self.raw) };
        if data.is_null() {
            return Err(Exception::custom("MLX returned an empty string handle"));
        }
        unsafe { CStr::from_ptr(data) }
            .to_str()
            .map(str::to_owned)
            .map_err(|error| Exception::custom(error.to_string()))
    }
}

impl Drop for StringHandle {
    fn drop(&mut self) {
        let _ = unsafe { mlx_sys::mlx_string_free(self.raw) };
    }
}

fn install_error_handler() {
    crate::error::ensure_mlx_error_handler();
}

fn status_result(status: i32, operation: &str) -> Result<()> {
    if status == SUCCESS {
        Ok(())
    } else {
        Err(crate::error::exception_from_status(status, operation))
    }
}

mod nax;
pub use nax::is_nax_available;

/// Returns the path used to load the default Metal library.
pub fn metallib_path() -> Result<String> {
    install_error_handler();
    let mut path = StringHandle::new();
    let status = unsafe { mlx_sys::mlx_metal_get_metallib_path(&mut path.raw) };
    status_result(status, "reading the Metal library path")?;
    path.to_string()
}

/// Sets the path used by subsequent Metal initialization.
///
/// This changes process-global MLX state and can affect every thread that initializes Metal
/// afterward.
pub fn set_metallib_path(path: impl AsRef<str>) -> Result<()> {
    install_error_handler();
    let path = CString::new(path.as_ref()).map_err(|error| Exception::custom(error.to_string()))?;
    let status = unsafe { mlx_sys::mlx_metal_set_metallib_path(path.as_ptr()) };
    status_result(status, "setting the Metal library path")
}

/// Returns whether MLX can use Metal on this machine.
///
/// This is Python's `mx.metal.is_available()`.
pub fn is_available() -> Result<bool> {
    install_error_handler();
    let mut available = false;
    let status = unsafe { mlx_sys::mlx_metal_is_available(&mut available) };
    status_result(status, "checking Metal availability")?;
    Ok(available)
}

/// Starts recording a Metal GPU trace into `path`, which should end in `.gputrace`.
///
/// Metal allows a capture only when the process was started with `MTL_CAPTURE_ENABLED=1` in
/// its environment; otherwise this returns an error. The trace covers the work MLX submits
/// until [`stop_capture`], and opens in Xcode. This is Python's `mx.metal.start_capture(path)`.
pub fn start_capture(path: impl AsRef<Path>) -> Result<()> {
    install_error_handler();
    let path = path
        .as_ref()
        .to_str()
        .ok_or_else(|| Exception::custom("the capture path is not valid UTF-8"))?;
    let path = CString::new(path).map_err(|error| Exception::custom(error.to_string()))?;
    let status = unsafe { mlx_sys::mlx_metal_start_capture(path.as_ptr()) };
    status_result(status, "starting a Metal capture")
}

/// Stops the Metal GPU trace started by [`start_capture`] and writes it out. Stopping when no
/// capture is running does nothing.
pub fn stop_capture() -> Result<()> {
    install_error_handler();
    let status = unsafe { mlx_sys::mlx_metal_stop_capture() };
    status_result(status, "stopping a Metal capture")
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::{is_available, metallib_path, set_metallib_path, start_capture, stop_capture};

    #[test]
    fn metal_is_available_on_this_build() {
        assert!(is_available().unwrap());
    }

    #[test]
    fn capture_reports_errors_instead_of_aborting() {
        // Tests never run with MTL_CAPTURE_ENABLED=1, so Metal refuses to capture.
        if std::env::var_os("MTL_CAPTURE_ENABLED").is_some() {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let error = start_capture(directory.path().join("trace.gputrace")).unwrap_err();
        assert!(error.what().contains("start_capture"), "{}", error.what());
        stop_capture().unwrap();
    }

    static METALLIB_PATH: Mutex<()> = Mutex::new(());

    struct RestorePath(String);

    impl Drop for RestorePath {
        fn drop(&mut self) {
            set_metallib_path(&self.0).expect("restore metallib path");
        }
    }

    #[test]
    fn metallib_path_is_non_empty() {
        let _guard = METALLIB_PATH.lock().expect("lock metallib path");
        let original = metallib_path().unwrap();
        let _restore = RestorePath(original);
        set_metallib_path("mlx-rs-metallib-path-test").unwrap();

        assert!(!metallib_path().unwrap().is_empty());
    }

    #[test]
    fn metallib_path_roundtrips() {
        let _guard = METALLIB_PATH.lock().expect("lock metallib path");
        let original = metallib_path().unwrap();
        let _restore = RestorePath(original.clone());
        let temporary = format!("{original}.mlx-rs-roundtrip");

        set_metallib_path(&temporary).unwrap();

        assert_eq!(metallib_path().unwrap(), temporary);
    }
}
