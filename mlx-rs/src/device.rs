use std::{
    collections::HashMap,
    ffi::{c_char, CStr},
};

use crate::{
    error::{exception_from_status, Result},
    utils::{guard::Guarded, SUCCESS},
};

///Type of device.
#[derive(num_enum::IntoPrimitive, Debug, Clone, Copy)]
#[repr(u32)]
pub enum DeviceType {
    /// CPU device
    Cpu = mlx_sys::mlx_device_type__MLX_CPU,

    /// GPU device
    Gpu = mlx_sys::mlx_device_type__MLX_GPU,
}

impl DeviceType {
    /// Returns how many devices of this type MLX can use: 0 or 1 GPU on Apple silicon, and
    /// 1 CPU. This is Python's `mx.device_count(device_type)`.
    pub fn device_count(self) -> Result<usize> {
        crate::error::ensure_mlx_error_handler();
        let mut count = 0;
        // SAFETY: `count` is a valid out-parameter.
        let status = unsafe { mlx_sys::mlx_device_count(&mut count, self.into()) };
        check_status(status, "counting devices")?;
        usize::try_from(count)
            .map_err(|_| crate::error::Exception::custom(format!("MLX reported {count} devices")))
    }
}

/// Representation of a Device in MLX.
pub struct Device {
    pub(crate) c_device: mlx_sys::mlx_device,
}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        unsafe { mlx_sys::mlx_device_equal(self.c_device, other.c_device) }
    }
}

/// A value in a device's properties, as returned by [`Device::info`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceInfoValue {
    /// A text property, such as `device_name` or `architecture`.
    String(String),

    /// A numeric property, such as `memory_size` in bytes.
    Size(usize),
}

impl DeviceInfoValue {
    /// The text of a [`String`](Self::String) property.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            Self::Size(_) => None,
        }
    }

    /// The number of a [`Size`](Self::Size) property.
    pub fn as_size(&self) -> Option<usize> {
        match self {
            Self::Size(value) => Some(*value),
            Self::String(_) => None,
        }
    }
}

impl Device {
    /// Create a new [`Device`]
    pub fn new(device_type: DeviceType, index: i32) -> Device {
        crate::error::infallible(|| {
            let c_device = unsafe { mlx_sys::mlx_device_new_type(device_type.into(), index) };
            Device { c_device }
        })
    }

    /// Try to get the default device.
    pub fn try_default() -> Result<Self> {
        Device::try_from_op(|res| unsafe { mlx_sys::mlx_get_default_device(res) })
    }

    /// Create a default CPU device.
    pub fn cpu() -> Device {
        Device::new(DeviceType::Cpu, 0)
    }

    /// Create a default GPU device.
    pub fn gpu() -> Device {
        Device::new(DeviceType::Gpu, 0)
    }

    /// Returns whether MLX can run work on this device.
    ///
    /// A GPU device is available only when MLX was built with Metal and the machine has a
    /// usable GPU. This is Python's `mx.is_available(device)`.
    pub fn is_available(&self) -> Result<bool> {
        crate::error::ensure_mlx_error_handler();
        let mut available = false;
        // SAFETY: `self.c_device` is live and `available` is a valid out-parameter.
        let status = unsafe { mlx_sys::mlx_device_is_available(&mut available, self.c_device) };
        check_status(status, "checking device availability")?;
        Ok(available)
    }

    /// Get the device index
    pub fn get_index(&self) -> Result<i32> {
        i32::try_from_op(|res| unsafe { mlx_sys::mlx_device_get_index(res, self.c_device) })
    }

    /// Get the device type
    pub fn get_type(&self) -> Result<DeviceType> {
        DeviceType::try_from_op(|res| unsafe { mlx_sys::mlx_device_get_type(res, self.c_device) })
    }

    /// Set the process-wide default device.
    ///
    /// Prefer [with_device](crate::with_device) for safe, thread-local device selection.
    ///
    /// # Safety
    ///
    /// No other thread may be using MLX while this function runs. The change is visible
    /// to every thread that has not scoped its own device or stream.
    ///
    /// # Example
    ///
    /// ```rust
    /// use mlx_rs::Device;
    ///
    /// // SAFETY: No other thread is using MLX.
    /// unsafe { Device::set_default(&Device::cpu())? };
    /// # Ok::<(), mlx_rs::error::Exception>(())
    /// ```
    pub unsafe fn set_default(device: &Device) -> Result<()> {
        <()>::try_from_op(|_| unsafe { mlx_sys::mlx_set_default_device(device.c_device) })
    }

    /// Get the device's properties, like Python's `mx.device_info(device)`.
    ///
    /// Every device reports `device_name` and `architecture`. A GPU also reports sizes
    /// in bytes, such as `memory_size` and `max_recommended_working_set_size`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use mlx_rs::{Device, DeviceInfoValue};
    ///
    /// let info = Device::cpu().info()?;
    /// assert!(matches!(info.get("device_name"), Some(DeviceInfoValue::String(_))));
    /// # Ok::<(), mlx_rs::error::Exception>(())
    /// ```
    pub fn info(&self) -> Result<HashMap<String, DeviceInfoValue>> {
        crate::error::ensure_mlx_error_handler();

        // SAFETY: creates an empty device info object, which `DeviceInfo` frees.
        let mut info = DeviceInfo(unsafe { mlx_sys::mlx_device_info_new() });
        // SAFETY: `info` and `self.c_device` are live; MLX fills `info` in place.
        let status = unsafe { mlx_sys::mlx_device_info_get(&mut info.0, self.c_device) };
        check_status(status, "getting device info")?;

        // SAFETY: creates an empty string vector, which `StringVector` frees.
        let mut keys = StringVector(unsafe { mlx_sys::mlx_vector_string_new() });
        // SAFETY: `keys` and `info` are live; MLX fills `keys` in place.
        let status = unsafe { mlx_sys::mlx_device_info_get_keys(&mut keys.0, info.0) };
        check_status(status, "reading device info keys")?;

        // SAFETY: `keys` is a live string vector.
        let len = unsafe { mlx_sys::mlx_vector_string_size(keys.0) };
        let mut properties = HashMap::with_capacity(len);
        for index in 0..len {
            let mut key: *mut c_char = std::ptr::null_mut();
            // SAFETY: `index` is below the vector's length; the string stays owned by `keys`.
            let status = unsafe { mlx_sys::mlx_vector_string_get(&mut key, keys.0, index) };
            check_status(status, "reading a device info key")?;
            let key = non_null(key.cast_const(), "reading a device info key")?;

            let mut is_string = false;
            // SAFETY: `key` is a NUL-terminated string owned by `keys`; `info` is live.
            let status = unsafe { mlx_sys::mlx_device_info_is_string(&mut is_string, info.0, key) };
            check_status(status, "reading a device info value")?;

            let value = if is_string {
                let mut value: *const c_char = std::ptr::null();
                // SAFETY: as above; the returned string stays owned by `info`.
                let status =
                    unsafe { mlx_sys::mlx_device_info_get_string(&mut value, info.0, key) };
                check_status(status, "reading a device info value")?;
                let value = non_null(value, "reading a device info value")?;
                // SAFETY: `value` is a NUL-terminated string owned by `info`, which is live.
                DeviceInfoValue::String(unsafe { owned_string(value) })
            } else {
                let mut value = 0;
                // SAFETY: as above.
                let status = unsafe { mlx_sys::mlx_device_info_get_size(&mut value, info.0, key) };
                check_status(status, "reading a device info value")?;
                DeviceInfoValue::Size(value)
            };

            // SAFETY: `key` is a NUL-terminated string owned by `keys`, which is live.
            properties.insert(unsafe { owned_string(key) }, value);
        }

        Ok(properties)
    }

    fn describe(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        unsafe {
            let mut mlx_str = mlx_sys::mlx_string_new();
            let result = match mlx_sys::mlx_device_tostring(&mut mlx_str as *mut _, self.c_device) {
                SUCCESS => {
                    let ptr = mlx_sys::mlx_string_data(mlx_str);
                    let c_str = CStr::from_ptr(ptr);
                    write!(f, "{}", c_str.to_string_lossy())
                }
                _ => Err(std::fmt::Error),
            };
            mlx_sys::mlx_string_free(mlx_str);
            result
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        let status = unsafe { mlx_sys::mlx_device_free(self.c_device) };
        debug_assert_eq!(status, SUCCESS);
    }
}

impl Default for Device {
    fn default() -> Self {
        Self::try_default().unwrap()
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.describe(f)
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.describe(f)
    }
}

/// Owns an MLX device info object and frees it when dropped.
struct DeviceInfo(mlx_sys::mlx_device_info);

impl Drop for DeviceInfo {
    fn drop(&mut self) {
        // SAFETY: `self.0` is owned by this guard; freeing an empty object is a no-op.
        let _ = unsafe { mlx_sys::mlx_device_info_free(self.0) };
    }
}

/// Owns an MLX string vector and frees it when dropped.
struct StringVector(mlx_sys::mlx_vector_string);

impl Drop for StringVector {
    fn drop(&mut self) {
        // SAFETY: `self.0` is owned by this guard.
        let _ = unsafe { mlx_sys::mlx_vector_string_free(self.0) };
    }
}

#[track_caller]
fn check_status(status: i32, operation: &str) -> Result<()> {
    match status {
        SUCCESS => Ok(()),
        _ => Err(exception_from_status(status, operation)),
    }
}

#[track_caller]
fn non_null(ptr: *const c_char, operation: &str) -> Result<*const c_char> {
    if ptr.is_null() {
        Err(exception_from_status(SUCCESS + 1, operation))
    } else {
        Ok(ptr)
    }
}

/// # Safety
///
/// `ptr` must point to a NUL-terminated string that stays alive for this call.
unsafe fn owned_string(ptr: *const c_char) -> String {
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_values_expose_their_contents() {
        let name = DeviceInfoValue::String("cpu".into());
        let size = DeviceInfoValue::Size(64);
        assert_eq!((name.as_str(), name.as_size()), (Some("cpu"), None));
        assert_eq!((size.as_str(), size.as_size()), (None, Some(64)));
    }

    #[test]
    fn availability_and_counts_match_the_build() {
        assert!(Device::cpu().is_available().unwrap());
        assert_eq!(DeviceType::Cpu.device_count().unwrap(), 1);
        let gpus = DeviceType::Gpu.device_count().unwrap();
        assert_eq!(Device::gpu().is_available().unwrap(), gpus > 0);
        #[cfg(feature = "metal")]
        assert_eq!(gpus, 1);
        #[cfg(not(feature = "metal"))]
        assert_eq!(gpus, 0);
    }

    #[test]
    fn test_fmt() {
        let device = Device::default();
        let description = format!("{device}");
        #[cfg(feature = "metal")]
        assert_eq!(description, "Device(gpu, 0)");
        #[cfg(not(feature = "metal"))]
        assert_eq!(description, "Device(cpu, 0)");
    }

    fn assert_string(info: &HashMap<String, DeviceInfoValue>, key: &str) {
        match info.get(key) {
            Some(DeviceInfoValue::String(value)) => assert!(!value.is_empty(), "{key} is empty"),
            other => panic!("{key}: expected a string, got {other:?}"),
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn gpu_info_has_python_keys() {
        let info = Device::gpu().info().unwrap();

        assert_string(&info, "device_name");
        assert_string(&info, "architecture");
        for key in ["memory_size", "max_recommended_working_set_size"] {
            match info.get(key) {
                Some(DeviceInfoValue::Size(value)) => assert!(*value > 0, "{key} is 0"),
                other => panic!("{key}: expected a size, got {other:?}"),
            }
        }
    }

    #[test]
    fn cpu_info_has_name_and_architecture() {
        let info = Device::cpu().info().unwrap();

        assert_string(&info, "device_name");
        if cfg!(target_arch = "aarch64") {
            assert_eq!(
                info.get("architecture"),
                Some(&DeviceInfoValue::String("arm64".into()))
            );
        }
    }
}
