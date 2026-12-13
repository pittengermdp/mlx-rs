//! Where an evaluated array's data lives, for code that hands MLX's buffers to Metal itself.

use std::{ffi::c_void, marker::PhantomData, ptr::NonNull};

use crate::{
    error::{ensure_mlx_error_handler, exception_from_status, ArrayBufferError, Result},
    utils::SUCCESS,
    Array,
};

/// How far evaluation of an array has got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalStatus {
    /// Not evaluated yet; the array has no memory.
    Unscheduled,

    /// Scheduled: the memory is allocated, but the computation writing it may still run.
    Evaluated,

    /// The data is ready to read.
    Available,
}

/// Where an evaluated array's data lives, read by [`Array::buffer_info`].
///
/// The values describe the array at the time of the call; the borrow keeps the array, and so
/// its buffer, alive while this exists. A raw pointer copied out of it is valid only while
/// some array still uses the buffer.
#[derive(Debug, Clone, Copy)]
pub struct ArrayBuffer<'a> {
    status: EvalStatus,
    buffer: NonNull<c_void>,
    offset: i64,
    data_size: usize,
    buffer_len: usize,
    donatable: bool,
    data_holders: usize,
    array: PhantomData<&'a Array>,
}

impl ArrayBuffer<'_> {
    /// [`EvalStatus::Evaluated`] while the computation writing the data may still run, then
    /// [`EvalStatus::Available`].
    pub fn status(&self) -> EvalStatus {
        self.status
    }

    /// The allocator's buffer handle. With the Metal backend this is the `MTL::Buffer*`
    /// (an `id<MTLBuffer>`) holding the data; without Metal it is the CPU allocator's handle.
    pub fn buffer(&self) -> NonNull<c_void> {
        self.buffer
    }

    /// Byte offset of the array's first element in [`buffer`](Self::buffer). Views such as
    /// slices share their parent's buffer at a non-zero offset.
    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// Number of elements the array's data spans in the buffer, which can exceed
    /// [`Array::size`] for broadcast or strided views.
    pub fn data_size(&self) -> usize {
        self.data_size
    }

    /// Length in bytes of the allocation behind [`buffer`](Self::buffer), which MLX may round
    /// up past the array's own size.
    pub fn buffer_len(&self) -> usize {
        self.buffer_len
    }

    /// Whether MLX may reuse this memory for an operation's output: true when this array
    /// handle is the only reference to the array and to its memory.
    ///
    /// MLX keeps the outputs of GPU work alive until the command buffer that computed them
    /// completes, a moment after they become available, so right after evaluation this, and
    /// [`data_holders`](Self::data_holders), can still count those references.
    pub fn is_donatable(&self) -> bool {
        self.donatable
    }

    /// Number of references to this memory, counting views and, briefly after evaluation,
    /// those of the GPU work that computed it.
    pub fn data_holders(&self) -> usize {
        self.data_holders
    }
}

impl Array {
    /// Returns how far evaluation of this array has got, without evaluating it.
    pub fn eval_status(&self) -> Result<EvalStatus> {
        Ok(self.read_buffer_info()?.0)
    }

    /// Returns the buffer that holds this array's data and its byte offset in it, for code
    /// that binds MLX's memory into its own Metal command encoders.
    ///
    /// The buffer exists only after evaluation: call [`eval`](Array::eval) (or
    /// [`async_eval`](crate::transforms::async_eval)) first. After `async_eval` the status
    /// can be [`EvalStatus::Evaluated`], meaning the GPU may still be writing the data;
    /// ordering any reads after that work is up to the caller.
    ///
    /// The buffer belongs to MLX: do not release it, and do not write to it while another
    /// array may read it. Treat the values as a snapshot; MLX can donate the memory to a later
    /// operation's output once no other array refers to it.
    ///
    /// # Errors
    ///
    /// [`ArrayBufferError::NotEvaluated`] if the array has no memory yet, or
    /// [`ArrayBufferError::Exception`] if MLX fails.
    ///
    /// ```rust
    /// use mlx_rs::Array;
    ///
    /// let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4]);
    /// let info = a.buffer_info().unwrap();
    /// assert_eq!(info.offset(), 0);
    /// assert!(info.buffer_len() >= 16);
    /// ```
    pub fn buffer_info(&self) -> std::result::Result<ArrayBuffer<'_>, ArrayBufferError> {
        let (status, info) = self.read_buffer_info()?;
        let buffer = match NonNull::new(info.buffer) {
            Some(buffer) if status != EvalStatus::Unscheduled => buffer,
            _ => return Err(ArrayBufferError::NotEvaluated),
        };
        let data_holders = usize::try_from(info.data_use_count).map_err(|_| {
            crate::error::Exception::custom(format!(
                "MLX reported {} holders of an array's data",
                info.data_use_count
            ))
        })?;
        Ok(ArrayBuffer {
            status,
            buffer,
            offset: info.offset,
            data_size: info.data_size,
            buffer_len: info.buffer_size,
            donatable: info.donatable,
            data_holders,
            array: PhantomData,
        })
    }

    fn read_buffer_info(&self) -> Result<(EvalStatus, mlx_sys::mlx_sys_array_buffer_info)> {
        ensure_mlx_error_handler();
        // SAFETY: an all-zero struct of integers, a null pointer and `false` is valid.
        let mut info: mlx_sys::mlx_sys_array_buffer_info = unsafe { std::mem::zeroed() };
        // SAFETY: `self` is a live array handle and `info` a valid out-parameter.
        let status = unsafe { mlx_sys::mlx_sys_array_buffer_info_get(&mut info, self.as_ptr()) };
        if status != SUCCESS {
            return Err(exception_from_status(status, "reading an array's buffer"));
        }
        let eval_status = match info.status {
            mlx_sys::mlx_sys_array_status__MLX_SYS_ARRAY_UNSCHEDULED => EvalStatus::Unscheduled,
            mlx_sys::mlx_sys_array_status__MLX_SYS_ARRAY_EVALUATED => EvalStatus::Evaluated,
            mlx_sys::mlx_sys_array_status__MLX_SYS_ARRAY_AVAILABLE => EvalStatus::Available,
            other => {
                return Err(crate::error::Exception::custom(format!(
                    "MLX reported unknown array status {other}"
                )))
            }
        };
        Ok((eval_status, info))
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::ops::indexing::IndexOp;

    /// Reads `array`'s buffer until `settled` holds, as it does once MLX drops the references
    /// its GPU work keeps for a moment after evaluation, or five seconds pass.
    fn settled_info(array: &Array, settled: impl Fn(&ArrayBuffer<'_>) -> bool) -> ArrayBuffer<'_> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let info = array.buffer_info().unwrap();
            if settled(&info) || Instant::now() > deadline {
                return info;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn evaluated_arrays_report_their_buffer() {
        let a = Array::from_iter(0..8, &[8]).as_type::<f32>().unwrap();
        assert_eq!(a.eval_status().unwrap(), EvalStatus::Unscheduled);
        assert_eq!(a.buffer_info().unwrap_err(), ArrayBufferError::NotEvaluated);

        a.eval().unwrap();
        let info = settled_info(&a, |info| info.is_donatable());
        assert_eq!(info.status(), EvalStatus::Available);
        assert_eq!(info.offset(), 0);
        assert_eq!(info.data_size(), 8);
        assert!(info.buffer_len() >= 8 * 4, "{}", info.buffer_len());
        assert!(info.is_donatable());
        assert_eq!(info.data_holders(), 1);
        let parent = info.buffer();

        // A slice is a view: same buffer, offset in bytes.
        let tail = a.index(2..);
        tail.eval().unwrap();
        let view = settled_info(&tail, |info| info.data_holders() == 2);
        assert_eq!(view.buffer(), parent);
        assert_eq!(view.offset(), 2 * 4);
        assert_eq!(view.data_size(), 6);
        assert_eq!(view.data_holders(), 2);
        assert!(!a.buffer_info().unwrap().is_donatable());

        let handle = tail.clone();
        assert!(!handle.buffer_info().unwrap().is_donatable());
    }

    #[test]
    #[cfg(feature = "metal")]
    fn the_metal_buffer_holds_the_data() {
        use std::ffi::CStr;

        let a = Array::from_slice(&[1.5f32, 2.5, 3.5], &[3]);
        let info = a.buffer_info().unwrap();
        let object = info.buffer().as_ptr();

        // SAFETY: `object` is a live MTLBuffer while `a` lives; the selectors exist on every
        // MTLBuffer and take no arguments.
        unsafe {
            let class_name = CStr::from_ptr(object_getClassName(object));
            let name = class_name.to_string_lossy();
            assert!(name.contains("Buffer"), "{name}");
            let contents_selector = sel_registerName(c"contents".as_ptr());
            let contents: extern "C" fn(*mut c_void, *const c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let base = contents(object, contents_selector).cast::<u8>();
            let first = base.add(info.offset() as usize).cast::<f32>();
            assert_eq!(first, a.as_slice::<f32>().as_ptr().cast_mut());
        }
    }

    #[cfg(feature = "metal")]
    #[link(name = "objc")]
    extern "C" {
        fn object_getClassName(object: *mut c_void) -> *const std::ffi::c_char;
        fn sel_registerName(name: *const std::ffi::c_char) -> *const c_void;
        fn objc_msgSend();
    }
}
