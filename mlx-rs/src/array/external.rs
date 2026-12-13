//! Arrays over memory that MLX does not allocate.

use std::{
    ffi::c_void,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr::NonNull,
    sync::{Arc, Mutex, PoisonError},
};

use crate::{
    error::{
        ensure_mlx_error_handler, get_and_clear_last_mlx_error, resume_closure_panic,
        set_closure_panic, Exception, ExternalDataError,
    },
    Array, Dtype,
};

impl Array {
    /// Builds an array over memory the caller provides, without copying it when MLX can, and
    /// calls `deleter` once MLX no longer needs the memory.
    ///
    /// The array covers the `shape.iter().product() * dtype size` bytes that start at `data`.
    /// [`Array::from_owned_bytes`] is the safe form for memory a Rust value owns, such as a
    /// writable memory map.
    ///
    /// # When the memory is copied
    ///
    /// MLX offers the memory to its allocator. With the Metal backend the allocator wraps it in a
    /// Metal buffer without copying (`newBufferWithBytesNoCopy`). Apple documents that call for
    /// page-aligned memory from `mmap` or `vm_allocate`, but Metal accepts far more: on macOS
    /// 27.2 it wrapped partial pages, heap memory, read-only pages and ranges starting at any
    /// byte, and refused only empty arrays. When Metal refuses the memory, or MLX was built
    /// without Metal, MLX allocates its own buffer, copies the bytes into it, and calls `deleter`
    /// before this function returns.
    ///
    /// Arrays hand out typed slices of their memory, so mlx-rs copies the same way, into memory
    /// it aligns, when `data` is not a multiple of the element size; MLX never wraps such
    /// memory.
    ///
    /// If the deleter has run by the time this returns, the memory was copied. mlx-c's
    /// documentation of `mlx_array_new_data_managed` and `mlx_array_new_data_managed_payload`, the
    /// C functions behind this one, says the buffer "will be copied". That describes only the
    /// fallback.
    ///
    /// # What MLX does with memory it does not copy
    ///
    /// Since Metal wraps nearly any memory, expect all of this to apply.
    ///
    /// - **It does not write to it.** Once no other handle refers to an array, MLX may store an
    ///   operation's output in that array's buffer instead of allocating a new one (buffer
    ///   donation). Since MLX 0.32.4, donation skips memory MLX does not own, so after
    ///   `let y = x.exp()?; drop(x); y.eval()?;`, `y` gets a buffer of its own. MLX 0.32.2 did
    ///   donate such memory, so the safety requirements below still ask for writable memory.
    /// - **It counts as MLX memory.** The buffer adds to [`active_memory`] and [`peak_memory`],
    ///   and counts toward the memory limit, until MLX releases it.
    /// - **It may wire it.** MLX adds the buffer to its Metal residency set. While a wired limit
    ///   is set ([`set_wired_limit`]) and the buffer fits under it, Metal keeps the whole buffer
    ///   resident: every page is read in and pinned in RAM until the array is released, so a
    ///   memory map stops being paged lazily. Never wrap data that is meant to stay mostly on
    ///   disk, such as MTPLX's 12.8 GB n-gram table, this way.
    ///
    /// # The deleter
    ///
    /// `deleter` runs exactly once:
    ///
    /// - when MLX releases the buffer, which happens after the last array using it is dropped
    ///   and the GPU work reading it has completed;
    /// - before this function returns, if MLX copied the memory;
    /// - before this function returns an error.
    ///
    /// It may run on any thread, including a Metal completion-handler thread, so it must be
    /// `Send + 'static`. It should not call into MLX. It must not panic: a panic is caught before
    /// it reaches MLX. When the deleter ran inside this function, the panic resumes from here;
    /// otherwise it resumes from the next mlx-rs call on the thread that ran the deleter, or
    /// never if that thread makes none.
    ///
    /// # Errors
    ///
    /// - [`ExternalDataError::NegativeDimension`] if a dimension of `shape` is negative.
    /// - [`ExternalDataError::ShapeTooLarge`] if `shape` has more than `i32::MAX` dimensions or
    ///   its byte size overflows `usize`.
    /// - [`ExternalDataError::Exception`] if MLX fails, for example when it runs out of memory
    ///   while copying.
    ///
    /// # Safety
    ///
    /// - `data` must point to at least as many bytes as the array covers, valid for reads and
    ///   writes until `deleter` runs. Metal wraps read-only memory too; MLX releases before
    ///   0.32.4 could write to it through buffer donation, which then crashed the process.
    /// - Nothing but MLX may read or write those bytes from the call until `deleter` runs.
    /// - For [`Dtype::Bool`], every byte must be 0 or 1.
    ///
    /// # Example
    ///
    /// Several arrays can share one writable memory map, each over its own byte range, when
    /// each deleter keeps the map alive. The sketch uses `memmap2`, which mlx-rs does not depend
    /// on:
    ///
    /// ```text
    /// let mut map = unsafe { memmap2::MmapOptions::new().map_copy(&file)? };
    /// let base = map.as_mut_ptr();
    /// let map = Arc::new(map);
    /// let keep = Arc::clone(&map);
    /// let data = NonNull::new(unsafe { base.add(offset) }).unwrap().cast();
    /// // SAFETY: bytes offset..offset + nbytes of the map are writable and nothing else
    /// // touches them while the array lives. `offset` is a multiple of the page size, as Apple
    /// // documents Metal's no-copy buffers to need.
    /// let array = unsafe { Array::from_external_data(data, &shape, dtype, move || drop(keep))? };
    /// ```
    ///
    /// [`active_memory`]: crate::memory::active_memory
    /// [`peak_memory`]: crate::memory::peak_memory
    /// [`set_wired_limit`]: crate::memory::set_wired_limit
    pub unsafe fn from_external_data<D>(
        data: NonNull<c_void>,
        shape: &[i32],
        dtype: Dtype,
        deleter: D,
    ) -> Result<Array, ExternalDataError>
    where
        D: FnOnce() + Send + 'static,
    {
        let layout = match external_layout(shape, dtype) {
            Ok(layout) => layout,
            Err(error) => {
                deleter();
                return Err(error);
            }
        };
        if !(data.as_ptr() as usize).is_multiple_of(layout.itemsize) {
            // SAFETY: the caller guarantees the bytes at `data`.
            let copied = unsafe { copy_aligned(data, shape, &layout, dtype) };
            deleter();
            return copied;
        }
        let dim = layout.dim;

        let payload = Arc::new(ExternalPayload {
            deleter: Mutex::new(Some(deleter)),
        });
        let handed_over = Arc::into_raw(Arc::clone(&payload));

        ensure_mlx_error_handler();
        // SAFETY: the caller guarantees `data`; `shape` outlives the call and holds `dim`
        // elements; MLX passes `handed_over` back to `release_external::<D>` at most once.
        let c_array = unsafe {
            mlx_sys::mlx_array_new_data_managed_payload(
                data.as_ptr(),
                shape.as_ptr(),
                dim,
                dtype.into(),
                handed_over.cast_mut().cast(),
                Some(release_external::<D>),
            )
        };

        if c_array.ctx.is_null() {
            let error = get_and_clear_last_mlx_error()
                .map(Exception::from)
                .unwrap_or_else(|| {
                    Exception::custom("MLX could not build an array over external memory")
                });
            // When MLX fails it either threw before building the array, and never calls
            // `release_external`, or built and destroyed one, which already called it. Whoever
            // takes the deleter first runs it.
            if let Some(deleter) = payload.take() {
                // SAFETY: MLX never called `release_external`, so the reference handed over is
                // still ours to drop.
                drop(unsafe { Arc::from_raw(handed_over) });
                deleter();
            }
            resume_closure_panic();
            return Err(error.into());
        }

        // SAFETY: `c_array` is a new handle that nothing else owns.
        let array = unsafe { Array::from_ptr(c_array) };
        resume_closure_panic();
        Ok(array)
    }

    /// Builds an array over bytes a Rust value owns, without copying them when MLX can, and
    /// drops the owner once MLX no longer needs them.
    ///
    /// The array covers the `shape.iter().product() * dtype size` bytes of `owner.as_mut()` that
    /// start at `byte_offset`. `owner` is moved to the heap before its bytes are read, so they may
    /// live inside it. A writable memory map such as `memmap2::MmapMut`, from `map_mut` or
    /// `map_copy`, keeps the file mapped for as long as MLX uses it.
    ///
    /// The range is used in place when Metal accepts it, which it does for page-aligned memory
    /// and, in practice, for nearly any other. It is copied, and `owner` dropped before this
    /// returns, when Metal refuses it (as it does empty ranges), the build has no Metal, or the
    /// range does not start at a multiple of the element size; see
    /// [`Array::from_external_data`]. For a memory map, map from a file offset that is a multiple
    /// of the page size (16 KiB on Apple silicon) and pass `byte_offset` 0 or another multiple
    /// of it: that is the layout Apple documents Metal's no-copy buffers to need.
    ///
    /// MLX may write to the range, counts it as its own memory, and may wire it in RAM; read
    /// [`Array::from_external_data`] before using this for large mappings. A `map_copy` mapping
    /// keeps MLX's writes out of the file; a `map_mut` one lets them reach it.
    ///
    /// `owner` is dropped exactly once, on the thread that releases the buffer, which can be a
    /// Metal completion-handler thread, so its `Drop` should not call into MLX.
    ///
    /// # Errors
    ///
    /// The owner is dropped before any error is returned.
    ///
    /// - [`ExternalDataError::NegativeDimension`] and [`ExternalDataError::ShapeTooLarge`] as for
    ///   [`Array::from_external_data`].
    /// - [`ExternalDataError::OutOfBounds`] if the range does not fit in `owner.as_mut()`.
    /// - [`ExternalDataError::InvalidBool`] if `dtype` is [`Dtype::Bool`] and a byte of the range
    ///   is neither 0 nor 1.
    /// - [`ExternalDataError::Exception`] if MLX fails.
    ///
    /// # Example
    ///
    /// ```rust
    /// use mlx_rs::{Array, Dtype};
    ///
    /// let bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
    ///     .iter()
    ///     .flat_map(|value| value.to_ne_bytes())
    ///     .collect();
    /// // The array uses the `Vec`'s bytes in place when Metal accepts them, and drops the `Vec`
    /// // when MLX releases them.
    /// let array = Array::from_owned_bytes(bytes, 0, &[3], Dtype::Float32).unwrap();
    /// assert_eq!(array.as_slice::<f32>(), &[1.0, 2.0, 3.0]);
    /// ```
    pub fn from_owned_bytes<O>(
        owner: O,
        byte_offset: usize,
        shape: &[i32],
        dtype: Dtype,
    ) -> Result<Array, ExternalDataError>
    where
        O: AsMut<[u8]> + Send + 'static,
    {
        let nbytes = external_layout(shape, dtype)?.nbytes;
        let mut owner = HeapOwner::new(owner);

        // SAFETY: `owner` holds the only pointer to its value, and this borrow ends before the
        // value is touched again, when the deleter drops it.
        let bytes = unsafe { owner.bytes() };
        let len = bytes.len();
        let end = byte_offset.checked_add(nbytes);
        let range = match end {
            Some(end) if end <= len => &mut bytes[byte_offset..end],
            _ => {
                return Err(ExternalDataError::OutOfBounds {
                    start: byte_offset,
                    end: end.unwrap_or(usize::MAX),
                    len,
                })
            }
        };
        if dtype == Dtype::Bool {
            if let Some(offset) = range.iter().position(|&byte| byte > 1) {
                return Err(ExternalDataError::InvalidBool { offset });
            }
        }
        let data = NonNull::from(range).cast::<c_void>();

        // SAFETY: `data` points to the `nbytes` requested, inside the owner's `&mut [u8]`, so
        // they are valid for reads and writes until the deleter drops the owner. Nothing else
        // can reach them: the owner is reachable only through the deleter. Bool data was
        // checked above.
        unsafe { Self::from_external_data(data, shape, dtype, move || drop(owner)) }
    }
}

/// The payload MLX passes back to [`release_external`]. The constructor keeps a second
/// reference while it runs, so whichever side takes the deleter first runs it.
struct ExternalPayload<D> {
    deleter: Mutex<Option<D>>,
}

impl<D> ExternalPayload<D> {
    fn take(&self) -> Option<D> {
        self.deleter
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

/// Called by MLX, at most once, when it no longer needs the memory.
extern "C" fn release_external<D>(payload: *mut c_void)
where
    D: FnOnce() + Send + 'static,
{
    // SAFETY: `payload` is the reference `from_external_data` handed to MLX with this function
    // as its destructor.
    let payload = unsafe { Arc::from_raw(payload.cast_const().cast::<ExternalPayload<D>>()) };
    if let Some(deleter) = payload.take() {
        if let Err(panic) = catch_unwind(AssertUnwindSafe(deleter)) {
            set_closure_panic(panic);
        }
    }
}

/// The sizes of an array over external memory.
struct Layout {
    /// The rank, as MLX takes it.
    dim: i32,
    /// The size of one element in bytes, which is also the alignment typed slices need.
    itemsize: usize,
    /// The size of the array in bytes.
    nbytes: usize,
}

/// Checks `shape` and returns the sizes of an array of that shape and `dtype`.
fn external_layout(shape: &[i32], dtype: Dtype) -> Result<Layout, ExternalDataError> {
    let dim = i32::try_from(shape.len()).map_err(|_| ExternalDataError::ShapeTooLarge)?;
    let lengths = shape
        .iter()
        .enumerate()
        .map(|(axis, &dim)| {
            usize::try_from(dim).map_err(|_| ExternalDataError::NegativeDimension { axis, dim })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // SAFETY: `mlx_dtype_size` only reads its argument, a valid dtype.
    let itemsize = unsafe { mlx_sys::mlx_dtype_size(dtype.into()) };
    let nbytes = lengths
        .into_iter()
        .try_fold(itemsize, usize::checked_mul)
        .ok_or(ExternalDataError::ShapeTooLarge)?;
    Ok(Layout {
        dim,
        itemsize,
        nbytes,
    })
}

/// Copies an array's bytes from `data`, which is not aligned for its element type, into a new
/// array, through memory aligned for every element type.
///
/// # Safety
///
/// `data` must point to `layout.nbytes` readable bytes.
unsafe fn copy_aligned(
    data: NonNull<c_void>,
    shape: &[i32],
    layout: &Layout,
    dtype: Dtype,
) -> Result<Array, ExternalDataError> {
    let mut aligned = Vec::<u64>::with_capacity(layout.nbytes.div_ceil(8));
    // SAFETY: the caller guarantees the source bytes, and `aligned`'s fresh allocation holds at
    // least `nbytes` bytes that cannot overlap them.
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr().cast::<u8>(),
            aligned.as_mut_ptr().cast::<u8>(),
            layout.nbytes,
        );
    }
    ensure_mlx_error_handler();
    // SAFETY: the first `nbytes` bytes of `aligned` are initialized and MLX only reads, and
    // copies, those; `shape` holds `dim` elements.
    let c_array = unsafe {
        mlx_sys::mlx_array_new_data(
            aligned.as_ptr().cast(),
            shape.as_ptr(),
            layout.dim,
            dtype.into(),
        )
    };
    if c_array.ctx.is_null() {
        let error = get_and_clear_last_mlx_error()
            .map(Exception::from)
            .unwrap_or_else(|| Exception::custom("MLX could not copy an array"));
        return Err(error.into());
    }
    // SAFETY: `c_array` is a new handle that nothing else owns.
    Ok(unsafe { Array::from_ptr(c_array) })
}

/// An owner moved to the heap and held through a raw pointer, so that moving the holder, as
/// the deleter closure does, never invalidates pointers into bytes stored inside the owner.
struct HeapOwner<O>(NonNull<O>);

// SAFETY: `HeapOwner` owns its `O` like a `Box<O>` does.
unsafe impl<O: Send> Send for HeapOwner<O> {}

impl<O: AsMut<[u8]>> HeapOwner<O> {
    fn new(owner: O) -> Self {
        Self(NonNull::from(Box::leak(Box::new(owner))))
    }

    /// # Safety
    ///
    /// The returned borrow must end before the owner is used again or dropped.
    unsafe fn bytes<'a>(&mut self) -> &'a mut [u8]
    where
        O: 'a,
    {
        // SAFETY: the pointer came from `Box::leak` and the caller keeps the borrow exclusive.
        unsafe { (*self.0.as_ptr()).as_mut() }
    }
}

impl<O> Drop for HeapOwner<O> {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `Box::leak` in `new` and is reclaimed only here.
        drop(unsafe { Box::from_raw(self.0.as_ptr()) });
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::{Duration, Instant},
    };

    use super::*;

    fn page_size() -> usize {
        // SAFETY: `sysconf` only reads a system value.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size).expect("page size")
    }

    /// Writable anonymous memory, page-aligned, that counts its own unmapping.
    struct AnonymousPages {
        ptr: NonNull<u8>,
        len: usize,
        unmapped: Arc<AtomicUsize>,
    }

    // SAFETY: the mapping is owned by this value alone.
    unsafe impl Send for AnonymousPages {}
    // SAFETY: a shared reference exposes no access to the mapped bytes.
    unsafe impl Sync for AnonymousPages {}

    impl AnonymousPages {
        fn new(len: usize, unmapped: &Arc<AtomicUsize>) -> Self {
            // SAFETY: a fresh private anonymous mapping aliases nothing.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_ANON | libc::MAP_PRIVATE,
                    -1,
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
            Self {
                ptr: NonNull::new(ptr.cast()).expect("mmap returned null"),
                len,
                unmapped: Arc::clone(unmapped),
            }
        }

        fn address(&self) -> usize {
            self.ptr.as_ptr() as usize
        }
    }

    impl AsMut<[u8]> for AnonymousPages {
        fn as_mut(&mut self) -> &mut [u8] {
            // SAFETY: the mapping is `len` writable bytes, borrowed through `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    impl Drop for AnonymousPages {
        fn drop(&mut self) {
            // SAFETY: the mapping was made in `new` and is unmapped only here.
            let status = unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
            assert_eq!(status, 0, "munmap failed");
            self.unmapped.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Heap bytes that count their own release.
    struct CountedBytes {
        bytes: Vec<u8>,
        dropped: Arc<AtomicUsize>,
    }

    impl AsMut<[u8]> for CountedBytes {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.bytes
        }
    }

    impl Drop for CountedBytes {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn write_f32(bytes: &mut [u8], values: impl IntoIterator<Item = f32>) {
        for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
    }

    /// MLX releases a buffer the GPU read from a completion handler, slightly after `eval`
    /// returns, so wait for the count instead of reading it once.
    fn wait_for(counter: &AtomicUsize, expected: usize) -> usize {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let value = counter.load(Ordering::SeqCst);
            if value == expected || Instant::now() > deadline {
                return value;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    #[cfg(feature = "metal")]
    fn page_aligned_bytes_are_not_copied() {
        let unmapped = Arc::new(AtomicUsize::new(0));
        let mut pages = AnonymousPages::new(2 * page_size(), &unmapped);
        let len = pages.len / 4;
        write_f32(pages.as_mut(), (0..len).map(|i| i as f32));
        let address = pages.address();

        let array =
            Array::from_owned_bytes(pages, 0, &[len as i32], Dtype::Float32).expect("array");
        assert_eq!(
            unmapped.load(Ordering::SeqCst),
            0,
            "MLX copied page-aligned memory"
        );
        let values = array.as_slice::<f32>();
        assert_eq!(
            values.as_ptr() as usize,
            address,
            "array data is not the given memory"
        );
        assert_eq!(values[len - 1], (len - 1) as f32);

        // The GPU reads the memory in place.
        let doubled = array.add(&array).expect("add");
        doubled.eval().expect("eval");
        assert_eq!(doubled.as_slice::<f32>()[len - 1], 2.0 * (len - 1) as f32);
        assert_eq!(unmapped.load(Ordering::SeqCst), 0);

        drop(array);
        drop(doubled);
        assert_eq!(
            wait_for(&unmapped, 1),
            1,
            "the owner was not dropped exactly once"
        );
    }

    #[test]
    #[cfg(feature = "metal")]
    fn donation_leaves_external_memory_alone() {
        let unmapped = Arc::new(AtomicUsize::new(0));
        let mut pages = AnonymousPages::new(page_size(), &unmapped);
        let len = pages.len / 4;
        write_f32(pages.as_mut(), (0..len).map(|_| 0.0));
        let address = pages.address();

        let x = Array::from_owned_bytes(pages, 0, &[len as i32], Dtype::Float32).expect("array");
        let y = x.exp().expect("exp");
        drop(x);
        y.eval().expect("eval");

        // MLX 0.32.4 donates only memory it owns, so `x`'s pages are released untouched.
        let values = y.as_slice::<f32>();
        assert_ne!(
            values.as_ptr() as usize,
            address,
            "MLX wrote into the external buffer"
        );
        assert!(values.iter().all(|&value| value == 1.0));
        assert_eq!(wait_for(&unmapped, 1), 1, "the owner was not dropped once");
        drop(y);
    }

    #[test]
    fn misaligned_bytes_are_copied_and_released_at_once() {
        let dropped = Arc::new(AtomicUsize::new(0));
        let mut bytes = vec![0u8; 1 + 4 * 4];
        write_f32(&mut bytes[1..], [1.0, 2.0, 3.0, 4.0]);
        let address = bytes.as_ptr() as usize + 1;
        let owner = CountedBytes {
            bytes,
            dropped: Arc::clone(&dropped),
        };

        let array = Array::from_owned_bytes(owner, 1, &[2, 2], Dtype::Float32).expect("array");
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "the copy did not release the owner"
        );
        let values = array.as_slice::<f32>();
        assert_ne!(values.as_ptr() as usize, address);
        assert_eq!(values, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(array.shape(), &[2, 2]);
    }

    #[test]
    #[cfg(not(feature = "metal"))]
    fn without_metal_page_aligned_bytes_are_copied() {
        let unmapped = Arc::new(AtomicUsize::new(0));
        let pages = AnonymousPages::new(page_size(), &unmapped);
        let len = pages.len / 4;
        let array =
            Array::from_owned_bytes(pages, 0, &[len as i32], Dtype::Float32).expect("array");
        assert_eq!(unmapped.load(Ordering::SeqCst), 1);
        assert_eq!(array.size(), len);
    }

    #[test]
    fn arrays_share_one_mapping_through_their_deleters() {
        let unmapped = Arc::new(AtomicUsize::new(0));
        let page = page_size();
        let mut pages = AnonymousPages::new(2 * page, &unmapped);
        write_f32(pages.as_mut(), std::iter::repeat(7.0));
        let base = pages.ptr;
        let pages = Arc::new(pages);

        let arrays: Vec<Array> = (0..2)
            .map(|index| {
                let keep = Arc::clone(&pages);
                // SAFETY: page `index` lies inside the mapping, which `keep` holds until the
                // deleter runs, and nothing else touches it.
                let data = unsafe { NonNull::new_unchecked(base.as_ptr().add(index * page)) };
                unsafe {
                    Array::from_external_data(
                        data.cast(),
                        &[(page / 4) as i32],
                        Dtype::Float32,
                        move || drop(keep),
                    )
                }
                .expect("array")
            })
            .collect();
        drop(pages);

        for array in &arrays {
            assert!(array.as_slice::<f32>().iter().all(|&value| value == 7.0));
        }
        #[cfg(feature = "metal")]
        {
            assert_eq!(
                arrays[1].as_slice::<f32>().as_ptr() as usize,
                base.as_ptr() as usize + page
            );
            assert_eq!(unmapped.load(Ordering::SeqCst), 0);
        }
        drop(arrays);
        assert_eq!(wait_for(&unmapped, 1), 1);
    }

    #[test]
    fn errors_release_the_memory() {
        let ran = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&ran);
        // SAFETY: the shape is rejected before `data` is read.
        let result = unsafe {
            Array::from_external_data(NonNull::dangling(), &[2, -2], Dtype::Float32, move || {
                counter.fetch_add(1, Ordering::SeqCst);
            })
        };
        assert_eq!(
            result.err(),
            Some(ExternalDataError::NegativeDimension { axis: 1, dim: -2 })
        );
        assert_eq!(ran.load(Ordering::SeqCst), 1);

        let owner = |len| CountedBytes {
            bytes: vec![0; len],
            dropped: Arc::clone(&ran),
        };
        assert_eq!(
            Array::from_owned_bytes(owner(8), 4, &[2], Dtype::Float32).err(),
            Some(ExternalDataError::OutOfBounds {
                start: 4,
                end: 12,
                len: 8
            })
        );
        assert_eq!(
            Array::from_owned_bytes(owner(8), usize::MAX, &[1], Dtype::Int8).err(),
            Some(ExternalDataError::OutOfBounds {
                start: usize::MAX,
                end: usize::MAX,
                len: 8
            })
        );
        assert_eq!(
            Array::from_owned_bytes(owner(4), 0, &[i32::MAX, i32::MAX, i32::MAX], Dtype::Float64)
                .err(),
            Some(ExternalDataError::ShapeTooLarge)
        );
        assert_eq!(ran.load(Ordering::SeqCst), 4);

        let mut bools = owner(3);
        bools.bytes.copy_from_slice(&[1, 0, 2]);
        assert_eq!(
            Array::from_owned_bytes(bools, 0, &[3], Dtype::Bool).err(),
            Some(ExternalDataError::InvalidBool { offset: 2 })
        );
        assert_eq!(ran.load(Ordering::SeqCst), 5);

        let mut bools = owner(3);
        bools.bytes.copy_from_slice(&[1, 0, 1]);
        let array = Array::from_owned_bytes(bools, 0, &[3], Dtype::Bool).expect("bool array");
        assert_eq!(array.as_slice::<bool>(), &[true, false, true]);
    }

    #[test]
    fn a_deleter_panic_during_the_copy_resumes_from_the_constructor() {
        // MLX copies empty arrays, so it runs the deleter inside its constructor; misaligned
        // data is copied, and the deleter run, by mlx-rs itself.
        for (offset, shape) in [(0, [0]), (1, [2])] {
            let mut owner = HeapOwner::new(vec![0u8; 9]);
            // SAFETY: the borrow ends here; only MLX touches the bytes until the deleter runs.
            let base = NonNull::from(unsafe { owner.bytes() }).cast::<u8>();

            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: bytes `offset..offset + 8` of the owner's `Vec` are writable and
                // untouched elsewhere.
                unsafe {
                    Array::from_external_data(
                        NonNull::new_unchecked(base.as_ptr().add(offset)).cast(),
                        &shape,
                        Dtype::Float32,
                        move || {
                            drop(owner);
                            panic!("deleter panic");
                        },
                    )
                }
            }));
            let panic = result.expect_err("the deleter's panic did not resume");
            assert_eq!(
                panic.downcast_ref::<&str>(),
                Some(&"deleter panic"),
                "{shape:?}"
            );
        }

        // No stale panic or MLX error is left for the next call.
        let next = Array::from_slice(&[1.0f32], &[1]).add(Array::from_f32(1.0));
        assert_eq!(next.expect("add").as_slice::<f32>(), &[2.0]);
    }
}
