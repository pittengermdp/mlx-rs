//! Element-wise bitwise operations on integer and boolean arrays.

use crate::{error::Result, utils::guard::Guarded, Array, Stream};

impl Array {
    /// Element-wise bitwise NOT of an integer or boolean array.
    ///
    /// For booleans this is logical NOT. MLX rejects floating-point arrays.
    ///
    /// ```rust
    /// use mlx_rs::Array;
    ///
    /// let inverted = Array::from_slice(&[0u8, 0x0f], &[2]).bitwise_invert().unwrap();
    /// assert_eq!(inverted.as_slice::<u8>(), &[0xff, 0xf0]);
    /// ```
    pub fn bitwise_invert(&self) -> Result<Array> {
        let stream = Stream::thread_local_or_default();
        Array::try_from_op(|res| unsafe {
            mlx_sys::mlx_bitwise_invert(res, self.as_ptr(), stream.as_ref().as_ptr())
        })
    }

    /// Element-wise `self << shift`, with broadcasting and type promotion.
    ///
    /// ```rust
    /// use mlx_rs::Array;
    ///
    /// let shifted = Array::from_slice(&[1u32, 3], &[2])
    ///     .left_shift(Array::from_slice(&[4u32, 1], &[2]))
    ///     .unwrap();
    /// assert_eq!(shifted.as_slice::<u32>(), &[16, 6]);
    /// ```
    pub fn left_shift(&self, shift: impl AsRef<Array>) -> Result<Array> {
        let stream = Stream::thread_local_or_default();
        Array::try_from_op(|res| unsafe {
            mlx_sys::mlx_left_shift(
                res,
                self.as_ptr(),
                shift.as_ref().as_ptr(),
                stream.as_ref().as_ptr(),
            )
        })
    }

    /// Element-wise `self >> shift`, with broadcasting and type promotion.
    ///
    /// Signed integers shift arithmetically, keeping their sign.
    ///
    /// ```rust
    /// use mlx_rs::Array;
    ///
    /// let shifted = Array::from_slice(&[16i32, -16], &[2])
    ///     .right_shift(Array::from_int(2))
    ///     .unwrap();
    /// assert_eq!(shifted.as_slice::<i32>(), &[4, -4]);
    /// ```
    pub fn right_shift(&self, shift: impl AsRef<Array>) -> Result<Array> {
        let stream = Stream::thread_local_or_default();
        Array::try_from_op(|res| unsafe {
            mlx_sys::mlx_right_shift(
                res,
                self.as_ptr(),
                shift.as_ref().as_ptr(),
                stream.as_ref().as_ptr(),
            )
        })
    }
}

/// Element-wise bitwise AND of two integer or boolean arrays, with broadcasting and type
/// promotion.
///
/// ```rust
/// use mlx_rs::{ops::bitwise_and, Array};
///
/// let a = Array::from_slice(&[0b1100u8, 0b1010], &[2]);
/// let b = Array::from_slice(&[0b1010u8, 0b0110], &[2]);
/// assert_eq!(bitwise_and(&a, &b).unwrap().as_slice::<u8>(), &[0b1000, 0b0010]);
/// ```
pub fn bitwise_and(a: impl AsRef<Array>, b: impl AsRef<Array>) -> Result<Array> {
    let stream = Stream::thread_local_or_default();
    Array::try_from_op(|res| unsafe {
        mlx_sys::mlx_bitwise_and(
            res,
            a.as_ref().as_ptr(),
            b.as_ref().as_ptr(),
            stream.as_ref().as_ptr(),
        )
    })
}

/// Element-wise bitwise OR of two integer or boolean arrays, with broadcasting and type
/// promotion.
///
/// ```rust
/// use mlx_rs::{ops::bitwise_or, Array};
///
/// let a = Array::from_slice(&[0b1100u8, 0b1010], &[2]);
/// let b = Array::from_slice(&[0b1010u8, 0b0110], &[2]);
/// assert_eq!(bitwise_or(&a, &b).unwrap().as_slice::<u8>(), &[0b1110, 0b1110]);
/// ```
pub fn bitwise_or(a: impl AsRef<Array>, b: impl AsRef<Array>) -> Result<Array> {
    let stream = Stream::thread_local_or_default();
    Array::try_from_op(|res| unsafe {
        mlx_sys::mlx_bitwise_or(
            res,
            a.as_ref().as_ptr(),
            b.as_ref().as_ptr(),
            stream.as_ref().as_ptr(),
        )
    })
}

/// Element-wise bitwise XOR of two integer or boolean arrays, with broadcasting and type
/// promotion.
///
/// ```rust
/// use mlx_rs::{ops::bitwise_xor, Array};
///
/// let a = Array::from_slice(&[0b1100u8, 0b1010], &[2]);
/// let b = Array::from_slice(&[0b1010u8, 0b0110], &[2]);
/// assert_eq!(bitwise_xor(&a, &b).unwrap().as_slice::<u8>(), &[0b0110, 0b1100]);
/// ```
pub fn bitwise_xor(a: impl AsRef<Array>, b: impl AsRef<Array>) -> Result<Array> {
    let stream = Stream::thread_local_or_default();
    Array::try_from_op(|res| unsafe {
        mlx_sys::mlx_bitwise_xor(
            res,
            a.as_ref().as_ptr(),
            b.as_ref().as_ptr(),
            stream.as_ref().as_ptr(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitwise_operations_match_rust() {
        let a = Array::from_slice(&[0xf0f0_u32, 0x1234, u32::MAX], &[3]);
        let b = Array::from_slice(&[0x0ff0_u32, 0xffff, 1], &[3]);
        assert_eq!(
            bitwise_and(&a, &b).unwrap().as_slice::<u32>(),
            &[0xf0f0 & 0x0ff0, 0x1234, 1]
        );
        assert_eq!(
            bitwise_or(&a, &b).unwrap().as_slice::<u32>(),
            &[0xf0f0 | 0x0ff0, 0xffff, u32::MAX]
        );
        assert_eq!(
            bitwise_xor(&a, &b).unwrap().as_slice::<u32>(),
            &[0xf0f0 ^ 0x0ff0, 0x1234 ^ 0xffff, u32::MAX ^ 1]
        );
        assert_eq!(
            b.bitwise_invert().unwrap().as_slice::<u32>(),
            &[!0x0ff0, !0xffff, !1]
        );
    }

    #[test]
    fn bitwise_operations_on_bools_are_logical() {
        let a = Array::from_slice(&[true, true, false], &[3]);
        let b = Array::from_slice(&[true, false, false], &[3]);
        assert_eq!(
            bitwise_and(&a, &b).unwrap().as_slice::<bool>(),
            &[true, false, false]
        );
        assert_eq!(
            a.bitwise_invert().unwrap().as_slice::<bool>(),
            &[false, false, true]
        );
    }

    #[test]
    fn shifts_broadcast_and_keep_the_sign() {
        let values = Array::from_slice(&[1i32, -8, 5], &[3]);
        assert_eq!(
            values
                .left_shift(Array::from_int(3))
                .unwrap()
                .as_slice::<i32>(),
            &[8, -64, 40]
        );
        assert_eq!(
            values
                .right_shift(Array::from_int(1))
                .unwrap()
                .as_slice::<i32>(),
            &[0, -4, 2]
        );
    }

    #[test]
    fn bitwise_operations_reject_floats() {
        let floats = Array::from_slice(&[1.0f32], &[1]);
        assert!(floats.bitwise_invert().is_err());
        assert!(bitwise_and(&floats, &floats).is_err());
    }
}
