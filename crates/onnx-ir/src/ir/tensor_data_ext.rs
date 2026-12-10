//! Extension trait for burn_tensor::TensorData
//!
//! This module provides ONNX-specific helper methods for working with TensorData,
//! including type conversions and scalar extraction.

use burn_tensor::DType;

/// Re-export burn-tensor's TensorData for direct use
pub use burn_tensor::TensorData;

/// Extension trait providing ONNX-specific helper methods for TensorData
pub trait TensorDataExt {
    /// Alias for dtype for backward compatibility with ONNX naming
    fn elem_type(&self) -> DType;

    /// Extract the first element as f64, converting from any numeric type
    ///
    /// Useful for extracting scalar parameters from constant nodes.
    fn scalar_f64(&self) -> Result<f64, burn_tensor::DataError>;

    /// Extract the first element as f32, converting from any numeric type
    fn scalar_f32(&self) -> Result<f32, burn_tensor::DataError>;

    /// Extract the first element as i64, converting from any numeric type
    fn scalar_i64(&self) -> Result<i64, burn_tensor::DataError>;

    /// Convert to `Vec<i64>`, handling signed integers and unsigned integers up to 32 bits
    ///
    /// Useful for extracting indices, shapes, or other integer arrays that need to be i64.
    fn to_i64_vec(&self) -> Result<Vec<i64>, burn_tensor::DataError>;

    /// Convert to `Vec<f32>`, handling all numeric types with automatic conversion
    ///
    /// Useful for extracting numeric arrays that need to be f32.
    fn to_f32_vec(&self) -> Result<Vec<f32>, burn_tensor::DataError>;

    /// Convert to `Vec<f64>`, handling all numeric types with automatic conversion
    ///
    /// Useful when f64 precision is needed (e.g., exact comparisons against identity values).
    fn to_f64_vec(&self) -> Result<Vec<f64>, burn_tensor::DataError>;
}

impl TensorDataExt for burn_tensor::TensorData {
    fn elem_type(&self) -> DType {
        self.dtype()
    }

    fn scalar_f64(&self) -> Result<f64, burn_tensor::DataError> {
        // A scalar read needs at least one element
        if self.num_elements() == 0 {
            return Err(burn_tensor::DataError::ElementCountMismatch {
                expected: 1,
                actual: 0,
            });
        }
        use burn_tensor::DType;
        match self.dtype() {
            DType::F16 => {
                let val = self.as_slice::<half::f16>()?[0];
                Ok(f32::from(val) as f64)
            }
            DType::BF16 => Ok(self.as_slice::<half::bf16>()?[0].to_f64()),
            DType::F32 => Ok(self.as_slice::<f32>()?[0] as f64),
            DType::F64 => Ok(self.as_slice::<f64>()?[0]),
            DType::I32 => Ok(self.as_slice::<i32>()?[0] as f64),
            DType::I64 => Ok(self.as_slice::<i64>()?[0] as f64),
            DType::I8 => Ok(self.as_slice::<i8>()?[0] as f64),
            DType::U8 => Ok(self.as_slice::<u8>()?[0] as f64),
            DType::U16 => Ok(self.as_slice::<u16>()?[0] as f64),
            other => Err(burn_tensor::DataError::UnsupportedConversion {
                from: other,
                to: DType::F64,
            }),
        }
    }

    fn scalar_f32(&self) -> Result<f32, burn_tensor::DataError> {
        self.scalar_f64().map(|v| v as f32)
    }

    fn scalar_i64(&self) -> Result<i64, burn_tensor::DataError> {
        // A scalar read needs at least one element
        if self.num_elements() == 0 {
            return Err(burn_tensor::DataError::ElementCountMismatch {
                expected: 1,
                actual: 0,
            });
        }
        use burn_tensor::DType;
        match self.dtype() {
            DType::I64 => Ok(self.as_slice::<i64>()?[0]),
            DType::I32 => Ok(self.as_slice::<i32>()?[0] as i64),
            DType::I16 => Ok(self.as_slice::<i16>()?[0] as i64),
            DType::I8 => Ok(self.as_slice::<i8>()?[0] as i64),
            DType::U8 => Ok(self.as_slice::<u8>()?[0] as i64),
            DType::U16 => Ok(self.as_slice::<u16>()?[0] as i64),
            DType::F32 => Ok(self.as_slice::<f32>()?[0] as i64),
            DType::F64 => Ok(self.as_slice::<f64>()?[0] as i64),
            other => Err(burn_tensor::DataError::UnsupportedConversion {
                from: other,
                to: DType::I64,
            }),
        }
    }

    fn to_i64_vec(&self) -> Result<Vec<i64>, burn_tensor::DataError> {
        use burn_tensor::DType;
        match self.dtype() {
            DType::I64
            | DType::I32
            | DType::I16
            | DType::I8
            | DType::U32
            | DType::U16
            | DType::U8 => self.try_to_vec_as::<i64>(),
            other => Err(burn_tensor::DataError::UnsupportedConversion {
                from: other,
                to: DType::I64,
            }),
        }
    }

    fn to_f32_vec(&self) -> Result<Vec<f32>, burn_tensor::DataError> {
        use burn_tensor::DType;
        match self.dtype() {
            DType::F32
            | DType::F64
            | DType::F16
            | DType::I64
            | DType::I32
            | DType::I8
            | DType::U8
            | DType::U16 => self.try_to_vec_as::<f32>(),
            other => Err(burn_tensor::DataError::UnsupportedConversion {
                from: other,
                to: DType::F32,
            }),
        }
    }

    fn to_f64_vec(&self) -> Result<Vec<f64>, burn_tensor::DataError> {
        use burn_tensor::DType;
        match self.dtype() {
            DType::F32
            | DType::F64
            | DType::F16
            | DType::I64
            | DType::I32
            | DType::I8
            | DType::U8
            | DType::U16 => self.try_to_vec_as::<f64>(),
            other => Err(burn_tensor::DataError::UnsupportedConversion {
                from: other,
                to: DType::F64,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn narrow_integer_constants_convert_to_i64() {
        assert_eq!(
            TensorData::from([0u8, 255]).to_i64_vec().unwrap(),
            vec![0, 255]
        );
        assert_eq!(
            TensorData::from([-128i8, 127]).to_i64_vec().unwrap(),
            vec![-128, 127]
        );
        assert_eq!(
            TensorData::from([0u16, 65535]).to_i64_vec().unwrap(),
            vec![0, 65535]
        );
    }
}
