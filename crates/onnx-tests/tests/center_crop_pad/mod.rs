use crate::include_models;
include_models!(
    center_crop_pad_static,
    center_crop_pad_runtime,
    center_crop_pad_shared_shape,
    center_crop_pad_dynamic_length
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, FloatDType, Int, Tensor, TensorData};

    #[test]
    fn center_crop_pad_static_test() {
        let device = Default::default();
        let model = center_crop_pad_static::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/center_crop_pad_static.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..20, (&device, DType::I64))
            .cast(FloatDType::F32)
            .reshape([4, 5]);
        let output = model.forward(input);

        let expected = TensorData::from([
            [0.0f32, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 0.0],
            [0.0, 10.0, 11.0, 12.0, 13.0, 14.0, 0.0, 0.0],
        ]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn center_crop_pad_runtime_test() {
        let device = Default::default();
        let model = center_crop_pad_runtime::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/center_crop_pad_runtime.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..36, (&device, DType::I64)).reshape([3, 6, 2]);
        let output = model.forward(input, [5, 3]);

        let expected = TensorData::from([
            [[0i64, 0], [0, 0], [0, 0]],
            [[2, 3], [4, 5], [6, 7]],
            [[14, 15], [16, 17], [18, 19]],
            [[26, 27], [28, 29], [30, 31]],
            [[0, 0], [0, 0], [0, 0]],
        ]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    #[should_panic(expected = "'shape' values must be non-negative")]
    fn center_crop_pad_negative_size_test() {
        let device = Default::default();
        let model = center_crop_pad_runtime::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/center_crop_pad_runtime.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..36, (&device, DType::I64)).reshape([3, 6, 2]);
        model.forward(input, [5, -3]);
    }

    fn run_dynamic_length(shape: &[i64]) -> TensorData {
        let device = Default::default();
        let model = center_crop_pad_dynamic_length::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/center_crop_pad_dynamic_length.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..20, (&device, DType::I64))
            .cast(FloatDType::F32)
            .reshape([4, 5]);
        let shape = Tensor::<1, Int>::from_data(TensorData::from(shape), (&device, DType::I64));
        model.forward(input, shape).to_data()
    }

    #[test]
    fn center_crop_pad_dynamic_length_test() {
        let expected = TensorData::from([
            [0.0f32, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 0.0],
            [0.0, 10.0, 11.0, 12.0, 13.0, 14.0, 0.0, 0.0],
        ]);
        run_dynamic_length(&[2, 8]).assert_eq(&expected, true);
    }

    #[test]
    #[should_panic(expected = "'shape' must have one value per axis")]
    fn center_crop_pad_wrong_length_test() {
        run_dynamic_length(&[2]);
    }

    #[test]
    fn center_crop_pad_shared_shape_test() {
        let device = Default::default();
        let model = center_crop_pad_shared_shape::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/center_crop_pad_shared_shape.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..20, (&device, DType::I64))
            .cast(FloatDType::F32)
            .reshape([4, 5]);
        // Abs needs a tensor, so the shared input is not a native `[i64; 2]`.
        let shape = Tensor::<1, Int>::from_data(TensorData::from([2i64, 8]), (&device, DType::I64));
        let (output, abs) = model.forward(input, shape);

        let expected = TensorData::from([
            [0.0f32, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 0.0],
            [0.0, 10.0, 11.0, 12.0, 13.0, 14.0, 0.0, 0.0],
        ]);
        output.to_data().assert_eq(&expected, true);
        abs.to_data().assert_eq(&TensorData::from([2i64, 8]), true);
    }
}
