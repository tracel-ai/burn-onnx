// Include the models for this node type
use crate::include_models;
include_models!(sum, sum_int, sum_mean_broadcast, sum_scalar_order);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};

    #[test]
    fn sum_tensor_and_tensor() {
        let device = Default::default();
        let model: sum::Model = sum::Model::default();

        let input1 = Tensor::<1>::from_floats([1., 2., 3., 4.], &device);
        let input2 = Tensor::<1>::from_floats([1., 2., 3., 4.], &device);
        let input3 = Tensor::<1>::from_floats([1., 2., 3., 4.], &device);

        let output = model.forward(input1, input2, input3);
        let expected = TensorData::from([3f32, 6., 9., 12.]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn sum_int_tensor_and_int_tensor() {
        let device = Default::default();
        let model: sum_int::Model = sum_int::Model::default();

        // The ONNX model (sum_int.py) declares all three inputs and the
        // output as INT64. Construct the inputs with explicit I64 dtype so
        // the dtype-preserving Sum carries I64 through to the output,
        // rather than relying on the backend's default Int element.
        let input1 =
            Tensor::<1, Int>::from_data(TensorData::from([1i64, 2, 3, 4]), (&device, DType::I64));
        let input2 =
            Tensor::<1, Int>::from_data(TensorData::from([1i64, 2, 3, 4]), (&device, DType::I64));
        let input3 =
            Tensor::<1, Int>::from_data(TensorData::from([1i64, 2, 3, 4]), (&device, DType::I64));

        let output = model.forward(input1, input2, input3);
        let expected = TensorData::from([3i64, 6, 9, 12]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn sum_and_mean_mixed_ranks() {
        let device = Default::default();
        let model = sum_mean_broadcast::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/sum_mean_broadcast.bpk"),
            &device,
        );

        let a = Tensor::<2>::from_floats([[1., 2., 3.], [4., 5., 6.]], &device);
        let b = Tensor::<1>::from_floats([10., 20., 30.], &device);

        let (sum, mean) = model.forward(a, b, 2.0);

        sum.to_data().assert_eq(
            &TensorData::from([[13.5f32, 24.5, 35.5], [16.5, 27.5, 38.5]]),
            true,
        );
        mean.to_data().assert_eq(
            &TensorData::from([[3.375f32, 6.125, 8.875], [4.125, 6.875, 9.625]]),
            true,
        );
    }

    #[test]
    fn sum_adds_in_input_order() {
        // The values cancel, so any other order gives a different f32 result.
        let device = Default::default();
        let model = sum_scalar_order::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/sum_scalar_order.bpk"),
            &device,
        );

        let a = Tensor::<1>::from_floats([-1e8, 0.], &device);
        let b = Tensor::<1>::from_floats([1., -1e8], &device);

        model
            .forward(1.0, 1e8, a, 3.0, b)
            .to_data()
            .assert_eq(&TensorData::from([4.0f32, 0.]), true);
    }
}
