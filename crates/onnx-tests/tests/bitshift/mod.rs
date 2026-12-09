// Include the models for this node type
use crate::include_models;
include_models!(
    bitshift_left,
    bitshift_left_scalar,
    scalar_bitshift_left,
    scalar_bitshift_left_scalar,
    bitshift_right,
    bitshift_right_scalar,
    scalar_bitshift_right,
    scalar_bitshift_right_scalar,
    bitshift_left_out_of_range,
    bitshift_right_out_of_range,
    bitshift_left_scalar_out_of_range,
    bitshift_right_scalar_out_of_range,
    bitshift_left_uint8_out_of_range,
    bitshift_right_uint8_out_of_range,
    bitshift_operand_reuse
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};

    #[test]
    fn bitshift_left_tensors() {
        // Initialize the model with weights (loaded from the exported file)
        let device = Default::default();
        let model: bitshift_left::Model = bitshift_left::Model::new(&device);
        // Run the model
        let input1 = Tensor::<1, Int>::from_ints([1, 2, 3, 4], &device);
        let input2 = Tensor::<1, Int>::from_ints([1, 1, 2, 2], &device);
        let output = model.forward(input1, input2);
        let expected = TensorData::from([2i32, 4, 12, 16]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_left_scalar_tensor() {
        // Initialize the model with weights (loaded from the exported file)
        let device = Default::default();
        let model: bitshift_left_scalar::Model = bitshift_left_scalar::Model::new(&device);
        // Run the model
        let input1 = Tensor::<1, Int>::from_ints([1, 2, 3, 4], &device);
        let scalar = 2;
        let output = model.forward(input1, scalar);
        let expected = TensorData::from([4i32, 8, 12, 16]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_right_tensors() {
        let device = Default::default();
        let model: bitshift_right::Model = bitshift_right::Model::new(&device);

        // Run the model
        let input1 = Tensor::<1, Int>::from_ints([1, 2, 3, 4], &device);
        let input2 = Tensor::<1, Int>::from_ints([1, 1, 2, 2], &device);
        let output = model.forward(input1, input2);
        let expected = TensorData::from([0i32, 1, 0, 1]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_right_scalar_tensor() {
        // Initialize the model with weights (loaded from the exported file)
        let device = Default::default();
        let model: bitshift_right_scalar::Model = bitshift_right_scalar::Model::new(&device);
        // Run the model
        let input1 = Tensor::<1, Int>::from_ints([1, 2, 3, 4], &device);
        let scalar = 2;
        let output = model.forward(input1, scalar);
        let expected = TensorData::from([0i32, 0, 0, 1]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn scalar_bitshift_left_tensor() {
        let device = Default::default();
        let model: scalar_bitshift_left::Model = scalar_bitshift_left::Model::new(&device);
        // Run the model
        let scalar = 4;
        let shift_amounts = Tensor::<1, Int>::from_ints([1, 1, 2, 2], &device);
        let output = model.forward(scalar, shift_amounts);
        // 4 << 1 = 8, 4 << 1 = 8, 4 << 2 = 16, 4 << 2 = 16
        let expected = TensorData::from([8i32, 8, 16, 16]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn scalar_bitshift_right_tensor() {
        let device = Default::default();
        let model: scalar_bitshift_right::Model = scalar_bitshift_right::Model::new(&device);
        // Run the model
        let scalar = 8;
        let shift_amounts = Tensor::<1, Int>::from_ints([1, 2, 3, 4], &device);
        let output = model.forward(scalar, shift_amounts);
        // 8 >> 1 = 4, 8 >> 2 = 2, 8 >> 3 = 1, 8 >> 4 = 0
        let expected = TensorData::from([4i32, 2, 1, 0]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn scalar_bitshift_left_scalar() {
        let device = Default::default();
        let model: scalar_bitshift_left_scalar::Model =
            scalar_bitshift_left_scalar::Model::new(&device);
        // Run the model
        let lhs = 4;
        let rhs = 2;
        let output = model.forward(lhs, rhs);
        // 4 << 2 = 16
        assert_eq!(output, 16);
    }

    #[test]
    fn scalar_bitshift_right_scalar() {
        let device = Default::default();
        let model: scalar_bitshift_right_scalar::Model =
            scalar_bitshift_right_scalar::Model::new(&device);
        // Run the model
        let lhs = 16;
        let rhs = 2;
        let output = model.forward(lhs, rhs);
        // 16 >> 2 = 4
        assert_eq!(output, 4);
    }

    // Opset 28: a shift by a negative amount or by at least the bit width gives the
    // sign fill alone, 0 or -1 for a right shift of a negative signed value.

    fn i8_inputs(device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let x = Tensor::<2, Int>::from_data(
            TensorData::from([[-8i8, 4, -1], [64, -128, 3]]),
            (device, DType::I8),
        );
        let y =
            Tensor::<2, Int>::from_data(TensorData::from([[-1i8, 8, 100]]), (device, DType::I8));
        (x, y)
    }

    fn u8_inputs(device: &Device) -> (Tensor<1, Int>, Tensor<1, Int>) {
        let x =
            Tensor::<1, Int>::from_data(TensorData::from([255u8, 128, 1, 3]), (device, DType::U8));
        let y =
            Tensor::<1, Int>::from_data(TensorData::from([8u8, 7, 200, 1]), (device, DType::U8));
        (x, y)
    }

    fn i32_input(device: &Device) -> Tensor<1, Int> {
        Tensor::<1, Int>::from_data(TensorData::from([-8i32, 4, -1, 7]), (device, DType::I32))
    }

    #[test]
    fn bitshift_left_out_of_range_tensors() {
        let device = Default::default();
        let model = bitshift_left_out_of_range::Model::new(&device);
        let (x, y) = i8_inputs(&device);
        let output = model.forward(x, y);
        let expected = TensorData::from([[0i8, 0, 0], [0, 0, 0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_right_out_of_range_tensors() {
        let device = Default::default();
        let model = bitshift_right_out_of_range::Model::new(&device);
        let (x, y) = i8_inputs(&device);
        let output = model.forward(x, y);
        let expected = TensorData::from([[-1i8, 0, -1], [0, -1, 0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_left_out_of_range_scalar_shift() {
        let device = Default::default();
        let model = bitshift_left_scalar_out_of_range::Model::new(&device);
        let expected = TensorData::from([0i32, 0, 0, 0]);

        model
            .forward(i32_input(&device), 32)
            .to_data()
            .assert_eq(&expected, true);
        model
            .forward(i32_input(&device), -1)
            .to_data()
            .assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_right_out_of_range_scalar_shift() {
        let device = Default::default();
        let model = bitshift_right_scalar_out_of_range::Model::new(&device);
        let expected = TensorData::from([-1i32, 0, -1, 0]);

        model
            .forward(i32_input(&device), 40)
            .to_data()
            .assert_eq(&expected, true);
        model
            .forward(i32_input(&device), -3)
            .to_data()
            .assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_left_out_of_range_uint8() {
        let device = Default::default();
        let model = bitshift_left_uint8_out_of_range::Model::new(&device);
        let (x, y) = u8_inputs(&device);
        let output = model.forward(x, y);
        let expected = TensorData::from([0u8, 0, 0, 6]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn bitshift_right_out_of_range_uint8() {
        let device = Default::default();
        let model = bitshift_right_uint8_out_of_range::Model::new(&device);
        let (x, y) = u8_inputs(&device);
        let output = model.forward(x, y);
        let expected = TensorData::from([0u8, 1, 0, 1]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn scalar_bitshift_out_of_range_tensor_shift() {
        let device = Default::default();
        let shift = || {
            Tensor::<1, Int>::from_data(TensorData::from([-1i32, 0, 31, 32]), (&device, DType::I32))
        };

        let left = scalar_bitshift_left::Model::new(&device).forward(-3, shift());
        left.to_data()
            .assert_eq(&TensorData::from([0i32, -3, i32::MIN, 0]), true);

        let right = scalar_bitshift_right::Model::new(&device).forward(-3, shift());
        right
            .to_data()
            .assert_eq(&TensorData::from([-1i32, -3, -1, -1]), true);
    }

    #[test]
    fn scalar_bitshift_out_of_range_scalar_shift() {
        let device: Device = Default::default();
        let left = scalar_bitshift_left_scalar::Model::new(&device);
        let right = scalar_bitshift_right_scalar::Model::new(&device);

        assert_eq!(left.forward(5, 32), 0);
        assert_eq!(right.forward(-5, -1), -1);
        assert_eq!(right.forward(5, 33), 0);
    }

    // `x << x`, and operands named like the temporaries in the generated code.
    #[test]
    fn bitshift_operand_reuse() {
        let device = Default::default();
        let model = bitshift_operand_reuse::Model::new(&device);
        let int = |data: [i32; 3]| {
            Tensor::<1, Int>::from_data(TensorData::from(data), (&device, DType::I32))
        };

        let (self_left, self_right, named_left, named_right) = model.forward(
            int([1, 3, 32]),
            int([-1, 1, 9]),
            int([1, 32, -1]),
            int([2, -4, 33]),
            int([5, 6, 7]),
        );

        self_left
            .to_data()
            .assert_eq(&TensorData::from([2i32, 24, 0]), true);
        self_right
            .to_data()
            .assert_eq(&TensorData::from([-1i32, 0, 0]), true);
        named_left
            .to_data()
            .assert_eq(&TensorData::from([20i32, 0, 0]), true);
        named_right
            .to_data()
            .assert_eq(&TensorData::from([1i32, -1, 0]), true);
    }
}
