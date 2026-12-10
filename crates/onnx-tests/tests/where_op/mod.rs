// Import the shared macro
use crate::include_models;
include_models!(
    where_op,
    where_op_broadcast,
    where_op_scalar_x,
    where_op_scalar_y,
    where_op_all_scalar,
    where_scalar_xy,
    where_shape_all_shapes,
    where_shape_cond_tensor,
    where_shape_scalar_cond,
    where_shapes_from_inputs,
    where_static_shape
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};

    #[test]
    fn where_op() {
        let device = Default::default();
        let model: where_op::Model = where_op::Model::new(&device);

        let x = Tensor::ones([2, 2], &device);
        let y = Tensor::zeros([2, 2], &device);
        let mask = Tensor::from_bool([[true, false], [false, true]], &device);

        let output = model.forward(mask, x, y);
        let expected = TensorData::from([[1f32, 0.0], [0.0, 1.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn where_op_broadcast() {
        let device = Default::default();
        let model: where_op_broadcast::Model = where_op_broadcast::Model::new(&device);

        let x = Tensor::ones([2], &device);
        let y = Tensor::zeros([2], &device);
        let mask = Tensor::from_bool([[true, false], [false, true]], &device);

        let output = model.forward(mask, x, y);
        let expected = TensorData::from([[1f32, 0.0], [0.0, 1.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn where_op_scalar_x() {
        let device = Default::default();
        let model: where_op_scalar_x::Model = where_op_scalar_x::Model::new(&device);

        let x = 1.0f32;
        let y = Tensor::zeros([2, 2], &device);
        let mask = Tensor::from_bool([[true, false], [false, true]], &device);

        let output = model.forward(mask, x, y);
        let expected = TensorData::from([[1f32, 0.0], [0.0, 1.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn where_op_scalar_y() {
        let device = Default::default();
        let model: where_op_scalar_y::Model = where_op_scalar_y::Model::new(&device);

        let x = Tensor::ones([2, 2], &device);
        let y = 0.0f32;
        let mask = Tensor::from_bool([[true, false], [false, true]], &device);

        let output = model.forward(mask, x, y);
        let expected = TensorData::from([[1f32, 0.0], [0.0, 1.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn where_op_all_scalar() {
        let device = Default::default();
        let model: where_op_all_scalar::Model = where_op_all_scalar::Model::new(&device);

        let x = 1.0f32;
        let y = 0.0f32;
        let mask = true;

        let output = model.forward(mask, x, y);
        let expected = 1.0f32;

        assert_eq!(output, expected);
    }

    #[test]
    fn where_scalar_xy() {
        // Regression test: tensor condition with both x and y as scalar constants.
        // The condition tensor is larger than the scalar-derived [1,1] tensor,
        // so mask_fill must expand y before applying the mask.
        let device = Default::default();
        let model: where_scalar_xy::Model = where_scalar_xy::Model::new(&device);

        let condition = Tensor::from_bool([[true, false, true], [false, true, false]], &device);

        let output = model.forward(condition);
        // Where(cond, -1.0, 0.0): -1.0 where true, 0.0 where false
        let expected = TensorData::from([[-1.0f32, 0.0, -1.0], [0.0, -1.0, 0.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn where_shape_all_shapes() {
        let device = Default::default();
        let model: where_shape_all_shapes::Model = where_shape_all_shapes::Model::new(&device);

        // Create input tensors with specific shapes
        let input1 = Tensor::<3>::ones([2, 3, 4], &device);
        let input2 = Tensor::<3>::ones([5, 6, 7], &device);
        let input3 = Tensor::<3>::ones([10, 20, 30], &device);
        let input4 = Tensor::<3>::ones([100, 200, 300], &device);

        let output = model.forward(input1, input2, input3, input4);
        // Since shapes are different, Equal will return [0, 0, 0]
        // Where will select all from shape_y [100, 200, 300]
        let expected: [i64; 3] = [100, 200, 300];

        assert_eq!(output, expected);
    }

    #[test]
    fn where_shape_scalar_cond() {
        let device = Default::default();
        let model: where_shape_scalar_cond::Model = where_shape_scalar_cond::Model::new(&device);

        // Create input tensors
        let input1 = Tensor::<3>::ones([2, 3, 4], &device);
        let input2 = Tensor::<3>::ones([5, 6, 7], &device);

        // Test with true condition
        let condition = true;
        let output = model.forward(condition, input1.clone(), input2.clone());
        let expected: [i64; 3] = [2, 3, 4]; // Should select shape1
        assert_eq!(output, expected);

        // Test with false condition
        let condition = false;
        let output = model.forward(condition, input1, input2);
        let expected: [i64; 3] = [5, 6, 7]; // Should select shape2
        assert_eq!(output, expected);
    }

    #[test]
    fn where_shapes_from_inputs() {
        let device = Default::default();
        let model: where_shapes_from_inputs::Model = where_shapes_from_inputs::Model::new(&device);

        // Create input tensors with shapes [1,2,3], [4,5,6], [7,8,9], and [1,0,3]
        let input1 = Tensor::<3>::ones([1, 2, 3], &device);
        let input2 = Tensor::<3>::ones([4, 5, 6], &device);
        let input3 = Tensor::<3>::ones([7, 8, 9], &device);
        let input4 = Tensor::<3>::ones([1, 0, 3], &device); // Note: The shape matters, not the content

        let output = model.forward(input1, input2, input3, input4);
        // Condition is shape1 == shape4 -> [1, 0, 1] (true=1, false=0)
        // So output should be [shape2[0], shape3[1], shape2[2]] = [4, 8, 6]
        let expected: [i64; 3] = [4, 8, 6];

        assert_eq!(output, expected);
    }

    #[test]
    fn where_static_shape() {
        let device = Default::default();
        // Use Model::default() to load constants from the record file
        let model: where_static_shape::Model = where_static_shape::Model::default();

        // Create condition tensor (needs to be Bool type)
        let condition = Tensor::from_bool([[true, false], [false, true]], &device);

        let output = model.forward(condition);

        // The model has constant tensors [[1,2],[3,4]] and [[5,6],[7,8]]
        // With condition [[true,false],[false,true]] the output should be [[1,6],[7,4]]
        let expected = TensorData::from([[1.0f32, 6.0], [7.0, 4.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn where_shape_cond_tensor() {
        // Expected values from where_shape_cond_tensor.py (onnx ReferenceEvaluator).
        let device = Default::default();
        let model = where_shape_cond_tensor::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/where_shape_cond_tensor.bpk"),
            &device,
        );

        // The condition is shape(a) == shape(b) -> [true, false, true].
        let a = Tensor::<3>::zeros([2, 3, 4], (&device, DType::F32));
        let b = Tensor::<3>::zeros([2, 5, 4], (&device, DType::F32));
        let x1 = Tensor::<1, Int>::from_data([1i64, 2, 3], (&device, DType::I64));
        let y1 = Tensor::<1, Int>::from_data([10i64, 20, 30], (&device, DType::I64));
        let x2 =
            Tensor::<2>::from_data([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]], (&device, DType::F32));
        let y2 = Tensor::<2>::from_data(
            [[10.0f32, 20.0, 30.0], [40.0, 50.0, 60.0]],
            (&device, DType::F32),
        );

        let (out1, out2) = model.forward(a, b, x1, y1, x2, y2);

        out1.to_data()
            .assert_eq(&TensorData::from([1i64, 20, 3]), true);
        out2.to_data().assert_eq(
            &TensorData::from([[1.0f32, 20.0, 3.0], [4.0, 50.0, 6.0]]),
            true,
        );
    }
}
