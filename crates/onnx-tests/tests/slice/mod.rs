// Import the shared macro
use crate::include_models;
include_models!(
    slice,
    slice_shape,
    slice_scalar,
    slice_mixed,
    slice_shape_gather,
    slice_shape_runtime,
    slice_shape_runtime_bounds,
    slice_shape_runtime_bounds_i32,
    slice_shape_runtime_bounds_negative,
    slice_shape_runtime_bounds_reshape,
    slice_shape_runtime_bounds_concat,
    slice_shape_runtime_bounds_concat_reshape,
    slice_shape_multi,
    slice_shape_negative,
    slice_shape_negative_range,
    slice_1d_tensor,
    slice_shape_start_tensor_end,
    slice_tensor_start_shape_end,
    slice_tensor_to_split,
    slice_axes,
    slice_with_steps,
    slice_shape_with_steps,
    slice_empty,
    slice_min_sentinel,
    slice_reverse_dynamic,
    slice_reverse_steps,
    slice_shape_reverse,
    slice_one_runtime_bound
);

#[cfg(test)]
mod tests {

    use alloc::vec;

    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn slice() {
        let model: slice::Model = slice::Model::default();
        let device = Default::default();

        let input = Tensor::<2>::from_floats(
            [
                [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.],
                [11., 12., 13., 14., 15., 16., 17., 18., 19., 20.],
                [21., 22., 23., 24., 25., 26., 27., 28., 29., 30.],
                [31., 32., 33., 34., 35., 36., 37., 38., 39., 40.],
                [41., 42., 43., 44., 45., 46., 47., 48., 49., 50.],
            ],
            &device,
        );
        let output = model.forward(input);
        let expected = TensorData::from([
            [1f32, 2., 3., 4., 5.],
            [11f32, 12., 13., 14., 15.],
            [21., 22., 23., 24., 25.],
        ]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_shape() {
        let model: slice_shape::Model = slice_shape::Model::default();
        let device = Default::default();

        let input = Tensor::<4>::zeros([1, 2, 3, 1], &device);

        // Slice Start == 1, End == 3
        let output = model.forward(input);

        assert_eq!(output, [2, 3]);
    }

    #[test]
    fn slice_scalar() {
        let model: slice_scalar::Model = slice_scalar::Model::default();
        let device = Default::default();

        let input = Tensor::<2>::ones([5, 3], &device);
        let start = 1;
        let end = 4;

        let output = model.forward(input, start, end);

        let expected_shape = [3, 3];
        assert_eq!(output.dims(), expected_shape);
    }

    #[test]
    fn slice_mixed() {
        let model: slice_mixed::Model = slice_mixed::Model::default();
        let device = Default::default();

        // Create test input tensor [5, 3]
        let input = Tensor::<2>::from_floats(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
                [10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0],
            ],
            &device,
        );

        // Test case: slice from index 1 to 4 (so [1:4, :])
        let end: i64 = 4;
        let output = model.forward(input, end);

        // Expected: input[1:4, :] should give us rows 1, 2, 3 (3 rows total)
        let expected = TensorData::from([[4.0f32, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_shape_gather() {
        let model: slice_shape_gather::Model = slice_shape_gather::Model::default();
        let device = Default::default();

        // Create test input tensor [2, 10, 6, 8]
        let input = Tensor::<4>::ones([2, 10, 6, 8], &device);

        let output = model.forward(input.clone());

        // The graph does: Shape -> Gather(axis=0, indices=[0]) -> Slice(ends=gathered_dim)
        // Shape produces [2, 10, 6, 8]
        // Gather with index 0 produces 2 (scalar)
        // Slice uses starts=[0], ends=2, axes=[1], steps=[1]
        // So it slices axis 1 from 0:2
        // Result should be [2, 2, 6, 8] (NOT [2, 10, 6, 8])

        assert_eq!(output.dims(), [2, 2, 6, 8]);

        // Verify the slice actually took only the first 2 elements of axis 1
        // The output should match input[:, 0:2, :, :]
        let expected = input.clone().slice([0..2, 0..2, 0..6, 0..8]);
        let output_data = output.to_data();
        let expected_data = expected.to_data();
        output_data.assert_eq(&expected_data, true);
    }

    #[test]
    fn slice_shape_runtime() {
        let model: slice_shape_runtime::Model = slice_shape_runtime::Model::default();
        let device = Default::default();

        // Create test input tensor [10, 8, 6]
        let input = Tensor::<3>::ones([10, 8, 6], &device);

        // Create shape input tensor [3, 4] - its shape will be used as slice ends
        let shape_input = Tensor::<2>::ones([3, 4], &device);

        let output = model.forward(input, shape_input);

        // The graph extracts shape [3, 4] and uses it as ends for slicing
        // Slice uses starts=[0, 0], ends=[3, 4], axes=[0, 1]
        // So it slices first two dimensions: [0:3, 0:4, :]
        // Result shape should be [3, 4, 6]
        assert_eq!(output.dims(), [3, 4, 6]);
    }

    #[test]
    fn slice_shape_runtime_bounds() {
        // Issue #380: slicing a Shape with runtime bounds. The IR cannot
        // know the output rank statically, so it produces a rank-1 Int
        // tensor. The codegen materializes the slice from the host-side
        // shape array.
        let model: slice_shape_runtime_bounds::Model = slice_shape_runtime_bounds::Model::default();
        let device = Default::default();

        let key = Tensor::<3>::ones([4, 7, 64], &device);
        let start = Tensor::<1, burn::tensor::Int>::from_data([0i64], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_data([2i64], &device);

        let output = model.forward(key, start, end);

        let expected = TensorData::from([4i64, 7]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_shape_runtime_bounds_i32() {
        // Same graph as slice_shape_runtime_bounds but with int32 bounds.
        // Exercises the codegen's defensive cast(DType::I64) on the bound
        // tensor: ONNX permits int32 or int64 here.
        let model: slice_shape_runtime_bounds_i32::Model =
            slice_shape_runtime_bounds_i32::Model::default();
        let device = Default::default();

        let key = Tensor::<3>::ones([4, 7, 64], &device);
        let start = Tensor::<1, burn::tensor::Int>::from_data([1i32], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_data([3i32], &device);

        let output = model.forward(key, start, end);

        let expected = TensorData::from([7i64, 64]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_shape_runtime_bounds_negative() {
        // Exercises the start_val < 0 / end_val < 0 clamping branches in the
        // runtime Shape-slice codegen end-to-end.
        let model: slice_shape_runtime_bounds_negative::Model =
            slice_shape_runtime_bounds_negative::Model::default();
        let device = Default::default();

        let key = Tensor::<3>::ones([4, 7, 64], &device);
        let start = Tensor::<1, burn::tensor::Int>::from_data([-2i64], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_data([-1i64], &device);

        let output = model.forward(key, start, end);
        let expected = TensorData::from([7i64]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_shape_runtime_bounds_reshape() {
        // Verifies the rank-1 i64 tensor produced by a runtime-bound Shape
        // slice is consumable by a downstream Reshape (the IR comment claims
        // Reshape/Concat/Gather accept a tensor as a shape input).
        let model: slice_shape_runtime_bounds_reshape::Model =
            slice_shape_runtime_bounds_reshape::Model::default();
        let device = Default::default();

        let key = Tensor::<3>::ones([4, 7, 64], &device);
        let flat = Tensor::<1>::from_floats(
            [
                0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17.,
                18., 19., 20., 21., 22., 23., 24., 25., 26., 27.,
            ],
            &device,
        );
        let start = Tensor::<1, burn::tensor::Int>::from_data([0i64], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_data([2i64], &device);

        let output = model.forward(key, flat, start, end);
        assert_eq!(output.dims(), [4, 7]);
    }

    #[test]
    fn slice_shape_runtime_bounds_concat() {
        // A runtime-bound Shape slice (tensor) concatenated with a
        // constant-bound one (fixed-size array). Both representations have to
        // reach Concat as tensors, otherwise the generated code indexes a
        // tensor like an array (issue #438).
        let model: slice_shape_runtime_bounds_concat::Model =
            slice_shape_runtime_bounds_concat::Model::default();
        let device = Default::default();

        let key = Tensor::<3>::ones([4, 7, 64], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_data([3i64], &device);

        let output = model.forward(key.clone(), end);
        let expected = TensorData::from([4i64, 7, 64]);
        output.to_data().assert_eq(&expected, true);

        // A different bound yields a different length from the same model,
        // which is the whole point of the tensor representation.
        let end = Tensor::<1, burn::tensor::Int>::from_data([2i64], &device);
        let output = model.forward(key, end);
        let expected = TensorData::from([4i64, 7]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_shape_runtime_bounds_concat_reshape() {
        // The full issue #438 pattern: the concatenated shape drives a Reshape,
        // so the Concat output type also has to satisfy Reshape's rank
        // inference, not just compile on its own.
        let model: slice_shape_runtime_bounds_concat_reshape::Model =
            slice_shape_runtime_bounds_concat_reshape::Model::default();
        let device = Default::default();

        let x = Tensor::<3>::ones([4, 7, 64], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_data([3i64], &device);

        let output = model.forward(x, end);
        assert_eq!(output.dims(), [4, 7, 64]);
    }

    #[test]
    fn slice_shape_multi() {
        let model: slice_shape_multi::Model = slice_shape_multi::Model::default();
        let device = Default::default();

        // Create test input tensor [8, 6, 10, 12]
        let input = Tensor::<4>::ones([8, 6, 10, 12], &device);

        // Create shape tensors whose shapes will be used as slice parameters
        // start_shape_input has shape [1, 2, 3] -> used as start indices
        let start_shape_input = Tensor::<3>::zeros([1, 2, 3], &device);

        // end_shape_input has shape [5, 4, 7] -> used as end indices
        let end_shape_input = Tensor::<3>::zeros([5, 4, 7], &device);

        let output = model.forward(input, start_shape_input, end_shape_input);

        // The graph extracts shapes and uses them for slicing
        // Slice uses starts=[1, 2, 3], ends=[5, 4, 7], axes=[0, 1, 2]
        // So it slices: [1:5, 2:4, 3:7, :]
        // Result shape should be [4, 2, 4, 12]
        assert_eq!(output.dims(), [4, 2, 4, 12]);
    }

    #[test]
    fn slice_shape_negative() {
        let model: slice_shape_negative::Model = slice_shape_negative::Model::default();
        let device = Default::default();

        // Create test input tensor [2, 3, 4, 5]
        let input = Tensor::<4>::ones([2, 3, 4, 5], &device);

        let output = model.forward(input);

        // The graph does: Shape -> Slice(starts=[-1], ends=[INT64_MAX])
        // Shape produces [2, 3, 4, 5]
        // Slice with [-1:] should get the last element: 5
        assert_eq!(output, [5]);
    }

    #[test]
    fn slice_shape_negative_range() {
        let model: slice_shape_negative_range::Model = slice_shape_negative_range::Model::default();
        let device = Default::default();

        // Create test input tensor [2, 3, 4, 5]
        let input = Tensor::<4>::ones([2, 3, 4, 5], &device);

        let output: [i64; 2] = model.forward(input);

        // The graph does: Shape -> Slice(starts=[-3], ends=[-1])
        // Shape produces [2, 3, 4, 5]
        // Slice with [-3:-1] should get elements from 3rd last to 2nd last: [3, 4]
        assert_eq!(output, [3i64, 4i64]);
    }

    #[test]
    fn slice_1d_tensor() {
        let model: slice_1d_tensor::Model = slice_1d_tensor::Model::default();
        let device = Default::default();

        // Create test input tensor [4, 5, 6] using range and reshape
        let input = Tensor::<1, burn::tensor::Int>::arange(1..121, &device)
            .float()
            .reshape([4, 5, 6]);

        // Create 1D tensors for starts and ends
        let starts = Tensor::<1, burn::tensor::Int>::from_ints([1i64, 2i64], &device);
        let ends = Tensor::<1, burn::tensor::Int>::from_ints([3i64, 5i64], &device);

        let output = model.forward(input, starts, ends);

        // Expected: input[1:3, 2:5, :] -> shape [2, 3, 6]
        let expected_shape = [2, 3, 6];
        assert_eq!(output.dims(), expected_shape);

        // Verify the data is correctly sliced
        // Expected values: slicing [1:3, 2:5, :] from the reshaped tensor
        // Create expected tensor directly using from_floats
        let expected_data: alloc::vec::Vec<f32> =
            (43..61).chain(73..91).map(|x| x as f32).collect();
        let expected =
            Tensor::<1>::from_floats(expected_data.as_slice(), &device).reshape([2, 3, 6]);

        output.to_data().assert_eq(&expected.to_data(), true);
    }

    #[test]
    fn slice_shape_start_tensor_end() {
        let model: slice_shape_start_tensor_end::Model =
            slice_shape_start_tensor_end::Model::default();
        let device = Default::default();

        // Create test input tensor [6, 8, 10]
        let input = Tensor::<3>::ones([6, 8, 10], &device);

        // Create shape input tensor [2, 3] - its shape will be used as starts
        let shape_input = Tensor::<2>::ones([2, 3], &device);

        // Create 1D tensor for ends
        let ends = Tensor::<1, burn::tensor::Int>::from_ints([5i64, 8i64], &device);

        let output = model.forward(input, shape_input, ends);

        // The graph extracts shape [2, 3] and uses it as starts
        // Slice uses starts=[2, 3], ends=[5, 8], axes=[0, 1]
        // So it slices: [2:5, 3:8, :]
        // Result shape should be [3, 5, 10]
        assert_eq!(output.dims(), [3, 5, 10]);
    }

    #[test]
    fn slice_tensor_start_shape_end() {
        let model: slice_tensor_start_shape_end::Model =
            slice_tensor_start_shape_end::Model::default();
        let device = Default::default();

        // Create test input tensor [10, 12, 8]
        let input = Tensor::<3>::ones([10, 12, 8], &device);

        // Create 1D tensor for starts
        let starts = Tensor::<1, burn::tensor::Int>::from_ints([2i64, 3i64], &device);

        // Create shape input tensor [6, 10] - its shape will be used as ends
        let shape_input = Tensor::<2>::ones([6, 10], &device);

        let output = model.forward(input, starts, shape_input);

        // The graph extracts shape [6, 10] and uses it as ends
        // Slice uses starts=[2, 3], ends=[6, 10], axes=[0, 1]
        // So it slices: [2:6, 3:10, :]
        // Result shape should be [4, 7, 8]
        assert_eq!(output.dims(), [4, 7, 8]);
    }

    #[test]
    fn slice_with_steps() {
        let model: slice_with_steps::Model = slice_with_steps::Model::default();
        let device = Default::default();

        // Create test input with shape [10, 10, 12]
        let mut data = vec![];
        for i in 0..10 {
            for j in 0..10 {
                for k in 0..12 {
                    data.push((i * 100 + j * 10 + k) as f32);
                }
            }
        }

        let input = Tensor::<1>::from_data(TensorData::from(data.as_slice()), &device)
            .reshape([10, 10, 12]);

        let output = model.forward(input);

        // Expected output shape: [5, 3, 12]
        // dim0: indices 0,2,4,6,8 (step=2)
        // dim1: indices 1,4,7 (step=3)
        // dim2: all 12 elements but reversed (step=-1)
        assert_eq!(output.dims(), [5, 3, 12]);

        // Verify some values
        let output_data = output.to_data();
        let values = output_data.try_into_vec::<f32>().unwrap();

        // First element should be from [0, 1, 11] (reversed last dim)
        // [0, 1, 11] -> 0*100 + 1*10 + 11 = 21
        assert_eq!(values[0], 21.0);
        // Element at [0, 1, 0] should be from [0, 4, 11]
        // [0, 4, 11] -> 0*100 + 4*10 + 11 = 51
        assert_eq!(values[12], 51.0);
        // Element at [1, 0, 0] should be from [2, 1, 11]
        // [2, 1, 11] -> 2*100 + 1*10 + 11 = 221
        assert_eq!(values[36], 221.0);
    }

    #[test]
    fn slice_shape_with_steps() {
        let model: slice_shape_with_steps::Model = slice_shape_with_steps::Model::default();
        let device = Default::default();

        // Create test input with shape [2, 3, 4, 5, 6, 7]
        let input = Tensor::<6>::ones([2, 3, 4, 5, 6, 7], &device);

        let output = model.forward(input);

        // The model should extract shape [2, 3, 4, 5, 6, 7]
        // Then slice it with [0:6:2] to get [2, 4, 6]
        assert_eq!(output, [2i64, 4, 6]);
    }

    #[test]
    fn slice_axes() {
        // This test validates that the axes parameter is correctly handled.
        // Without axes, slice would operate on dimension 0.
        // With axes=[1], slice operates on dimension 1.
        let model: slice_axes::Model = slice_axes::Model::default();
        let device = Default::default();

        // Create test input with shape [2, 4, 6]
        let test_input = Tensor::<3>::from_floats(
            [
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                    [13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
                    [19.0, 20.0, 21.0, 22.0, 23.0, 24.0],
                ],
                [
                    [25.0, 26.0, 27.0, 28.0, 29.0, 30.0],
                    [31.0, 32.0, 33.0, 34.0, 35.0, 36.0],
                    [37.0, 38.0, 39.0, 40.0, 41.0, 42.0],
                    [43.0, 44.0, 45.0, 46.0, 47.0, 48.0],
                ],
            ],
            &device,
        );

        let output = model.forward(test_input.clone());

        // Expected output shape: [2, 2, 6]
        // The model slices axis 1 from index 1 to 3
        // This means taking rows 1 and 2 from each batch
        assert_eq!(output.dims(), [2, 2, 6], "Output shape mismatch");

        // Expected output: input[:, 1:3, :]
        let expected = Tensor::<3>::from_floats(
            [
                [
                    [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                    [13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
                ],
                [
                    [31.0, 32.0, 33.0, 34.0, 35.0, 36.0],
                    [37.0, 38.0, 39.0, 40.0, 41.0, 42.0],
                ],
            ],
            &device,
        );

        output.to_data().assert_eq(&expected.to_data(), true);
    }

    #[test]
    fn slice_empty() {
        // Tests ONNX Slice with empty range (start == end).
        // This produces a tensor with size 0 in the sliced dimension.
        let model: slice_empty::Model = slice_empty::Model::default();
        let device = Default::default();

        let input = Tensor::<2>::from_floats(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
                [10.0, 11.0, 12.0],
            ],
            &device,
        );

        let output = model.forward(input);

        // Empty slice [2:2] on dimension 0 should produce shape [0, 3]
        assert_eq!(output.dims(), [0, 3]);
    }

    #[test]
    fn slice_tensor_to_split() {
        // Regression test for Slice -> Split static shape propagation.
        //
        // The model does:
        // input: [3, 6]
        // Slice(axis=1, starts=[2], ends=[i64::MAX]) -> [3, 4]
        // Split(axis=1, split=[2, 2]) -> two outputs of [3, 2]
        //
        // Before Slice updated tensor static_shape during type inference, Split
        // still saw the sliced input as [3, 6] and rejected split=[2, 2] because
        // 2 + 2 != 6.
        let model: slice_tensor_to_split::Model = slice_tensor_to_split::Model::default();
        let device = Default::default();

        let input = Tensor::<2>::from_floats(
            [
                [0., 1., 2., 3., 4., 5.],
                [6., 7., 8., 9., 10., 11.],
                [12., 13., 14., 15., 16., 17.],
            ],
            &device,
        );

        let (output_0, output_1) = model.forward(input);

        assert_eq!(output_0.dims(), [3, 2]);
        assert_eq!(output_1.dims(), [3, 2]);

        let expected_0 = TensorData::from([[2f32, 3.], [8., 9.], [14., 15.]]);

        let expected_1 = TensorData::from([[4f32, 5.], [10., 11.], [16., 17.]]);

        output_0.to_data().assert_eq(&expected_0, true);
        output_1.to_data().assert_eq(&expected_1, true);
    }

    #[test]
    fn slice_min_sentinel() {
        // Regression test for the ONNX INT64_MIN sentinel on `ends`.
        //
        // For step < 0, `ends = i64::MIN` means "past the first element", i.e.
        // reverse all the way to index 0. Codegen used to emit the sentinel
        // verbatim into the generated slice range.
        //
        // axis 0: starts=4, ends=i64::MIN, step=-1 -> full reverse (5 rows)
        // axis 1: starts=2, ends=0,        step=-1 -> columns 2, 1
        let model: slice_min_sentinel::Model = slice_min_sentinel::Model::default();
        let device = Default::default();

        let input = Tensor::<2>::from_floats(
            [
                [0., 1., 2.],
                [3., 4., 5.],
                [6., 7., 8.],
                [9., 10., 11.],
                [12., 13., 14.],
            ],
            &device,
        );

        let output = model.forward(input);

        assert_eq!(output.dims(), [5, 2]);

        let expected = TensorData::from([[14f32, 13.], [11., 10.], [8., 7.], [5., 4.], [2., 1.]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn slice_reverse_dynamic() {
        // Reverse on an axis with no static size: the bounds are resolved from
        // the tensor's own dims at runtime. Same model run at three lengths to
        // make sure nothing was baked in at codegen time. The second output
        // pins the bounded-`ends` branch and a step of -2.
        let model: slice_reverse_dynamic::Model = slice_reverse_dynamic::Model::default();
        let device = Default::default();

        let input = Tensor::<2>::from_floats(
            [[0., 1., 2.], [3., 4., 5.], [6., 7., 8.], [9., 10., 11.]],
            &device,
        );
        let (output, strided) = model.forward(input);
        let expected =
            TensorData::from([[9f32, 10., 11.], [6., 7., 8.], [3., 4., 5.], [0., 1., 2.]]);
        output.to_data().assert_eq(&expected, true);
        // x[-1:1:-2] over 4 rows -> row 3 only
        strided
            .to_data()
            .assert_eq(&TensorData::from([[9f32, 10., 11.]]), true);

        let shorter = Tensor::<2>::from_floats([[0., 1., 2.], [3., 4., 5.]], &device);
        let (output, strided) = model.forward(shorter);
        let expected = TensorData::from([[3f32, 4., 5.], [0., 1., 2.]]);
        output.to_data().assert_eq(&expected, true);
        assert_eq!(strided.dims(), [0, 3]);

        // A third size, where the stride does not divide the axis evenly.
        let longer = Tensor::<1>::from_data(
            TensorData::from(
                (0..21)
                    .map(|v| v as f32)
                    .collect::<vec::Vec<f32>>()
                    .as_slice(),
            ),
            &device,
        )
        .reshape([7, 3]);
        let (_, strided) = model.forward(longer);
        // rows 6, 4, 2
        strided.to_data().assert_eq(
            &TensorData::from([[18f32, 19., 20.], [12., 13., 14.], [6., 7., 8.]]),
            true,
        );
    }

    #[test]
    fn slice_reverse_steps() {
        // Reverse slicing with |step| > 1. Burn anchors a reverse traversal at
        // the top of the range and walks down, so a range length that is not a
        // multiple of the step is what would expose a misaligned stride.
        let model: slice_reverse_steps::Model = slice_reverse_steps::Model::default();
        let device = Default::default();

        let input = Tensor::<1>::from_data(
            TensorData::from(
                (0..48)
                    .map(|v| v as f32)
                    .collect::<vec::Vec<f32>>()
                    .as_slice(),
            ),
            &device,
        )
        .reshape([8, 6]);

        let (step3, step2, empty) = model.forward(input);

        // x[6::-3] -> rows 6, 3, 0
        step3.to_data().assert_eq(
            &TensorData::from([
                [36f32, 37., 38., 39., 40., 41.],
                [18., 19., 20., 21., 22., 23.],
                [0., 1., 2., 3., 4., 5.],
            ]),
            true,
        );

        // x[:, 5:1:-2] -> cols 5, 3
        step2.to_data().assert_eq(
            &TensorData::from([
                [5f32, 3.],
                [11., 9.],
                [17., 15.],
                [23., 21.],
                [29., 27.],
                [35., 33.],
                [41., 39.],
                [47., 45.],
            ]),
            true,
        );

        // x[0:8:-1] selects nothing under ONNX
        assert_eq!(empty.dims(), [0, 6]);
    }

    #[test]
    fn slice_shape_reverse() {
        // Reverse slicing a Shape value. The generated code builds a
        // fixed-size array whose length comes from onnx-ir, so a bounds
        // disagreement shows up as a panic rather than a wrong value.
        let model: slice_shape_reverse::Model = slice_shape_reverse::Model::default();
        let device = Default::default();

        let input = Tensor::<6>::ones([2, 3, 4, 5, 6, 7], &device);
        let (reversed, strided) = model.forward(input);

        assert_eq!(reversed, [7i64, 6, 5, 4, 3, 2]);
        // shape[5::-2] -> entries 5, 3, 1
        assert_eq!(strided, [7i64, 5, 3]);
    }

    #[test]
    fn slice_one_runtime_bound() {
        // Only one of `starts` / `ends` is a runtime value, and the sliced axis
        // is the last one. Negative starts with an i64::MAX end must keep the
        // last element.
        let device = Default::default();
        let model = slice_one_runtime_bound::Model::default();

        let x = Tensor::<1, burn::tensor::Int>::arange(0..12, &device)
            .float()
            .reshape([1, 2, 6]);
        let start = Tensor::<1, burn::tensor::Int>::from_ints([-2i64], &device);
        let end = Tensor::<1, burn::tensor::Int>::from_ints([-1i64], &device);

        let (shape_tail, tensor_tail, tensor_head) = model.forward(x, start, end);

        shape_tail
            .to_data()
            .assert_eq(&TensorData::from([[[3f32, 4., 5.], [9., 10., 11.]]]), true);
        tensor_tail
            .to_data()
            .assert_eq(&TensorData::from([[[4f32, 5.], [10., 11.]]]), true);
        tensor_head.to_data().assert_eq(
            &TensorData::from([[[1f32, 2., 3., 4.], [7., 8., 9., 10.]]]),
            true,
        );
    }
}
