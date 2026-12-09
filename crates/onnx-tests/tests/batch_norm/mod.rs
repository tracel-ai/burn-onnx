// Import the shared macro
use crate::include_models;
include_models!(
    batch_norm,
    batch_norm_runtime,
    batch_norm_partial_constant,
    batch_norm_default_epsilon
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Shape, Tensor, TensorData, Tolerance};
    use float_cmp::ApproxEq;

    #[test]
    fn batch_norm() {
        let model: batch_norm::Model = batch_norm::Model::default();

        // Run the model with ones as input for easier testing
        let input = Tensor::<3>::ones([1, 20, 1], &Default::default());
        let output = model.forward(input);

        let expected_shape = Shape::from([1, 5, 2, 2]);
        assert_eq!(output.shape(), expected_shape);

        let output_sum = output.sum().into_scalar::<f32>();
        let expected_sum: f32 = 19.999_802; // from pytorch
        assert!(expected_sum.approx_eq(output_sum, (1.0e-8, 2)));
    }

    #[test]
    fn batch_norm_runtime() {
        let model: batch_norm_runtime::Model = batch_norm_runtime::Model::default();

        let device = Default::default();
        let input = Tensor::<4>::from_floats(
            [[
                [[0.4967, -0.1383], [0.6477, 1.5230]],
                [[-0.2342, -0.2341], [1.5792, 0.7674]],
                [[-0.4695, 0.5426], [-0.4634, -0.4657]],
            ]],
            &device,
        );
        let scale = Tensor::<1>::from_floats([1.0, 2.0, 0.5], &device);
        let bias = Tensor::<1>::from_floats([0.0, 1.0, -1.0], &device);
        let mean = Tensor::<1>::from_floats([0.0, 0.5, -0.5], &device);
        let var = Tensor::<1>::from_floats([1.0, 2.0, 0.5], &device);

        let output = model.forward(input, scale, bias, mean, var);

        let expected_shape = Shape::from([1, 3, 2, 2]);
        assert_eq!(output.shape(), expected_shape);

        // Expected sum from ONNX ReferenceEvaluator: 3.166
        let output_sum = output.sum().into_scalar::<f32>();
        assert!(
            3.166f32.approx_eq(output_sum, (1.0e-2, 2)),
            "Expected sum ~3.166, got {output_sum}"
        );
    }

    /// BatchNorm where scale/bias are static initializers but mean/var are
    /// graph inputs. Should use the Runtime path (no partial lifting).
    #[test]
    fn batch_norm_partial_constant() {
        let model: batch_norm_partial_constant::Model =
            batch_norm_partial_constant::Model::default();

        let device = Default::default();
        let input = Tensor::<4>::from_floats(
            [[
                [[0.4967, -0.1383], [0.6477, 1.5230]],
                [[-0.2342, -0.2341], [1.5792, 0.7674]],
                [[-0.4695, 0.5426], [-0.4634, -0.4657]],
            ]],
            &device,
        );
        let mean = Tensor::<1>::from_floats([0.0, 0.5, -0.5], &device);
        let var = Tensor::<1>::from_floats([1.0, 2.0, 0.5], &device);

        let output = model.forward(input, mean, var);

        let expected_shape = Shape::from([1, 3, 2, 2]);
        assert_eq!(output.shape(), expected_shape);

        // Same expected sum as batch_norm_runtime (same inputs/params)
        let output_sum = output.sum().into_scalar::<f32>();
        assert!(
            3.166f32.approx_eq(output_sum, (1.0e-2, 2)),
            "Expected sum ~3.166, got {output_sum}"
        );
    }

    /// No epsilon attribute: the ONNX default 1e-5 applies. The first channel has zero
    /// variance, so a zero epsilon would divide by zero.
    #[test]
    fn batch_norm_default_epsilon() {
        let device: Device = Default::default();
        let model = batch_norm_default_epsilon::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/batch_norm_default_epsilon.bpk"),
            &device,
        );
        let input = Tensor::<3>::from_floats([[[0.01, -0.02], [1.5, 0.5], [0.0, -1.0]]], &device);

        let output = model.forward(input);

        let expected = TensorData::from([[
            [3.162_277_7f32, -6.324_555_4],
            [2.999_99, 1.0],
            [-0.500_01, -1.499_99],
        ]]);
        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }
}
