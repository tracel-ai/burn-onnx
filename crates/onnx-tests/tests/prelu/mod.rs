// Import the shared macro
use crate::include_models;
include_models!(
    prelu,
    prelu_with_channel_slope,
    prelu_last_dim_slope,
    prelu_channels_last_slope,
    prelu_elementwise_slope,
    prelu_legacy_channel_slope,
    prelu_legacy_runtime_channel_slope
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn prelu() {
        // Initialize the model without weights (because the exported file does not contain them)
        let device = Default::default();
        let model: prelu::Model = prelu::Model::new(&device);

        // Run the model
        let input = Tensor::<2>::from_floats(
            [
                [0.33669037, 0.0, 0.23446237],
                [0.23033303, -1.122_856, -0.18632829],
            ],
            &device,
        );
        let output = model.forward(input);
        let expected = TensorData::from([
            [0.33669037f32, 0.0, 0.23446237],
            [0.23033303, -0.280714, -0.046582073],
        ]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn prelu_with_channel_slope() {
        let device = Default::default();
        let model: prelu_with_channel_slope::Model = prelu_with_channel_slope::Model::new(&device);

        let input = Tensor::<4>::from_floats(
            [[
                [[0.5, -0.5], [1.0, -1.0]],   // ch0: mix of pos/neg
                [[0.1, 0.2], [0.3, 0.4]],     // ch1: all positive
                [[-0.1, -0.2], [-0.3, -0.4]], // ch2: all negative
            ]],
            &device,
        );

        let output = model.forward(input);

        let expected = TensorData::from([[
            [[0.5f32, -0.125], [1.0, -0.25]],  // ch0: neg scaled by 0.25
            [[0.1, 0.2], [0.3, 0.4]],          // ch1: unchanged
            [[-0.025, -0.05], [-0.075, -0.1]], // ch2: all scaled by 0.25
        ]]);
        output.to_data().assert_eq(&expected, true);
    }

    /// `-1..=-18` in the shape `[1, 3, 2, 3]`: the channel axis and the last axis have the same
    /// size, so a slope applied to the wrong axis changes the values rather than the shape.
    fn negative_input(device: &Device) -> Tensor<4> {
        Tensor::<4>::from_floats(
            [[
                [[-1., -2., -3.], [-4., -5., -6.]],
                [[-7., -8., -9.], [-10., -11., -12.]],
                [[-13., -14., -15.], [-16., -17., -18.]],
            ]],
            device,
        )
    }

    /// Reference output for slopes `[1, 2, 4]` along the last axis.
    fn last_dim_expected() -> TensorData {
        TensorData::from([[
            [[-1f32, -4., -12.], [-4., -10., -24.]],
            [[-7., -16., -36.], [-10., -22., -48.]],
            [[-13., -28., -60.], [-16., -34., -72.]],
        ]])
    }

    /// Reference output for slopes `[1, 2, 4]` along the channel axis.
    fn channel_expected() -> TensorData {
        TensorData::from([[
            [[-1f32, -2., -3.], [-4., -5., -6.]],
            [[-14., -16., -18.], [-20., -22., -24.]],
            [[-52., -56., -60.], [-64., -68., -72.]],
        ]])
    }

    #[test]
    fn prelu_last_dim_slope() {
        let device = Default::default();
        let model = prelu_last_dim_slope::Model::default();
        let output = model.forward(negative_input(&device));
        output.to_data().assert_eq(&last_dim_expected(), true);
    }

    #[test]
    fn prelu_channels_last_slope() {
        let device = Default::default();
        let model = prelu_channels_last_slope::Model::default();
        let output = model.forward(negative_input(&device));
        output.to_data().assert_eq(&last_dim_expected(), true);
    }

    #[test]
    fn prelu_elementwise_slope() {
        let device = Default::default();
        let model = prelu_elementwise_slope::Model::default();
        let output = model.forward(negative_input(&device));
        let expected = TensorData::from([[
            [[0f32, -2., -6.], [-12., -20., -30.]],
            [[-42., -56., -72.], [-90., -110., -132.]],
            [[-156., -182., -210.], [-240., -272., -306.]],
        ]]);
        output.to_data().assert_eq(&expected, true);
    }

    /// Before opset 7 a 1-D slope is per channel, not broadcast along the last axis.
    #[test]
    fn prelu_legacy_channel_slope() {
        let device = Default::default();
        let model = prelu_legacy_channel_slope::Model::default();
        let output = model.forward(negative_input(&device));
        output.to_data().assert_eq(&channel_expected(), true);
    }

    #[test]
    fn prelu_legacy_runtime_channel_slope() {
        let device = Default::default();
        let model = prelu_legacy_runtime_channel_slope::Model::default();
        let slope = Tensor::<1>::from_floats([1., 2., 4.], &device);
        let output = model.forward(negative_input(&device), slope);
        output.to_data().assert_eq(&channel_expected(), true);
    }
}
