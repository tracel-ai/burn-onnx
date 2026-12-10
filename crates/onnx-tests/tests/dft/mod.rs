use crate::include_models;
include_models!(
    dft_axis_name,
    dft_onesided,
    dft_full,
    dft_length,
    dft_complex,
    dft_inverse_length,
    dft_irfft,
    dft_runtime_axis
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dft_onesided() {
        let device = Default::default();
        let model: dft_onesided::Model = dft_onesided::Model::new(&device);

        // Input: [1, 8, 1] real signal [1, 2, 3, 4, 5, 6, 7, 8]
        let input = burn::tensor::Tensor::<3>::from_floats(
            [[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]]],
            &device,
        );

        let output = model.forward(input);

        // Expected onesided DFT output: [1, 5, 2]
        let expected = burn::tensor::Tensor::<3>::from_floats(
            [[
                [36.0f32, 0.0],
                [-4.0, 9.656_855],
                [-4.0, 4.0],
                [-4.0, 1.656_854_3],
                [-4.0, 0.0],
            ]],
            &device,
        );

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected.to_data(), burn::tensor::Tolerance::default());
    }

    #[test]
    fn dft_full_spectrum() {
        let device = Default::default();
        let model: dft_full::Model = dft_full::Model::new(&device);

        // Input: [1, 8, 1] real signal [1, 2, 3, 4, 5, 6, 7, 8]
        let input = burn::tensor::Tensor::<3>::from_floats(
            [[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]]],
            &device,
        );

        let output = model.forward(input);

        // Expected full DFT output: [1, 8, 2]
        // Full spectrum = onesided + conjugate mirror
        let expected = burn::tensor::Tensor::<3>::from_floats(
            [[
                [36.0f32, 0.0],
                [-4.0, 9.656_855],
                [-4.0, 4.0],
                [-4.0, 1.656_854_3],
                [-4.0, 0.0],
                [-4.0, -1.656_854_3],
                [-4.0, -4.0],
                [-4.0, -9.656_855],
            ]],
            &device,
        );

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected.to_data(), burn::tensor::Tolerance::default());
    }

    #[test]
    fn dft_length_pads_and_truncates() {
        let device = Default::default();
        let model: dft_length::Model = dft_length::Model::new(&device);

        let input =
            burn::tensor::Tensor::<3>::from_floats([[[1.0], [2.0], [3.0], [4.0], [5.0]]], &device);

        let (padded, truncated) = model.forward(input);

        let expected_padded = burn::tensor::Tensor::<3>::from_floats(
            [[
                [15.0f32, 0.0],
                [-5.414_213_7, -7.242_640_5],
                [3.0, 2.0],
                [-2.585_786_3, -1.242_640_7],
                [3.0, 0.0],
            ]],
            &device,
        );
        let expected_truncated = burn::tensor::Tensor::<3>::from_floats(
            [[[10.0f32, 0.0], [-2.0, 2.0], [-2.0, 0.0], [-2.0, -2.0]]],
            &device,
        );

        padded.to_data().assert_approx_eq::<f32>(
            &expected_padded.to_data(),
            burn::tensor::Tolerance::default(),
        );
        truncated.to_data().assert_approx_eq::<f32>(
            &expected_truncated.to_data(),
            burn::tensor::Tolerance::default(),
        );
    }

    #[test]
    fn dft_complex_and_inverse() {
        let device = Default::default();
        let model: dft_complex::Model = dft_complex::Model::new(&device);

        let x = burn::tensor::Tensor::<1, burn::tensor::Int>::arange(0..16, &device)
            .float()
            .mul_scalar(0.5)
            .sub_scalar(2.0)
            .reshape([1, 8, 2]);
        let r = burn::tensor::Tensor::<3>::from_floats(
            [[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]]],
            &device,
        );

        let (spectrum, roundtrip, real_inverse) = model.forward(x.clone(), r);

        let tolerance = burn::tensor::Tolerance::absolute(1e-4);
        spectrum.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [12.0f32, 16.0],
                [-13.656_86, 5.656_85],
                [-8.0, 0.0],
                [-5.656_85, -2.343_15],
                [-4.0, -4.0],
                [-2.343_15, -5.656_85],
                [0.0, -8.0],
                [5.656_85, -13.656_86],
            ]]),
            tolerance,
        );
        roundtrip
            .to_data()
            .assert_approx_eq::<f32>(&x.to_data(), tolerance);
        real_inverse.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [4.5f32, 0.0],
                [-0.5, -1.207_11],
                [-0.5, -0.5],
                [-0.5, -0.207_11],
                [-0.5, 0.0],
                [-0.5, 0.207_11],
                [-0.5, 0.5],
                [-0.5, 1.207_11],
            ]]),
            tolerance,
        );
    }

    #[test]
    fn dft_inverse_with_dft_length() {
        // Expected values from dft_inverse_length.py (onnx ReferenceEvaluator).
        let device = Default::default();
        let model = dft_inverse_length::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/dft_inverse_length.bpk"),
            &device,
        );
        let values: alloc::vec::Vec<f32> = (0..16).map(|v| v as f32 * 0.5 - 2.0).collect();
        let x = burn::tensor::Tensor::<3>::from_data(
            burn::tensor::TensorData::new(values, [1, 8, 2]),
            &device,
        );

        let (truncated, padded) = model.forward(x);

        let tolerance = burn::tensor::Tolerance::absolute(1e-4);
        truncated.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [-0.5f32, 0.0],
                [0.0, -1.0],
                [-0.5, -0.5],
                [-1.0, 0.0],
            ]]),
            tolerance,
        );
        padded.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [0.75f32, 1.0],
                [-1.48159, -0.0364],
                [0.35355, -0.85355],
                [-0.21009, 0.24208],
                [0.0, -0.5],
                [-0.0246, 0.19457],
                [-0.14645, -0.35355],
                [0.06143, 0.14863],
                [-0.25, -0.25],
                [0.12359, 0.0989],
                [-0.35355, -0.14645],
                [0.1842, 0.02753],
                [-0.5, 0.0],
                [0.2576, -0.13207],
                [-0.85355, 0.35355],
                [0.08945, -1.29323],
            ]]),
            tolerance,
        );
    }

    #[test]
    fn dft_runtime_axis_non_pow2() {
        // Expected values from dft_runtime_axis.py (onnx ReferenceEvaluator). The axis is a
        // forward() argument, and both signal axes have non-power-of-two lengths (3 and 5).
        let device = Default::default();
        let model = dft_runtime_axis::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/dft_runtime_axis.bpk"),
            &device,
        );
        // np.random.seed(42); np.random.randn(1, 3, 5, 1)
        let values: alloc::vec::Vec<f32> = alloc::vec![
            0.496_714_14,
            -0.138_264_3,
            0.647_688_57,
            1.523_029_8,
            -0.234_153_38,
            -0.234_136_95,
            1.579_212_8,
            0.767_434_7,
            -0.469_474_38,
            0.542_560_04,
            -0.463_417_68,
            -0.465_729_74,
            0.241_962_27,
            -1.913_280_2,
            -1.724_917_9,
        ];
        let x = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(values, [1, 3, 5, 1]),
            &device,
        );
        let tolerance = burn::tensor::Tolerance::absolute(1e-4);

        // axis = 1 (length 3)
        let (full, half) = model.forward(x.clone(), 1);
        let expected_full = burn::tensor::TensorData::from([[
            [
                [-0.200_840_49f32, 0.0],
                [0.975_218_77, 0.0],
                [1.657_085_5, 0.0],
                [-0.859_724_8, 0.0],
                [-1.416_511_2, 0.0],
            ],
            [
                [0.845_491_47, -0.198_562_93],
                [-0.695_005_83, -1.770_972_1],
                [0.142_990_08, -0.455_072_5],
                [2.714_407_2, -1.250_372_5],
                [0.357_025_56, -1.963_693_5],
            ],
            [
                [0.845_491_47, 0.198_562_93],
                [-0.695_005_83, 1.770_972_1],
                [0.142_990_08, 0.455_072_5],
                [2.714_407_2, 1.250_372_5],
                [0.357_025_56, 1.963_693_5],
            ],
        ]]);
        full.to_data()
            .assert_approx_eq::<f32>(&expected_full, tolerance);
        half.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [
                    [-0.200_840_49f32, 0.0],
                    [0.975_218_77, 0.0],
                    [1.657_085_5, 0.0],
                    [-0.859_724_8, 0.0],
                    [-1.416_511_2, 0.0],
                ],
                [
                    [0.845_491_47, -0.198_562_93],
                    [-0.695_005_83, -1.770_972_1],
                    [0.142_990_08, -0.455_072_5],
                    [2.714_407_2, -1.250_372_5],
                    [0.357_025_56, -1.963_693_5],
                ],
            ]]),
            tolerance,
        );

        // axis = -2 counts from the end of the rank-4 input: axis 2 (length 5)
        let (full, half) = model.forward(x, -2);
        full.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [
                    [2.295_014_9f32, 0.0],
                    [-1.374_517_3, 0.423_316_75],
                    [1.468_795_2, -0.888_861_2],
                    [1.468_795_2, 0.888_861_2],
                    [-1.374_517_3, -0.423_316_75],
                ],
                [
                    [2.185_596_2, 0.0],
                    [0.180_471_93, -1.712_952_3],
                    [-1.858_612_4, 0.567_041_3],
                    [-1.858_612_4, -0.567_041_3],
                    [0.180_471_93, 1.712_952_3],
                ],
                [
                    [-4.325_383, 0.0],
                    [0.211_759_63, -2.464_378_8],
                    [0.792_387_84, 1.309_625_3],
                    [0.792_387_84, -1.309_625_3],
                    [0.211_759_63, 2.464_378_8],
                ],
            ]]),
            tolerance,
        );
        half.to_data().assert_approx_eq::<f32>(
            &burn::tensor::TensorData::from([[
                [
                    [2.295_014_9f32, 0.0],
                    [-1.374_517_3, 0.423_316_75],
                    [1.468_795_2, -0.888_861_2],
                ],
                [
                    [2.185_596_2, 0.0],
                    [0.180_471_93, -1.712_952_3],
                    [-1.858_612_4, 0.567_041_3],
                ],
                [
                    [-4.325_383, 0.0],
                    [0.211_759_63, -2.464_378_8],
                    [0.792_387_84, 1.309_625_3],
                ],
            ]]),
            tolerance,
        );
    }
}

#[test]
fn runtime_axis_does_not_shadow_data() {
    use burn::tensor::Tensor;
    let device = Default::default();
    let model = dft_axis_name::Model::from_file(
        concat!(env!("OUT_DIR"), "/model/dft_axis_name.bpk"),
        &device,
    );
    let (full, half) = model.forward(Tensor::<4>::ones([1, 3, 5, 1], &device), 1);
    assert_eq!(full.dims(), [1, 3, 5, 2]);
    assert_eq!(half.dims(), [1, 2, 5, 2]);
    for (i, v) in full
        .into_data()
        .try_into_vec::<f32>()
        .unwrap()
        .iter()
        .enumerate()
    {
        let expected = if i < 10 && i % 2 == 0 { 3. } else { 0. };
        assert!((v - expected).abs() < 1e-4);
    }
}

/// The graph input is named `re`, like a temporary of the generated code.
#[test]
fn irfft_real_output() {
    use burn::tensor::{DType, Tensor, TensorData, Tolerance};
    let device = Default::default();
    let model =
        dft_irfft::Model::from_file(concat!(env!("OUT_DIR"), "/model/dft_irfft.bpk"), &device);
    let spectrum = Tensor::<3>::from_data(
        [[[3.0f32, 0.0], [-1.0, 2.0], [0.5, -1.5], [2.0, 0.0]]],
        (&device, DType::F32),
    );
    let (default_len, padded, truncated) = model.forward(spectrum);

    // Expected values from dft_irfft.py (onnx ReferenceEvaluator).
    let tolerance = Tolerance::<f32>::absolute(1e-5);
    default_len.to_data().assert_approx_eq::<f32>(
        &TensorData::from([[
            [0.666667f32],
            [-0.227671],
            [-0.093696],
            [0.666667],
            [1.92703],
            [0.061004],
        ]]),
        tolerance,
    );
    padded.to_data().assert_approx_eq::<f32>(
        &TensorData::from([[
            [0.666667f32],
            [0.002759],
            [-0.355573],
            [0.159758],
            [0.038776],
            [0.771319],
            [1.506909],
            [0.291798],
            [-0.082413],
        ]]),
        tolerance,
    );
    truncated.to_data().assert_approx_eq::<f32>(
        &TensorData::from([[[0.375f32], [-0.375], [1.375], [1.625]]]),
        tolerance,
    );
}
