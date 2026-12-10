use crate::include_models;
include_models!(swiglu, swiglu_alpha);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Device, Tensor, TensorData, Tolerance};

    fn inputs(device: &Device) -> (Tensor<3>, Tensor<3>) {
        let a = TensorData::from([
            [
                [-0.7527593f32, 2.7042859, 1.3919636, 0.5919509],
                [-2.063888, -2.0640328, -2.6514983, 2.1970568],
                [0.60669005, 1.2484355, -2.876493, 2.8194592],
            ],
            [
                [1.9946558, -1.7259654, -1.9090502, -1.899573],
                [-1.1745466, 0.14853859, -0.40832987, -1.2526251],
                [0.67111737, -2.1630368, -1.2471321, -0.8018289],
            ],
        ]);
        let b = TensorData::from([
            [
                [-0.17572007f32, 1.1407038, -1.2013049, 0.05693775],
                [0.36965826, -1.8141984, 0.43017942, -1.3179035],
                [-1.7397937, 1.7955421, 1.8625281, 1.2335894],
            ],
            [
                [-0.7815449, -1.6093116, 0.7369321, -0.23939003],
                [-1.511847, -0.01929236, -1.862446, 1.6372817],
                [-0.96488005, 0.65008914, -0.7531557, 0.08027209],
            ],
        ]);
        (
            Tensor::from_data(a, (device, DType::F32)),
            Tensor::from_data(b, (device, DType::F32)),
        )
    }

    #[test]
    fn swiglu() {
        let device = Device::default();
        let model =
            swiglu::Model::from_file(concat!(env!("OUT_DIR"), "/model/swiglu.bpk"), &device);
        let (a, b) = inputs(&device);

        let expected = TensorData::from([
            [
                [
                    4.2357121e-02f32,
                    2.8913081e+00,
                    -1.3392525e+00,
                    2.1699289e-02,
                ],
                [
                    -8.5949443e-02,
                    4.2179567e-01,
                    -7.5163119e-02,
                    -2.6059144e+00,
                ],
                [-6.8311417e-01, 1.7418023e+00, -2.8570688e-01, 3.2823043e+00],
            ],
            [
                [-1.3722097e+00, 4.1970995e-01, -1.8160564e-01, 5.9187356e-02],
                [4.1913402e-01, -1.5390500e-03, 3.0367419e-01, -4.5580444e-01],
                [
                    -4.2851686e-01,
                    -1.4500286e-01,
                    2.0964549e-01,
                    -1.9929459e-02,
                ],
            ],
        ]);
        model
            .forward(a, b)
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn swiglu_alpha() {
        let device = Device::default();
        let model = swiglu_alpha::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/swiglu_alpha.bpk"),
            &device,
        );
        let (a, b) = inputs(&device);

        let expected = TensorData::from([
            [
                [
                    5.3835936e-02f32,
                    2.4508023e+00,
                    -1.1158346e+00,
                    1.9328045e-02,
                ],
                [
                    -2.0042822e-01,
                    9.8367238e-01,
                    -2.3937434e-01,
                    -2.1715860e+00,
                ],
                [-6.0719585e-01, 1.4596909e+00, -1.0276692e+00, 2.7953937e+00],
            ],
            [
                [-1.1388373e+00, 8.2416469e-01, -3.9106739e-01, 1.2683928e-01],
                [6.3440031e-01, -1.4860132e-03, 3.4156394e-01, -7.1442509e-01],
                [
                    -3.7759241e-01,
                    -3.5606781e-01,
                    3.2778299e-01,
                    -2.5816118e-02,
                ],
            ],
        ]);
        model
            .forward(a, b)
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }
}
