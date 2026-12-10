use crate::include_models;
include_models!(rms_norm, rms_norm_f16_axis);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Device, Tensor, TensorData, Tolerance};

    #[test]
    fn rms_norm() {
        let device = Device::default();
        let model =
            rms_norm::Model::from_file(concat!(env!("OUT_DIR"), "/model/rms_norm.bpk"), &device);

        let input = Tensor::<3>::from_data(
            TensorData::from([
                [
                    [-12f32, -11., -10., -9.],
                    [-8., -7., -6., -5.],
                    [-4., -3., -2., -1.],
                ],
                [[0., 1., 2., 3.], [4., 5., 6., 7.], [8., 9., 10., 11.]],
            ]),
            (&device, DType::F32),
        );
        let output = model.forward(input);
        let expected = TensorData::from([
            [
                [-0.99385613f32, -1.5112528, -1.166732, -0.93641365],
                [-1.0607793, -1.5396972, -1.1207665, -0.83289075],
                [-1.2773467, -1.589177, -0.89972055, -0.40117308],
            ],
            [
                [0.0, 0.7754383, 1.317055, 1.7617704],
                [0.6232817, 1.2923989, 1.3170568, 1.3702676],
                [0.7314071, 1.3649409, 1.287947, 1.2634115],
            ],
        ]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn rms_norm_f16_axis() {
        let device = Device::default();
        let model = rms_norm_f16_axis::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/rms_norm_f16_axis.bpk"),
            &device,
        );

        let input = Tensor::<3>::from_data(
            TensorData::from([
                [
                    [-0.502f32, 1.803, 0.9277, 0.3945],
                    [-1.376, -1.376, -1.768, 1.465],
                    [0.4045, 0.8325, -1.918, 1.88],
                ],
                [
                    [1.33, -1.15, -1.272, -1.267],
                    [-0.783, 0.099, -0.2722, -0.835],
                    [0.4475, -1.442, -0.8315, -0.5347],
                ],
            ]),
            (&device, DType::F16),
        );
        let scale = Tensor::<2>::from_data(
            TensorData::from([
                [0.956f32, 1.285, 0.6997, 1.015],
                [1.093, 0.5464, 1.107, 0.6704],
                [0.565, 1.449, 1.466, 1.309],
            ]),
            (&device, DType::F16),
        );
        let output = model.forward(input, scale);
        assert_eq!(output.dtype(), DType::F16);

        let expected = TensorData::from([
            [
                [-0.3162f32, 1.526, 0.4277, 0.2637],
                [-0.9907, -0.4954, -1.29, 0.647],
                [0.1506, 0.795, -1.853, 1.621],
            ],
            [
                [1.069, -1.243, -0.7485, -1.081],
                [-0.7197, 0.0455, -0.2534, -0.4707],
                [0.2126, -1.758, -1.025, -0.5884],
            ],
        ]);
        output
            .cast(DType::F32)
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::absolute(1e-2));
    }
}
