// Import the shared macro
use crate::include_models;
include_models!(mean, mean_scalar);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn mean_tensor_and_tensor() {
        let device = Default::default();
        let model: mean::Model = mean::Model::default();

        let input1 = Tensor::<1>::from_floats([1., 2., 3., 4.], &device);
        let input2 = Tensor::<1>::from_floats([2., 2., 4., 0.], &device);
        let input3 = Tensor::<1>::from_floats([3., 2., 5., -4.], &device);

        let output = model.forward(input1, input2, input3);
        let expected = TensorData::from([2.0f32, 2., 4., 0.]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn mean_of_scalars() {
        let device = Default::default();
        let model = mean_scalar::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/mean_scalar.bpk"),
            &device,
        );

        let (mean_f32, mean_f16) = model.forward(
            1.0,
            2.0,
            4.5,
            half::f16::from_f32(1.5),
            half::f16::from_f32(2.0),
        );

        assert_eq!(mean_f32, 2.5);
        assert_eq!(mean_f16, half::f16::from_f32(1.75));
    }
}
