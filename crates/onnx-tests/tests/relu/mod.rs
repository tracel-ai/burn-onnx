use crate::include_models;
include_models!(relu, relu_scalar);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn relu() {
        // Initialize the model without weights (because the exported file does not contain them)
        let device = Default::default();
        let model: relu::Model = relu::Model::new(&device);

        // Run the model
        let input = Tensor::<2>::from_floats(
            [
                [0.33669037, 0.128_809_4, 0.23446237],
                [0.23033303, -1.122_856_4, -0.18632829],
            ],
            &device,
        );
        let output = model.forward(input);
        let expected = TensorData::from([
            [0.33669037f32, 0.128_809_4, 0.23446237],
            [0.23033303, 0.00000000, 0.00000000],
        ]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn relu_scalar() {
        use half::f16;
        let model = relu_scalar::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/relu_scalar.bpk"),
            &Device::default(),
        );

        assert_eq!(
            model.forward(1.5, f16::from_f32(2.5), 3),
            (1.5, f16::from_f32(2.5), 3)
        );
        assert_eq!(
            model.forward(-1.5, f16::from_f32(-2.5), -3),
            (0.0, f16::ZERO, 0)
        );

        // NaN propagates, as in ReferenceEvaluator
        let (a, b, _) = model.forward(f32::NAN, f16::NAN, 0);
        assert!(a.is_nan() && b.is_nan());
    }
}
