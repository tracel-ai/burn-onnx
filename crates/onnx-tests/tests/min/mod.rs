// Import the shared macro
use crate::include_models;
include_models!(min, min_broadcast, min_variadic);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn min() {
        let device = Default::default();

        let model: min::Model = min::Model::new(&device);
        let input1 = Tensor::<2>::from_floats([[-1.0, 42.0, 0.0, 42.0]], &device);
        let input2 = Tensor::<2>::from_floats([[2.0, 4.0, 42.0, 25.0]], &device);

        let output = model.forward(input1, input2);
        let expected = TensorData::from([[-1.0f32, 4.0, 0.0, 25.0]]);

        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn min_broadcast() {
        let device = Default::default();

        let model: min_broadcast::Model = min_broadcast::Model::new(&device);

        let x_3d = Tensor::<3>::from_floats(
            [
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [5.0, 6.0, 7.0, 8.0],
                    [9.0, 10.0, 11.0, 12.0],
                ],
                [
                    [13.0, 14.0, 15.0, 16.0],
                    [17.0, 18.0, 19.0, 20.0],
                    [21.0, 22.0, 23.0, 24.0],
                ],
            ],
            &device,
        );
        let y_2d = Tensor::<2>::from_floats(
            [
                [10.0, 10.0, 10.0, 10.0],
                [10.0, 10.0, 10.0, 10.0],
                [10.0, 10.0, 10.0, 10.0],
            ],
            &device,
        );
        let a_2d = y_2d.clone();
        let b_3d = x_3d.clone();

        let (result1, result2) = model.forward(x_3d, y_2d, a_2d, b_3d);

        let expected = TensorData::from([
            [
                [1.0f32, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 10.0, 10.0],
            ],
            [
                [10.0, 10.0, 10.0, 10.0],
                [10.0, 10.0, 10.0, 10.0],
                [10.0, 10.0, 10.0, 10.0],
            ],
        ]);

        // Both directions should produce the same result (min is commutative)
        result1.to_data().assert_eq(&expected, true);
        result2.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn min_variadic() {
        let device = Default::default();
        let model = min_variadic::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/min_variadic.bpk"),
            &device,
        );

        let a = Tensor::<1>::from_floats([1.0, 5.0, -2.0], &device);
        let b = Tensor::<2>::from_floats([[0.0, 6.0, -3.0], [2.0, 4.0, -1.0]], &device);
        let c = Tensor::<3>::from_floats([[[3.0, 0.0, -2.5]], [[-1.0, 7.0, 0.5]]], &device);

        let (one, three) = model.forward(a, b, c);

        one.to_data()
            .assert_eq(&TensorData::from([1.0f32, 5.0, -2.0]), true);
        three.to_data().assert_eq(
            &TensorData::from([
                [[0.0f32, 0.0, -3.0], [1.0, 0.0, -2.5]],
                [[-1.0, 5.0, -3.0], [-1.0, 4.0, -2.0]],
            ]),
            true,
        );
    }
}
