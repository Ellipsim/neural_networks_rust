use ndarray::{Array1, Array2, Array4, ArrayD, Ix2};

use neural_networks_rust::neural_network::layer::conv2d::Conv2D;
use neural_networks_rust::neural_network::layer::dense::DenseLayer;
use neural_networks_rust::neural_network::layer::flatten::Flatten;
use neural_networks_rust::neural_network::layer::max_pool2d::MaxPool2D;
use neural_networks_rust::neural_network::network::{LayerKind, Network};

// The network works in f32, so a very small epsilon would be dominated by
// rounding error; 1e-3 is a good compromise for central differences.
const EPSILON: f32 = 1e-3;

/// Mean cross-entropy of the batch, accumulated in f64.
fn loss(network: &Network, inputs: &ArrayD<f32>, targets: &Array2<f32>, acts: &[&str]) -> f64 {
    let (pred, _) = network.forward(inputs, acts);
    let pred = pred.into_dimensionality::<Ix2>().unwrap();

    let mut total = 0.0f64;
    for (p, t) in pred.iter().zip(targets.iter()) {
        if *t > 0.0 {
            total -= (*t as f64) * (p.max(1e-7) as f64).ln();
        }
    }

    total / pred.nrows() as f64
}

fn set_param(network: &mut Network, param: usize, index: usize, value: f32) {
    *network.parameters_mut()[param]
        .values
        .iter_mut()
        .nth(index)
        .unwrap() = value;
}

/// Compares the analytic gradient of every parameter with central differences.
fn check_gradients(
    mut network: Network,
    inputs: ArrayD<f32>,
    targets: Array2<f32>,
    acts: &[&str],
) {
    let (pred, cache) = network.forward(&inputs, acts);
    let pred = pred.into_dimensionality::<Ix2>().unwrap();
    let grads = network.backward(&pred, &targets, &cache, acts);

    let n_params = network.parameters().len();
    assert_eq!(n_params, grads.parameters.len());

    for p in 0..n_params {
        let n_elems = network.parameters()[p].values.len();

        for k in 0..n_elems {
            let analytic = *grads.parameters[p].values.iter().nth(k).unwrap() as f64;
            let original = *network.parameters()[p].values.iter().nth(k).unwrap();

            set_param(&mut network, p, k, original + EPSILON);
            let plus = loss(&network, &inputs, &targets, acts);

            set_param(&mut network, p, k, original - EPSILON);
            let minus = loss(&network, &inputs, &targets, acts);

            set_param(&mut network, p, k, original);

            let numeric = (plus - minus) / (2.0 * EPSILON as f64);
            let diff = (analytic - numeric).abs();
            let scale = analytic.abs().max(numeric.abs());

            assert!(
                diff <= 1e-3 + 3e-2 * scale,
                "Wrong gradient for parameter {p}, element {k}: analytic = {analytic}, numeric = {numeric}"
            );
        }
    }
}

#[test]
fn gradient_check_mlp() {
    let network = Network::from_random(&[4, 5, 3], "sigmoid", Some(7));

    let inputs = Array2::from_shape_fn((3, 4), |(i, j)| (((i * 4 + j) as f32) * 0.37).sin()).into_dyn();
    let targets = Array2::from_shape_fn((3, 3), |(i, j)| if j == (i + 1) % 3 { 1.0 } else { 0.0 });

    check_gradients(network, inputs, targets, &["sigmoid", "softmax"]);
}

#[test]
fn gradient_check_small_cnn() {
    let conv_weights = Array4::from_shape_fn((2, 1, 3, 3), |(o, _, y, x)| {
        (((o * 9 + y * 3 + x) as f32) * 0.91).cos() * 0.5
    });
    let conv_biases = Array1::from(vec![0.1, -0.1]);
    let dense_weights =
        Array2::from_shape_fn((8, 3), |(i, j)| (((i * 3 + j) as f32) * 0.53).sin() * 0.5);
    let dense_biases = Array2::zeros((1, 3));

    // 1x6x6 -> conv 3x3 -> 2x4x4 -> max-pool 2x2 -> 2x2x2 -> flatten (8) -> dense (3)
    let network = Network::new(vec![
        LayerKind::Conv2D(Conv2D::new(conv_weights, conv_biases, 1)),
        LayerKind::MaxPool2D(MaxPool2D::new(2, 2, 2)),
        LayerKind::Flatten(Flatten::new()),
        LayerKind::Dense(DenseLayer::new(dense_weights, dense_biases)),
    ]);

    let inputs = Array4::from_shape_fn((2, 1, 6, 6), |(n, _, y, x)| {
        (((n * 36 + y * 6 + x) as f32) * 0.73).sin()
    })
    .into_dyn();
    let targets = Array2::from_shape_fn((2, 3), |(i, j)| if j == i { 1.0 } else { 0.0 });

    check_gradients(
        network,
        inputs,
        targets,
        &["sigmoid", "linear", "linear", "softmax"],
    );
}