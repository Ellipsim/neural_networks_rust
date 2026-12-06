use ndarray::{Array2, Array4, Ix2};

use crate::data::mnist::Mnist;
use crate::neural_network::network::{LayerKind, Network};

const NUM_CLASSES: usize = 10;
const EVALUATION_BATCH_SIZE: usize = 256;

#[derive(Clone, Debug)]
pub struct ConfusionMatrix {
    pub counts: Vec<Vec<usize>>,
}

impl ConfusionMatrix {
    pub fn new() -> Self {
        Self {
            counts: vec![vec![0; NUM_CLASSES]; NUM_CLASSES],
        }
    }

    pub fn update(&mut self, actual: usize, predicted: usize) {
        assert!(actual < NUM_CLASSES);
        assert!(predicted < NUM_CLASSES);

        self.counts[actual][predicted] += 1;
    }

    pub fn get(&self, actual: usize, predicted: usize) -> usize {
        self.counts[actual][predicted]
    }
}

impl Default for ConfusionMatrix {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct EvaluationResult {
    pub average_loss: f32,
    pub correct_predictions: usize,
    pub total_images: usize,
    pub accuracy: f32,
    pub confusion_matrix: ConfusionMatrix,
}

pub fn evaluate(
    network: &Network,
    dataset: &Mnist,
    activations: &[&str],
) -> EvaluationResult {
    assert!(!network.layers.is_empty(), "Network must have at least one layer");
    assert!(dataset.rows > 0 && dataset.cols > 0);

    let image_size = dataset.rows * dataset.cols;

    let output_size = match network.layers.last().unwrap() {
        LayerKind::Dense(layer) => layer.output_size(),
        _ => panic!("The network must end with a Dense layer"),
    };

    assert_eq!(
        output_size,
        NUM_CLASSES,
        "This evaluation implementation expects 10 output classes"
    );

    assert_eq!(
        dataset.images.len(),
        dataset.labels.len() * image_size,
        "Dataset image and label counts do not match"
    );

    let total_images = dataset.labels.len();

    let mut total_loss = 0.0;
    let mut correct_predictions = 0;
    let mut confusion_matrix = ConfusionMatrix::new();

    for batch_start in (0..total_images).step_by(EVALUATION_BATCH_SIZE) {
        let batch_end =
            (batch_start + EVALUATION_BATCH_SIZE).min(total_images);

        let current_batch_size = batch_end - batch_start;

        let mut input_values =
            Vec::with_capacity(current_batch_size * image_size);

        for index in batch_start..batch_end {
            input_values.extend(dataset.get_prepared_image(index));
        }

        // Build either a flattened dense input or a 4D CNN input.
        let inputs = match &network.layers[0] {
            LayerKind::Dense(layer) => {
                assert_eq!(
                    image_size,
                    layer.input_size(),
                    "Image size must match the dense network input size"
                );

                Array2::from_shape_vec(
                    (current_batch_size, image_size),
                    input_values,
                )
                .expect("Evaluation batch has an invalid shape")
                .into_dyn()
            }

            LayerKind::Conv2D(layer) => {
                assert_eq!(
                    layer.input_channels(),
                    1,
                    "MNIST CNN input must have one channel"
                );

                Array4::from_shape_vec(
                    (
                        current_batch_size,
                        1,
                        dataset.rows,
                        dataset.cols,
                    ),
                    input_values,
                )
                .expect("CNN evaluation batch has an invalid shape")
                .into_dyn()
            }

            _ => panic!(
                "The first network layer must be Dense or Conv2D"
            ),
        };

        let (predictions, _) = network.forward(&inputs, activations);

        let predictions = predictions
            .into_dimensionality::<Ix2>()
            .expect("Network output must be a 2D classification tensor");

        for row in 0..current_batch_size {
            let actual = dataset.labels[batch_start + row] as usize;
            assert!(actual < NUM_CLASSES, "Invalid MNIST label");

            let predicted = predictions
                .row(row)
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(index, _)| index)
                .expect("Prediction row must not be empty");

            if predicted == actual {
                correct_predictions += 1;
            }

            confusion_matrix.update(actual, predicted);

            let probability = predictions[[row, actual]].max(1e-7);
            total_loss -= probability.ln();
        }
    }

    let average_loss = if total_images > 0 {
        total_loss / total_images as f32
    } else {
        0.0
    };

    let accuracy = if total_images > 0 {
        correct_predictions as f32 / total_images as f32
    } else {
        0.0
    };

    EvaluationResult {
        average_loss,
        correct_predictions,
        total_images,
        accuracy,
        confusion_matrix,
    }
}