use ndarray::{Array2, Array4};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::data::mnist::Mnist;
use crate::neural_network::network::{LayerKind, Network};
use crate::neural_network::optimizers::Optimizer;
use crate::neural_network::evaluation::evaluate;

const NUM_CLASSES: usize = 10;

#[derive(Clone, Debug)]
pub struct TrainingResult {
    pub epoch: usize,
    pub average_loss: f32,
    pub correct_predictions: usize,
    pub total_images: usize,
    pub accuracy: f32,
    pub validation_loss: f32,
    pub validation_accuracy: f32,
}

#[derive(Clone, Debug)]
pub struct TrainingOutcome {
    pub history: Vec<TrainingResult>,
    pub epochs_run: usize,
    pub best_epoch: usize,
    pub best_validation_loss: f32,
    pub best_validation_accuracy: f32,
}

#[derive(Clone, Debug)]
pub struct EarlyStopping {
    pub patience: usize,
    pub min_delta: f32,
}

pub fn train<O: Optimizer>(
    network: &mut Network,
    dataset: &Mnist,
    validation_dataset: &Mnist,
    activations: &[&str],
    optimizer: &mut O,
    epochs: usize,
    batch_size: usize,
    seed: u64,
    early_stopping: EarlyStopping,
) -> TrainingOutcome {
    assert!(batch_size > 0, "Batch size must be greater than zero");
    assert!(!network.layers.is_empty(), "Network must have at least one layer");
    assert!(dataset.rows > 0 && dataset.cols > 0);
    assert!(!dataset.labels.is_empty(), "Training dataset must not be empty");

    let image_size = dataset.rows * dataset.cols;

    let output_size = match network.layers.last().unwrap() {
        LayerKind::Dense(layer) => layer.output_size(),
        _ => panic!("The network must end with a Dense layer"),
    };

    assert_eq!(output_size, NUM_CLASSES);
    assert_eq!(
        dataset.images.len(),
        dataset.labels.len() * image_size,
        "Dataset image and label counts do not match"
    );

    assert!(
        early_stopping.patience > 0,
        "Early stopping patience must be greater than zero"
    );
    assert!(
        early_stopping.min_delta >= 0.0,
        "Early stopping min_delta cannot be negative"
    );

    let mut best_validation_loss = f32::INFINITY;
    let mut epochs_without_improvement = 0;
    let mut best_parameters: Option<Vec<ndarray::ArrayD<f32>>> = None;
    let mut best_epoch = 0;
    let mut best_validation_accuracy = 0.0_f32;

    let total_images = dataset.labels.len();
    let mut history = Vec::with_capacity(epochs);

    let mut rng = StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..total_images).collect();

    for epoch in 0..epochs {
        indices.shuffle(&mut rng);

        let mut total_loss = 0.0;
        let mut correct_predictions = 0;

        for batch_start in (0..total_images).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(total_images);
            let current_batch_size = batch_end - batch_start;

            let mut input_values =
                Vec::with_capacity(current_batch_size * image_size);
            let mut target_values =
                Vec::with_capacity(current_batch_size * NUM_CLASSES);

            for position in batch_start..batch_end {
                let dataset_index = indices[position];

                input_values.extend(dataset.get_prepared_image(dataset_index));

                let label = dataset.labels[dataset_index] as usize;
                assert!(label < NUM_CLASSES, "Invalid MNIST label");

                for class in 0..NUM_CLASSES {
                    target_values.push(if class == label { 1.0 } else { 0.0 });
                }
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
                    .expect("Input batch has an invalid shape")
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
                    .expect("CNN input batch has an invalid shape")
                    .into_dyn()
                }

                _ => panic!(
                    "The first network layer must be Dense or Conv2D"
                ),
            };

            let targets = Array2::from_shape_vec(
                (current_batch_size, NUM_CLASSES),
                target_values,
            )
            .expect("Target batch has an invalid shape");

            let (predictions, cache) = network.forward(&inputs, activations);

            let predictions = predictions
                .into_dimensionality::<ndarray::Ix2>()
                .expect("Network output must be a 2D classification tensor");

            for row in 0..current_batch_size {
                let actual = dataset.labels[indices[batch_start + row]] as usize;

                let predicted = predictions
                    .row(row)
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(index, _)| index)
                    .unwrap();

                if predicted == actual {
                    correct_predictions += 1;
                }

                let probability = predictions[[row, actual]].max(1e-7);
                total_loss -= probability.ln();
            }

            let gradients =
                network.backward(&predictions, &targets, &cache, activations);

            let mut parameters = network.parameters_mut();
            optimizer.update(&mut parameters, &gradients);
        }

        let average_loss = total_loss / total_images as f32;
        let accuracy = correct_predictions as f32 / total_images as f32;

        let validation_result =
            evaluate(network, validation_dataset, activations);

        let validation_loss = validation_result.average_loss;

        history.push(TrainingResult {
            epoch: epoch + 1,
            average_loss,
            correct_predictions,
            total_images,
            accuracy,
            validation_loss,
            validation_accuracy: validation_result.accuracy,
        });

        // Progress report, printed as soon as the epoch finishes.
        println!(
            "Epoch {}/{} | Training loss: {:.4} | Training accuracy: {:.2}% | Validation loss: {:.4} | Validation accuracy: {:.2}%",
            epoch + 1,
            epochs,
            average_loss,
            accuracy * 100.0,
            validation_loss,
            validation_result.accuracy * 100.0,
        );

        if validation_loss < best_validation_loss - early_stopping.min_delta {
            best_validation_loss = validation_loss;
            best_epoch = epoch + 1;
            best_validation_accuracy = validation_result.accuracy;
            epochs_without_improvement = 0;

            best_parameters = Some(
                network
                    .parameters()
                    .iter()
                    .map(|parameter| parameter.values.clone())
                    .collect(),
            );
        } else {
            epochs_without_improvement += 1;
        }

        if epochs_without_improvement >= early_stopping.patience {
            println!(
                "Early stopping at epoch {}. Best validation loss: {:.4}",
                epoch + 1,
                best_validation_loss
            );
            break;
        }
    }

    // Restore parameters from the best validation epoch.
    if let Some(best_parameters) = best_parameters {
        let mut parameters = network.parameters_mut();

        assert_eq!(
            parameters.len(),
            best_parameters.len(),
            "Saved parameter count does not match network"
        );

        for (parameter, best_values) in
            parameters.iter_mut().zip(best_parameters)
        {
            parameter.values = best_values;
        }
    }

    TrainingOutcome {
        epochs_run: history.len(),
        history,
        best_epoch,
        best_validation_loss,
        best_validation_accuracy,
    }
}