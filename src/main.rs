use std::time::Instant;

use neural_networks_rust::data::mnist::{load_dataset, split_dataset, Mnist};
use neural_networks_rust::neural_network::evaluation::evaluate;
use neural_networks_rust::neural_network::network::{LayerKind, Network};
use neural_networks_rust::neural_network::optimizers::adam::Adam;
use neural_networks_rust::neural_network::optimizers::sgd::SGD;
use neural_networks_rust::neural_network::optimizers::Optimizer;
use neural_networks_rust::neural_network::training::{
    train, EarlyStopping, TrainingOutcome,
};
use neural_networks_rust::utils::experiment::{log_experiment, ExperimentConfig};

const USAGE: &str = "\
Usage: cargo run --release -- [OPTIONS]

Options (all optional, defaults in brackets):
  --model <cnn|mlp|softmax>   Network to train [cnn]
  --hidden <a,b,...>          Hidden layer sizes for --model mlp [128,64]
  --activation <relu|sigmoid> Hidden activation for --model mlp [relu]
  --optimizer <adam|sgd>      Optimizer [adam]
  --lr <float>                Learning rate [0.001]
  --batch-size <int>          Mini-batch size [32]
  --epochs <int>              Maximum number of epochs [30]
  --seed <int>                Seed for init, split and shuffling [42]
  --patience <int>            Early stopping patience [5]
  --min-delta <float>         Early stopping minimum improvement [0.001]
  --validation-size <int>     Images held out for validation [10000]
  --notes <text>              Free text saved in experiments.csv []
  --help                      Show this message

Examples:
  cargo run --release -- --model softmax --optimizer sgd --lr 0.1
  cargo run --release -- --model mlp --hidden 256 --activation sigmoid --optimizer sgd --lr 0.1
  cargo run --release -- --model cnn --lr 0.0003 --notes \"E2 adam lr=0.0003\"
";

#[derive(Clone, Debug)]
struct Args {
    model: String,
    hidden: Vec<usize>,
    activation: String,
    optimizer: String,
    learning_rate: f32,
    batch_size: usize,
    epochs: usize,
    seed: u64,
    patience: usize,
    min_delta: f32,
    validation_size: usize,
    notes: String,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: "cnn".to_string(),
            hidden: vec![128, 64],
            activation: "relu".to_string(),
            optimizer: "adam".to_string(),
            learning_rate: 0.001,
            batch_size: 32,
            epochs: 30,
            seed: 42,
            patience: 5,
            min_delta: 0.001,
            validation_size: 10_000,
            notes: String::new(),
        }
    }
}

fn parse_value<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("Invalid value '{value}' for {flag}"))
}

impl Args {
    /// Returns Ok(None) when --help was requested.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Option<Self>, String> {
        let mut args = Self::default();
        let mut iterator = arguments;

        while let Some(flag) = iterator.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }

            let value = iterator
                .next()
                .ok_or_else(|| format!("Missing value for {flag}"))?;

            match flag.as_str() {
                "--model" => args.model = value,
                "--hidden" => {
                    args.hidden = value
                        .split(',')
                        .map(|part| parse_value::<usize>(&flag, part.trim()))
                        .collect::<Result<Vec<_>, _>>()?;
                }
                "--activation" => args.activation = value,
                "--optimizer" => args.optimizer = value,
                "--lr" => args.learning_rate = parse_value(&flag, &value)?,
                "--batch-size" => args.batch_size = parse_value(&flag, &value)?,
                "--epochs" => args.epochs = parse_value(&flag, &value)?,
                "--seed" => args.seed = parse_value(&flag, &value)?,
                "--patience" => args.patience = parse_value(&flag, &value)?,
                "--min-delta" => args.min_delta = parse_value(&flag, &value)?,
                "--validation-size" => args.validation_size = parse_value(&flag, &value)?,
                "--notes" => args.notes = value,
                _ => return Err(format!("Unknown option: {flag}")),
            }
        }

        args.validate()?;
        Ok(Some(args))
    }

    fn validate(&self) -> Result<(), String> {
        if !["cnn", "mlp", "softmax"].contains(&self.model.as_str()) {
            return Err(format!("Unknown model '{}'", self.model));
        }
        if !["adam", "sgd"].contains(&self.optimizer.as_str()) {
            return Err(format!("Unknown optimizer '{}'", self.optimizer));
        }
        if !["relu", "sigmoid"].contains(&self.activation.as_str()) {
            return Err(format!("Unknown activation '{}'", self.activation));
        }
        if self.hidden.iter().any(|&size| size == 0) {
            return Err("Hidden layer sizes must be greater than zero".to_string());
        }
        if !(self.learning_rate > 0.0) {
            return Err("Learning rate must be greater than zero".to_string());
        }
        if self.batch_size == 0 || self.epochs == 0 || self.patience == 0 {
            return Err("Batch size, epochs and patience must be greater than zero".to_string());
        }
        if self.min_delta < 0.0 {
            return Err("Minimum delta cannot be negative".to_string());
        }
        if self.validation_size == 0 {
            return Err("Validation size must be greater than zero".to_string());
        }
        Ok(())
    }
}

/// Builds the network and returns it together with one activation name per layer.
fn build_model(args: &Args) -> Result<(Network, Vec<String>), String> {
    match args.model.as_str() {
        "cnn" => {
            let activations = [
                "relu", "linear", "relu", "linear", "linear", "relu", "softmax",
            ]
            .iter()
            .map(|activation| activation.to_string())
            .collect();

            Ok((Network::mnist_cnn(Some(args.seed)), activations))
        }

        "mlp" | "softmax" => {
            // "softmax" is the single-layer baseline: no hidden layers.
            let hidden: Vec<usize> = if args.model == "softmax" {
                Vec::new()
            } else {
                args.hidden.clone()
            };

            let mut architecture = vec![28 * 28];
            architecture.extend(&hidden);
            architecture.push(10);

            // Glorot initialization when there is no ReLU layer.
            let init_activation = if hidden.is_empty() {
                "sigmoid"
            } else {
                args.activation.as_str()
            };

            let network =
                Network::from_random(&architecture, init_activation, Some(args.seed));

            let mut activations = vec![args.activation.clone(); hidden.len()];
            activations.push("softmax".to_string());

            Ok((network, activations))
        }

        other => Err(format!("Unknown model '{other}'")),
    }
}

/// Layer sizes for logging, e.g. 1-16-32-800-128-10 for the CNN.
fn describe_architecture(network: &Network) -> Vec<usize> {
    let mut sizes = Vec::new();
    let mut previous_was_flatten = false;

    for (index, layer) in network.layers.iter().enumerate() {
        match layer {
            LayerKind::Dense(dense) => {
                if index == 0 || previous_was_flatten {
                    sizes.push(dense.input_size());
                }
                sizes.push(dense.output_size());
                previous_was_flatten = false;
            }
            LayerKind::Conv2D(conv) => {
                if index == 0 {
                    sizes.push(conv.input_channels());
                }
                sizes.push(conv.output_channels());
                previous_was_flatten = false;
            }
            LayerKind::MaxPool2D(_) => {}
            LayerKind::Flatten(_) => previous_was_flatten = true,
        }
    }

    sizes
}

fn run<O: Optimizer>(
    network: &mut Network,
    training_dataset: &Mnist,
    validation_dataset: &Mnist,
    activations: &[&str],
    optimizer: &mut O,
    args: &Args,
) -> TrainingOutcome {
    train(
        network,
        training_dataset,
        validation_dataset,
        activations,
        optimizer,
        args.epochs,
        args.batch_size,
        args.seed,
        EarlyStopping {
            patience: args.patience,
            min_delta: args.min_delta,
        },
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = match Args::parse(std::env::args().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return Ok(());
        }
        Err(message) => {
            eprintln!("Error: {message}\n");
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };

    let total_start = Instant::now();

    println!("Configuration: {args:#?}");

    // Load the original MNIST training dataset.
    let training_data = load_dataset(
        "data/train-images-idx3-ubyte/train-images.idx3-ubyte",
        "data/train-labels-idx1-ubyte/train-labels.idx1-ubyte",
    )?;

    // Split it into training and validation datasets.
    let (training_dataset, validation_dataset) =
        split_dataset(training_data, args.validation_size, args.seed);

    // Load the independent MNIST test dataset.
    let test_data = load_dataset(
        "data/t10k-images-idx3-ubyte/t10k-images.idx3-ubyte",
        "data/t10k-labels-idx1-ubyte/t10k-labels.idx1-ubyte",
    )?;

    let (mut network, activations) = build_model(&args)?;
    let activation_refs: Vec<&str> = activations.iter().map(String::as_str).collect();
    let architecture = describe_architecture(&network);

    println!("Starting training...");
    println!("Training images: {}", training_dataset.labels.len());
    println!("Validation images: {}", validation_dataset.labels.len());

    let training_start = Instant::now();

    // `train` prints one progress line per epoch while it runs.
    let outcome = match args.optimizer.as_str() {
        "adam" => {
            let mut optimizer = {
                let parameters = network.parameters();
                Adam::new(&parameters, args.learning_rate)
            };

            run(
                &mut network,
                &training_dataset,
                &validation_dataset,
                &activation_refs,
                &mut optimizer,
                &args,
            )
        }

        "sgd" => {
            let mut optimizer = SGD::new(args.learning_rate);

            run(
                &mut network,
                &training_dataset,
                &validation_dataset,
                &activation_refs,
                &mut optimizer,
                &args,
            )
        }

        other => return Err(format!("Unknown optimizer '{other}'").into()),
    };

    let training_seconds = training_start.elapsed().as_secs_f64();

    println!("Training time: {:.3} seconds", training_seconds);
    println!(
        "Epochs run: {} | Best epoch: {} | Best validation loss: {:.4} | Best validation accuracy: {:.2}%",
        outcome.epochs_run,
        outcome.best_epoch,
        outcome.best_validation_loss,
        outcome.best_validation_accuracy * 100.0,
    );

    // Evaluate the final network on the independent test dataset.
    println!("\nEvaluating on test data...");

    let evaluation_start = Instant::now();
    let evaluation = evaluate(&network, &test_data, &activation_refs);
    let evaluation_seconds = evaluation_start.elapsed().as_secs_f64();

    let train_evaluation = evaluate(&network, &training_dataset, &activation_refs);
    println!(
        "Training error (final weights): {:.2}%",
        100.0 * (1.0 - train_evaluation.accuracy as f64)
    );

    println!("Test loss: {:.4}", evaluation.average_loss);
    println!("Test accuracy: {:.2}%", evaluation.accuracy * 100.0);
    println!(
        "Correct predictions: {}/{}",
        evaluation.correct_predictions, evaluation.total_images
    );

    // Save experiment results.
    let config = ExperimentConfig {
        model: args.model.clone(),
        architecture,
        activations,
        optimizer: args.optimizer.clone(),
        learning_rate: args.learning_rate,
        batch_size: args.batch_size,
        epochs: args.epochs,
        seed: args.seed,
        patience: args.patience,
        min_delta: args.min_delta,
        validation_size: args.validation_size,
        notes: args.notes.clone(),
    };

    let run_path = log_experiment(
        &config,
        &outcome,
        &train_evaluation,
        &evaluation,
        training_seconds,
        evaluation_seconds,
    )?;

    println!("\nExperiment saved:");
    println!("{}", run_path.display());

    println!(
        "Total execution time: {:.3} seconds",
        total_start.elapsed().as_secs_f64()
    );

    Ok(())
}