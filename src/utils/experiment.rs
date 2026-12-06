use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::neural_network::evaluation::EvaluationResult;
use crate::neural_network::training::TrainingOutcome;

pub struct ExperimentConfig {
    pub model: String,
    pub architecture: Vec<usize>,
    pub activations: Vec<String>,
    pub optimizer: String,
    pub learning_rate: f32,
    pub batch_size: usize,
    pub epochs: usize,
    pub seed: u64,
    pub patience: usize,
    pub min_delta: f32,
    pub validation_size: usize,
    pub notes: String,
}

const SUMMARY_COLUMNS: &[&str] = &[
    "run_id",
    "git_revision",
    "model",
    "architecture",
    "activations",
    "optimizer",
    "learning_rate",
    "batch_size",
    "max_epochs",
    "epochs_run",
    "best_epoch",
    "seed",
    "patience",
    "min_delta",
    "validation_size",
    "training_seconds",
    "evaluation_seconds",
    "validation_loss",
    "validation_accuracy",
    "test_loss",
    "test_accuracy",
    "test_error_percent",
    "train_error_percent",
    "correct_predictions",
    "total_images",
    "notes",
];

/// Short git commit hash, with "-dirty" if there are uncommitted changes.
fn git_revision() -> String {
    let run_git = |arguments: &[&str]| -> Option<String> {
        Command::new("git")
            .args(arguments)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
    };

    match run_git(&["rev-parse", "--short", "HEAD"]) {
        Some(revision) if !revision.is_empty() => {
            let dirty = run_git(&["status", "--porcelain"])
                .map(|status| !status.is_empty())
                .unwrap_or(false);

            if dirty {
                format!("{revision}-dirty")
            } else {
                revision
            }
        }
        _ => "unknown".to_string(),
    }
}

/// Keeps free text from breaking the CSV structure.
fn sanitize(text: &str) -> String {
    text.replace(',', ";").replace(['\n', '\r'], " ")
}

pub fn log_experiment(
    config: &ExperimentConfig,
    outcome: &TrainingOutcome,
    training_evaluation: &EvaluationResult,
    evaluation: &EvaluationResult,
    training_seconds: f64,
    evaluation_seconds: f64,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let results_dir = PathBuf::from("docs/results/runs");

    fs::create_dir_all(&results_dir)?;

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis();

    let run_id = format!("run_{}", timestamp);
    let run_path = results_dir.join(format!("{}.csv", run_id));

    // Save epoch-by-epoch training and validation metrics.
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&run_path)?;

    let mut writer = BufWriter::new(file);

    writeln!(writer, "# seed,{}", config.seed)?;

    writeln!(
        writer,
        "epoch,training_loss,training_accuracy,validation_loss,validation_accuracy,correct_predictions,total_images"
    )?;

    for result in &outcome.history {
        writeln!(
            writer,
            "{},{:.6},{:.6},{:.6},{:.6},{},{}",
            result.epoch,
            result.average_loss,
            result.accuracy,
            result.validation_loss,
            result.validation_accuracy,
            result.correct_predictions,
            result.total_images
        )?;
    }

    writer.flush()?;

    // Append experiment summary.
    let summary_path = PathBuf::from("docs/results/experiments.csv");

    let summary_exists = summary_path.exists();

    let file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(summary_path)?;

    let mut writer = BufWriter::new(file);

    if !summary_exists {
        writeln!(writer, "{}", SUMMARY_COLUMNS.join(","))?;
    }

    let architecture = config
        .architecture
        .iter()
        .map(|size| size.to_string())
        .collect::<Vec<_>>()
        .join("-");

    let activations = config.activations.join("-");

    let test_error_percent = 100.0
        * (evaluation.total_images - evaluation.correct_predictions) as f64
        / evaluation.total_images as f64;

    // Error on the training set, measured with the final (restored best) weights.
    let train_error_percent = 100.0
        * (training_evaluation.total_images - training_evaluation.correct_predictions) as f64
        / training_evaluation.total_images as f64;

    let row = vec![
        run_id,
        git_revision(),
        config.model.clone(),
        architecture,
        activations,
        config.optimizer.clone(),
        format!("{:.6}", config.learning_rate),
        config.batch_size.to_string(),
        config.epochs.to_string(),
        outcome.epochs_run.to_string(),
        outcome.best_epoch.to_string(),
        config.seed.to_string(),
        config.patience.to_string(),
        format!("{:.6}", config.min_delta),
        config.validation_size.to_string(),
        format!("{:.3}", training_seconds),
        format!("{:.3}", evaluation_seconds),
        format!("{:.6}", outcome.best_validation_loss),
        format!("{:.6}", outcome.best_validation_accuracy),
        format!("{:.6}", evaluation.average_loss),
        format!("{:.6}", evaluation.accuracy),
        format!("{:.4}", test_error_percent),
        format!("{:.4}", train_error_percent),
        evaluation.correct_predictions.to_string(),
        evaluation.total_images.to_string(),
        sanitize(&config.notes),
    ];

    debug_assert_eq!(row.len(), SUMMARY_COLUMNS.len());

    writeln!(writer, "{}", row.join(","))?;

    writer.flush()?;

    Ok(run_path)
}