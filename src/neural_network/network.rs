use ndarray::{Array1, Array2, Array4, Ix2};
use rand::{RngExt, SeedableRng};
use rand::rngs::StdRng;

use crate::neural_network::gradients::{
    NetworkGradients,
    ParameterGradients,
};
use crate::neural_network::layer::Layer;
use crate::neural_network::layer::conv2d::{
    Conv2D,
    Conv2DCache,
};
use crate::neural_network::layer::dense::{
    DenseCache,
    DenseLayer,
};
use crate::neural_network::layer::max_pool2d::{
    MaxPool2D,
    MaxPool2DCache,
};
use crate::neural_network::layer::flatten::{
    Flatten,
    FlattenCache,
};
use crate::neural_network::parameters::Parameter;
use crate::neural_network::tensor::Tensor;

#[derive(Clone, Debug)]
pub enum LayerKind {
    Dense(DenseLayer),
    Conv2D(Conv2D),
    MaxPool2D(MaxPool2D),
    Flatten(Flatten),
}

impl LayerKind {
    pub fn input_size(&self) -> usize {
        match self {
            Self::Dense(layer) => layer.input_size(),
            Self::Conv2D(layer) => layer.input_channels(),
            Self::MaxPool2D(_) => {
                panic!("Size methods are only defined for parameterized layers")
            }
            Self::Flatten(_) => {
                panic!("Size methods are not defined for Flatten")
            }
        }
    }

    pub fn output_size(&self) -> usize {
        match self {
            Self::Dense(layer) => layer.output_size(),
            Self::Conv2D(layer) => layer.output_channels(),
            Self::MaxPool2D(_) => {
                panic!("Size methods are only defined for parameterized layers")
            }
            Self::Flatten(_) => {
                panic!("Size methods are not defined for Flatten")
            }
        }
    }
}

impl Layer for LayerKind {
    type Cache = LayerCache;

    fn forward(&self, input: &Tensor) -> (Tensor, Self::Cache) {
        match self {
            Self::Dense(layer) => {
                let (output, cache) = layer.forward(input);
                (output, LayerCache::Dense(cache))
            }

            Self::Conv2D(layer) => {
                let (output, cache) = layer.forward(input);
                (output, LayerCache::Conv2D(cache))
            }

            Self::MaxPool2D(layer) => {
                let (output, cache) = layer.forward(input);
                (output, LayerCache::MaxPool2D(cache))
            }

            Self::Flatten(layer) => {
                let (output, cache) = layer.forward(input);
                (output, LayerCache::Flatten(cache))
            }
        }
    }

    fn backward(
        &self,
        output_gradient: &Tensor,
        cache: &Self::Cache,
    ) -> (Tensor, Vec<ParameterGradients>) {
        match (self, cache) {
            (Self::Dense(layer), LayerCache::Dense(cache)) => {
                layer.backward(output_gradient, cache)
            }

            (Self::Conv2D(layer), LayerCache::Conv2D(cache)) => {
                layer.backward(output_gradient, cache)
            }

            (Self::MaxPool2D(layer), LayerCache::MaxPool2D(cache)) => {
                layer.backward(output_gradient, cache)
            }

            (Self::Flatten(layer), LayerCache::Flatten(cache)) => {
                layer.backward(output_gradient, cache)
            }

            _ => panic!("Layer and cache types do not match"),
        }
    }

    fn parameters(&self) -> Vec<&Parameter> {
        match self {
            Self::Dense(layer) => layer.parameters(),
            Self::Conv2D(layer) => layer.parameters(),
            Self::MaxPool2D(layer) => layer.parameters(),
            Self::Flatten(layer) => layer.parameters(),
        }
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        match self {
            Self::Dense(layer) => layer.parameters_mut(),
            Self::Conv2D(layer) => layer.parameters_mut(),
            Self::MaxPool2D(layer) => layer.parameters_mut(),
            Self::Flatten(layer) => layer.parameters_mut(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum LayerCache {
    Dense(DenseCache),
    Conv2D(Conv2DCache),
    MaxPool2D(MaxPool2DCache),
    Flatten(FlattenCache),
}

#[derive(Clone, Debug)]
pub struct ForwardCache {
    pub layer_caches: Vec<LayerCache>,
    pub weighted_sums: Vec<Tensor>,
    pub layer_outputs: Vec<Tensor>,
}

#[derive(Clone, Debug)]
pub struct Network {
    pub layers: Vec<LayerKind>,
}

impl Network {
    pub fn new(layers: Vec<LayerKind>) -> Self {
        assert!(!layers.is_empty(), "Network must have at least one layer");
        Self { layers }
    }

    pub fn from_random(
        architecture: &[usize],
        activation: &str,
        seed: Option<u64>,
    ) -> Self {
        assert!(architecture.len() >= 2);
        assert!(architecture.iter().all(|&size| size > 0));

        let mut rng = match seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_rng(&mut rand::rng()),
        };

        let mut layers = Vec::new();

        for dimensions in architecture.windows(2) {
            let input_size = dimensions[0];
            let output_size = dimensions[1];

            let limit = match activation {
                "relu" => (6.0 / input_size as f32).sqrt(),
                "sigmoid" => {
                    (6.0 / (input_size + output_size) as f32).sqrt()
                }
                _ => panic!("Unknown initialization activation: {activation}"),
            };

            let weights = Array2::from_shape_fn(
                (input_size, output_size),
                |_| rng.random_range(-limit..limit),
            );

            let biases = Array2::zeros((1, output_size));

            layers.push(LayerKind::Dense(
                DenseLayer::new(weights, biases),
            ));
        }

        Self::new(layers)
    }

    pub fn parameters(&self) -> Vec<&Parameter> {
        let mut parameters = Vec::new();

        for layer in &self.layers {
            parameters.extend(layer.parameters());
        }

        parameters
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        let mut parameters = Vec::new();

        for layer in &mut self.layers {
            parameters.extend(layer.parameters_mut());
        }

        parameters
    }

    fn apply_activation(
        values: &Tensor,
        activation: &str,
    ) -> Tensor {
        match activation {
            "relu" => values.mapv(|x| x.max(0.0)),

            "sigmoid" => {
                values.mapv(|x| 1.0 / (1.0 + (-x).exp()))
            }

            "softmax" => {
                let mut result = values
                    .clone()
                    .into_dimensionality::<Ix2>()
                    .expect("Softmax expects a 2D tensor");

                for mut row in result.rows_mut() {
                    let max = row
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);

                    let mut sum = 0.0;

                    for value in row.iter_mut() {
                        *value = (*value - max).exp();
                        sum += *value;
                    }

                    for value in row.iter_mut() {
                        *value /= sum;
                    }
                }

                result.into_dyn()
            }

            "linear" => values.clone(),

            _ => panic!("Unknown activation: {activation}"),
        }
    }

    fn activation_derivative(
        weighted_sums: &Tensor,
        outputs: &Tensor,
        activation: &str,
    ) -> Tensor {
        match activation {
            "relu" => weighted_sums.mapv(|x| {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }),

            "sigmoid" => outputs.mapv(|x| x * (1.0 - x)),

            "linear" => weighted_sums.mapv(|_| 1.0),

            _ => panic!(
                "No element-wise derivative for activation: {activation}"
            ),
        }
    }

    pub fn forward(
        &self,
        inputs: &Tensor,
        activations: &[&str],
    ) -> (Tensor, ForwardCache) {
        assert_eq!(
            self.layers.len(),
            activations.len(),
            "There must be one activation per layer"
        );

        let mut current = inputs.clone();

        let mut layer_caches = Vec::new();
        let mut weighted_sums = Vec::new();
        let mut layer_outputs = Vec::new();

        for (layer, activation) in self.layers.iter().zip(activations) {
            let (sums, cache) = layer.forward(&current);

            current = Self::apply_activation(&sums, activation);

            layer_caches.push(cache);
            weighted_sums.push(sums);
            layer_outputs.push(current.clone());
        }

        let cache = ForwardCache {
            layer_caches,
            weighted_sums,
            layer_outputs,
        };

        (current, cache)
    }

    pub fn backward(
        &self,
        predictions: &Array2<f32>,
        targets: &Array2<f32>,
        cache: &ForwardCache,
        activations: &[&str],
    ) -> NetworkGradients {
        assert_eq!(predictions.dim(), targets.dim());
        assert_eq!(self.layers.len(), activations.len());
        assert_eq!(cache.layer_caches.len(), self.layers.len());

        let batch_size = predictions.nrows();
        assert!(batch_size > 0, "Batch size must be greater than zero");

        // Fused softmax + cross-entropy derivative.
        let mut delta =
            predictions.clone().into_dyn() - targets.clone().into_dyn();

        let mut layer_gradients: Vec<Option<Vec<ParameterGradients>>> =
            (0..self.layers.len()).map(|_| None).collect();

        for index in (0..self.layers.len()).rev() {
            let (input_gradient, gradients) = self.layers[index].backward(
                &delta,
                &cache.layer_caches[index],
            );

            layer_gradients[index] = Some(gradients);

            if index > 0 {
                let derivative = Self::activation_derivative(
                    &cache.weighted_sums[index - 1],
                    &cache.layer_outputs[index - 1],
                    activations[index - 1],
                );

                delta = input_gradient * derivative;
            }
        }

        // Preserve the same parameter ordering as Network::parameters().
        let parameters = layer_gradients
            .into_iter()
            .flat_map(|gradients| {
                gradients.expect("Missing layer gradients")
            })
            .collect();

        NetworkGradients { parameters }
    }

    pub fn mnist_cnn(seed: Option<u64>) -> Self {
        let mut rng = match seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_rng(&mut rand::rng()),
        };

        // He initialization for ReLU layers.
        let conv1_limit = (6.0_f32 / 9.0).sqrt();
        let conv2_limit = (6.0_f32 / 144.0).sqrt();
        let dense1_limit = (6.0_f32 / 800.0).sqrt();

        // Xavier initialization for the softmax output layer.
        let output_limit = (6.0_f32 / (128.0 + 10.0)).sqrt();

        // First convolution: 1 input channel -> 16 output channels.
        let conv1_weights = Array4::from_shape_fn(
            (16, 1, 3, 3),
            |_| rng.random_range(-conv1_limit..conv1_limit),
        );

        let conv1_biases = Array1::zeros(16);

        // Second convolution: 16 input channels -> 32 output channels.
        let conv2_weights = Array4::from_shape_fn(
            (32, 16, 3, 3),
            |_| rng.random_range(-conv2_limit..conv2_limit),
        );

        let conv2_biases = Array1::zeros(32);

        // Dense layer: 800 features -> 128 neurons.
        let dense1_weights = Array2::from_shape_fn(
            (800, 128),
            |_| rng.random_range(-dense1_limit..dense1_limit),
        );

        let dense1_biases = Array2::zeros((1, 128));

        // Output layer: 128 neurons -> 10 classes.
        let output_weights = Array2::from_shape_fn(
            (128, 10),
            |_| rng.random_range(-output_limit..output_limit),
        );

        let output_biases = Array2::zeros((1, 10));

        let layers = vec![
            LayerKind::Conv2D(
                Conv2D::new(conv1_weights, conv1_biases, 1),
            ),
            LayerKind::MaxPool2D(
                MaxPool2D::new(2, 2, 2),
            ),
            LayerKind::Conv2D(
                Conv2D::new(conv2_weights, conv2_biases, 1),
            ),
            LayerKind::MaxPool2D(
                MaxPool2D::new(2, 2, 2),
            ),
            LayerKind::Flatten(Flatten::new()),
            LayerKind::Dense(
                DenseLayer::new(dense1_weights, dense1_biases),
            ),
            LayerKind::Dense(
                DenseLayer::new(output_weights, output_biases),
            ),
        ];

        Self::new(layers)
    }
}