use ndarray::{Array2, Axis, Ix2};

use crate::neural_network::gradients::ParameterGradients;
use crate::neural_network::layer::Layer;
use crate::neural_network::parameters::Parameter;
use crate::neural_network::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct DenseLayer {
    pub weights: Parameter,
    pub biases: Parameter,
}

#[derive(Clone, Debug)]
pub struct DenseCache {
    pub inputs: Array2<f32>,
}

impl DenseLayer {
    pub fn new(
        weights: Array2<f32>,
        biases: Array2<f32>,
    ) -> Self {
        assert!(weights.nrows() > 0);
        assert!(weights.ncols() > 0);
        assert_eq!(biases.dim(), (1, weights.ncols()));

        Self {
            weights: Parameter::new(weights.into_dyn()),
            biases: Parameter::new(biases.into_dyn()),
        }
    }

    pub fn input_size(&self) -> usize {
        self.weights.values.shape()[0]
    }

    pub fn output_size(&self) -> usize {
        self.weights.values.shape()[1]
    }
}

impl Layer for DenseLayer {
    type Cache = DenseCache;

    fn forward(
        &self,
        input: &Tensor,
    ) -> (Tensor, Self::Cache) {
        let inputs = input
            .clone()
            .into_dimensionality::<Ix2>()
            .expect("DenseLayer expects a 2D input");

        assert_eq!(inputs.ncols(), self.input_size());

        let weights = self.weights.values
            .view()
            .into_dimensionality::<Ix2>()
            .unwrap();

        let biases = self.biases.values
            .view()
            .into_dimensionality::<Ix2>()
            .unwrap();

        let output = inputs.dot(&weights) + &biases;

        (
            output.into_dyn(),
            DenseCache { inputs },
        )
    }

    fn backward(
        &self,
        output_gradient: &Tensor,
        cache: &Self::Cache,
    ) -> (Tensor, Vec<ParameterGradients>) {
        let delta = output_gradient
            .clone()
            .into_dimensionality::<Ix2>()
            .expect("DenseLayer expects a 2D output gradient");

        let batch_size = delta.nrows();
        assert!(batch_size > 0);
        assert_eq!(delta.ncols(), self.output_size());
        assert_eq!(cache.inputs.nrows(), batch_size);

        let weight_gradients =
            cache.inputs.t().dot(&delta) / batch_size as f32;

        let bias_gradients = delta
            .sum_axis(Axis(0))
            .insert_axis(Axis(0))
            / batch_size as f32;

        let weights = self.weights.values
            .view()
            .into_dimensionality::<Ix2>()
            .unwrap();

        let input_gradient = delta.dot(&weights.t());

        let gradients = vec![
            ParameterGradients {
                values: weight_gradients.into_dyn(),
            },
            ParameterGradients {
                values: bias_gradients.into_dyn(),
            },
        ];

        (input_gradient.into_dyn(), gradients)
    }

    fn parameters(&self) -> Vec<&Parameter> {
        vec![&self.weights, &self.biases]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        vec![&mut self.weights, &mut self.biases]
    }
}