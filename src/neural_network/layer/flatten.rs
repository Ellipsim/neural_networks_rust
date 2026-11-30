use ndarray::{Ix4};

use crate::neural_network::gradients::ParameterGradients;
use crate::neural_network::layer::Layer;
use crate::neural_network::parameters::Parameter;
use crate::neural_network::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct Flatten;

#[derive(Clone, Debug)]
pub struct FlattenCache {
    pub input_shape: (usize, usize, usize, usize),
}

impl Flatten {
    pub fn new() -> Self {
        Self
    }
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new()
    }
}

impl Layer for Flatten {
    type Cache = FlattenCache;

    fn forward(&self, input: &Tensor) -> (Tensor, Self::Cache) {
        let inputs = input
            .clone()
            .into_dimensionality::<Ix4>()
            .expect("Flatten expects a 4D input");

        let (batch_size, channels, height, width) = inputs.dim();

        let features = channels * height * width;

        let output = inputs
            .into_shape_with_order((batch_size, features))
            .expect("Could not flatten input");

        (
            output.into_dyn(),
            FlattenCache {
                input_shape: (batch_size, channels, height, width),
            },
        )
    }

    fn backward(
        &self,
        output_gradient: &Tensor,
        cache: &Self::Cache,
    ) -> (Tensor, Vec<ParameterGradients>) {
        let gradient = output_gradient
            .clone()
            .into_dimensionality::<ndarray::Ix2>()
            .expect("Flatten expects a 2D output gradient");

        let restored = gradient
            .into_shape_with_order(cache.input_shape)
            .expect("Could not restore flattened gradient");

        (restored.into_dyn(), Vec::new())
    }

    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }
}