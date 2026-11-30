use crate::neural_network::gradients::ParameterGradients;
use crate::neural_network::parameters::Parameter;
use crate::neural_network::tensor::Tensor;

pub mod dense;
pub mod conv2d;
pub mod max_pool2d;
pub mod flatten;

pub trait Layer {
    type Cache;

    fn forward(
        &self,
        input: &Tensor,
    ) -> (Tensor, Self::Cache);

    fn backward(
        &self,
        output_gradient: &Tensor,
        cache: &Self::Cache,
    ) -> (Tensor, Vec<ParameterGradients>);

    fn parameters(&self) -> Vec<&Parameter>;

    fn parameters_mut(&mut self) -> Vec<&mut Parameter>;
}