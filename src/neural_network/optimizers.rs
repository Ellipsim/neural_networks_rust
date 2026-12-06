use crate::neural_network::gradients::NetworkGradients;
use crate::neural_network::parameters::Parameter;

pub mod adam;
pub mod sgd;

pub trait Optimizer {
    fn update(
        &mut self,
        parameters: &mut [&mut Parameter],
        gradients: &NetworkGradients,
    );
}