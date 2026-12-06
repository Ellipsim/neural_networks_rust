
use crate::neural_network::gradients::NetworkGradients;
use crate::neural_network::optimizers::Optimizer;
use crate::neural_network::parameters::Parameter;

pub struct SGD {
    pub learning_rate: f32,
}

impl SGD {
    pub fn new(learning_rate: f32) -> Self {
        Self { learning_rate }
    }
}

impl Optimizer for SGD {
    fn update(
        &mut self,
        parameters: &mut [&mut Parameter],
        gradients: &NetworkGradients,
    ) {
        assert_eq!(
            parameters.len(),
            gradients.parameters.len(),
            "Parameter and gradient counts must match"
        );

        for (parameter, gradient) in
            parameters.iter_mut().zip(&gradients.parameters)
        {
            assert_eq!(
                parameter.values.shape(),
                gradient.values.shape(),
                "Parameter and gradient shapes must match"
            );

            parameter.values.zip_mut_with(
                &gradient.values,
                |value, grad| {
                    *value -= self.learning_rate * grad;
                },
            );
        }
    }
}
