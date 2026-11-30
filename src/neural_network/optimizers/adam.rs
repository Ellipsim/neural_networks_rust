use ndarray::ArrayD;

use crate::neural_network::gradients::NetworkGradients;
use crate::neural_network::optimizers::Optimizer;
use crate::neural_network::parameters::Parameter;

#[derive(Clone, Debug)]
pub struct Adam {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub timestep: usize,

    first_moments: Vec<ArrayD<f32>>,
    second_moments: Vec<ArrayD<f32>>,
}

impl Adam {
    pub fn new(
        parameters: &[&Parameter],
        learning_rate: f32,
    ) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            timestep: 0,

            first_moments: parameters
                .iter()
                .map(|parameter| {
                    ArrayD::zeros(parameter.values.raw_dim())
                })
                .collect(),

            second_moments: parameters
                .iter()
                .map(|parameter| {
                    ArrayD::zeros(parameter.values.raw_dim())
                })
                .collect(),
        }
    }
}

impl Optimizer for Adam {
    fn update(
        &mut self,
        parameters: &mut [&mut Parameter],
        gradients: &NetworkGradients,
    ) {
        assert_eq!(parameters.len(), gradients.parameters.len());
        assert_eq!(parameters.len(), self.first_moments.len());
        assert_eq!(parameters.len(), self.second_moments.len());

        self.timestep += 1;

        let correction1 =
            1.0 - self.beta1.powi(self.timestep as i32);

        let correction2 =
            1.0 - self.beta2.powi(self.timestep as i32);

        for index in 0..parameters.len() {
            let parameter = &mut parameters[index];
            let gradient = &gradients.parameters[index].values;

            assert_eq!(
                parameter.values.shape(),
                gradient.shape()
            );

            // First moment.
            self.first_moments[index]
                .mapv_inplace(|x| x * self.beta1);

            self.first_moments[index] +=
                &(gradient * (1.0 - self.beta1));

            // Second moment.
            self.second_moments[index]
                .mapv_inplace(|x| x * self.beta2);

            self.second_moments[index] +=
                &(gradient.mapv(|x| x * x) * (1.0 - self.beta2));

            // Bias correction.
            let corrected_first =
                &self.first_moments[index] / correction1;

            let corrected_second =
                &self.second_moments[index] / correction2;

            // Parameter update.
            let update = corrected_first
                / (corrected_second.mapv(f32::sqrt) + self.epsilon);

            parameter.values -= &(update * self.learning_rate);
        }
    }
}