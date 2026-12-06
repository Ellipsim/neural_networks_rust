use ndarray::{Array4, Ix4};

use crate::neural_network::gradients::ParameterGradients;
use crate::neural_network::layer::Layer;
use crate::neural_network::parameters::Parameter;
use crate::neural_network::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct MaxPool2D {
    pub pool_height: usize,
    pub pool_width: usize,
    pub stride: usize,
}

#[derive(Clone, Debug)]
pub struct MaxPool2DCache {
    pub input_shape: (usize, usize, usize, usize),
    pub max_indices: Array4<(usize, usize)>,
}

impl MaxPool2D {
    pub fn new(
        pool_height: usize,
        pool_width: usize,
        stride: usize,
    ) -> Self {
        assert!(pool_height > 0);
        assert!(pool_width > 0);
        assert!(stride > 0);

        Self {
            pool_height,
            pool_width,
            stride,
        }
    }
}

impl Layer for MaxPool2D {
    type Cache = MaxPool2DCache;

    fn forward(&self, input: &Tensor) -> (Tensor, Self::Cache) {
        let inputs = input
            .clone()
            .into_dimensionality::<Ix4>()
            .expect("MaxPool2D expects a 4D input");

        let (batch_size, channels, height, width) = inputs.dim();

        assert!(height >= self.pool_height);
        assert!(width >= self.pool_width);

        let output_height =
            (height - self.pool_height) / self.stride + 1;
        let output_width =
            (width - self.pool_width) / self.stride + 1;

        let mut output = Array4::<f32>::zeros((
            batch_size,
            channels,
            output_height,
            output_width,
        ));

        let mut max_indices = Array4::<(usize, usize)>::from_elem(
            (batch_size, channels, output_height, output_width),
            (0, 0),
        );

        for batch in 0..batch_size {
            for channel in 0..channels {
                for out_y in 0..output_height {
                    for out_x in 0..output_width {
                        let start_y = out_y * self.stride;
                        let start_x = out_x * self.stride;

                        let mut max_value = f32::NEG_INFINITY;
                        let mut max_position = (start_y, start_x);

                        for pool_y in 0..self.pool_height {
                            for pool_x in 0..self.pool_width {
                                let input_y = start_y + pool_y;
                                let input_x = start_x + pool_x;

                                let value =
                                    inputs[(batch, channel, input_y, input_x)];

                                if value > max_value {
                                    max_value = value;
                                    max_position = (input_y, input_x);
                                }
                            }
                        }

                        output[(batch, channel, out_y, out_x)] = max_value;
                        max_indices[(batch, channel, out_y, out_x)] =
                            max_position;
                    }
                }
            }
        }

        (
            output.into_dyn(),
            MaxPool2DCache {
                input_shape: inputs.dim(),
                max_indices,
            },
        )
    }

    fn backward(
        &self,
        output_gradient: &Tensor,
        cache: &Self::Cache,
    ) -> (Tensor, Vec<ParameterGradients>) {
        let delta = output_gradient
            .clone()
            .into_dimensionality::<Ix4>()
            .expect("MaxPool2D expects a 4D output gradient");

        assert_eq!(delta.dim(), cache.max_indices.dim());

        let mut input_gradient = Array4::<f32>::zeros(cache.input_shape);

        for batch in 0..delta.dim().0 {
            for channel in 0..delta.dim().1 {
                for out_y in 0..delta.dim().2 {
                    for out_x in 0..delta.dim().3 {
                        let (input_y, input_x) =
                            cache.max_indices[(batch, channel, out_y, out_x)];

                        input_gradient[(batch, channel, input_y, input_x)] +=
                            delta[(batch, channel, out_y, out_x)];
                    }
                }
            }
        }

        (input_gradient.into_dyn(), Vec::new())
    }

    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }
}