use ndarray::ArrayD;

#[derive(Clone, Debug)]
pub struct ParameterGradients {
    pub values: ArrayD<f32>,
}

#[derive(Clone, Debug)]
pub struct NetworkGradients {
    pub parameters: Vec<ParameterGradients>,
}

impl NetworkGradients {
    pub fn new() -> Self {
        Self {
            parameters: Vec::new(),
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        assert_eq!(self.parameters.len(), other.parameters.len());

        for (gradient, other_gradient) in
            self.parameters.iter_mut().zip(&other.parameters)
        {
            assert_eq!(
                gradient.values.shape(),
                other_gradient.values.shape()
            );

            gradient.values += &other_gradient.values;
        }
    }

    pub fn scale(&mut self, factor: f32) {
        for gradient in &mut self.parameters {
            gradient.values.mapv_inplace(|x| x * factor);
        }
    }
}

impl Default for NetworkGradients {
    fn default() -> Self {
        Self::new()
    }
}