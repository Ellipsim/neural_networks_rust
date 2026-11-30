use ndarray::ArrayD;

#[derive(Clone, Debug)]
pub struct Parameter {
    pub values: ArrayD<f32>,
}

impl Parameter {
    pub fn new(values: ArrayD<f32>) -> Self {
        Self { values }
    }
}