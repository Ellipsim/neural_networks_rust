use ndarray::{Array2, Array4, ArrayD};

/// General-purpose tensor representation.
///
/// Dense layers use 2D tensors.
/// Convolutional layers use 4D tensors.
pub type Tensor = ArrayD<f32>;

/// Converts a dense-layer matrix into a Tensor.
pub fn from_matrix(matrix: Array2<f32>) -> Tensor {
    matrix.into_dyn()
}

/// Converts an image batch into a Tensor.
///
/// Expected shape: (batch_size, channels, height, width)
pub fn from_image_batch(images: Array4<f32>) -> Tensor {
    images.into_dyn()
}