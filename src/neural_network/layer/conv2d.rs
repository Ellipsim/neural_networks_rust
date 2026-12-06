use ndarray::linalg::general_mat_mul;
use ndarray::{
    s, Array1, Array2, Array4, ArrayView3, ArrayView4, ArrayViewMut3, Axis, Ix1, Ix4,
};

use crate::neural_network::gradients::ParameterGradients;
use crate::neural_network::layer::Layer;
use crate::neural_network::parameters::Parameter;
use crate::neural_network::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct Conv2D {
    // Shape: (output_channels, input_channels, kernel_height, kernel_width)
    pub weights: Parameter,

    // Shape: (output_channels,)
    pub biases: Parameter,

    pub stride: usize,
}

#[derive(Clone, Debug)]
pub struct Conv2DCache {
    // Shape: (in_c * kh * kw, batch * out_h * out_w)
    pub columns: Array2<f32>,
    // (batch, channels, height, width) of the original input
    pub input_dim: (usize, usize, usize, usize),
}

impl Conv2D {
    pub fn new(weights: Array4<f32>, biases: Array1<f32>, stride: usize) -> Self {
        assert!(stride > 0, "Stride must be greater than zero");
        assert!(
            weights.shape().iter().all(|&d| d > 0),
            "Weight dimensions must be greater than zero"
        );
        assert_eq!(
            biases.len(),
            weights.shape()[0],
            "There must be one bias per output channel"
        );

        Self {
            weights: Parameter::new(weights.into_dyn()),
            biases: Parameter::new(biases.into_dyn()),
            stride,
        }
    }

    pub fn input_channels(&self) -> usize {
        self.weights.values.shape()[1]
    }

    pub fn output_channels(&self) -> usize {
        self.weights.values.shape()[0]
    }

    pub fn kernel_height(&self) -> usize {
        self.weights.values.shape()[2]
    }

    pub fn kernel_width(&self) -> usize {
        self.weights.values.shape()[3]
    }
}

/// Strided window for kernel offset (ky, kx) of channel `c`: shape (batch, out_h, out_w).
fn patch<'a>(
    x: ArrayView4<'a, f32>,
    c: usize,
    ky: usize,
    kx: usize,
    oh: usize,
    ow: usize,
    stride: usize,
) -> ArrayView3<'a, f32> {
    let st = stride as isize;
    x.slice_move(s![
        ..,
        c,
        ky..ky + stride * (oh - 1) + 1;st,
        kx..kx + stride * (ow - 1) + 1;st
    ])
}

/// Mutable version of `patch`, used to scatter gradients back.
fn patch_mut(
    x: &mut Array4<f32>,
    c: usize,
    ky: usize,
    kx: usize,
    oh: usize,
    ow: usize,
    stride: usize,
) -> ArrayViewMut3<'_, f32> {
    let st = stride as isize;
    x.slice_mut(s![
        ..,
        c,
        ky..ky + stride * (oh - 1) + 1;st,
        kx..kx + stride * (ow - 1) + 1;st
    ])
}

/// Returns (in_c * kh * kw, batch * out_h * out_w), rows ordered (channel, ky, kx).
fn im2col(
    x: ArrayView4<f32>,
    kh: usize,
    kw: usize,
    stride: usize,
    oh: usize,
    ow: usize,
) -> Array2<f32> {
    let (n, c, _, _) = x.dim();
    let mut cols = Array4::<f32>::zeros((c * kh * kw, n, oh, ow));

    for ci in 0..c {
        for ky in 0..kh {
            for kx in 0..kw {
                cols.index_axis_mut(Axis(0), (ci * kh + ky) * kw + kx)
                    .assign(&patch(x, ci, ky, kx, oh, ow, stride));
            }
        }
    }

    // `cols` is contiguous, so this reshape is free.
    cols.into_shape_with_order((c * kh * kw, n * oh * ow)).unwrap()
}

impl Layer for Conv2D {
    type Cache = Conv2DCache;

    fn forward(&self, input: &Tensor) -> (Tensor, Self::Cache) {
        let x = input
            .view()
            .into_dimensionality::<Ix4>()
            .expect("Conv2D expects a 4D input");

        let (n, c, h, w) = x.dim();
        let (o, kh, kw) = (self.output_channels(), self.kernel_height(), self.kernel_width());

        assert_eq!(
            c,
            self.input_channels(),
            "Input channel count does not match convolution filters"
        );
        assert!(
            h >= kh && w >= kw,
            "Convolution kernel cannot be larger than the input"
        );

        let oh = (h - kh) / self.stride + 1;
        let ow = (w - kw) / self.stride + 1;

        let columns = im2col(x, kh, kw, self.stride, oh, ow);

        // Filters are stored in (channel, ky, kx) order, so this is a free reshape.
        let wm = self
            .weights
            .values
            .as_standard_layout()
            .into_shape_with_order((o, c * kh * kw))
            .expect("Weight reshape failed");

        let bias = self.biases.values.view().into_dimensionality::<Ix1>().unwrap();

        // One GEMM for the whole batch: (o, n * oh * ow).
        let mut result = wm.dot(&columns);
        result += &bias.insert_axis(Axis(1));

        // (o, n, oh, ow) -> (n, o, oh, ow) in a single copy pass.
        let output = result
            .into_shape_with_order((o, n, oh, ow))
            .unwrap()
            .permuted_axes([1, 0, 2, 3])
            .as_standard_layout()
            .into_owned();

        (
            output.into_dyn(),
            Conv2DCache {
                columns,
                input_dim: (n, c, h, w),
            },
        )
    }

    fn backward(
        &self,
        output_gradient: &Tensor,
        cache: &Self::Cache,
    ) -> (Tensor, Vec<ParameterGradients>) {
        let delta = output_gradient
            .view()
            .into_dimensionality::<Ix4>()
            .expect("Conv2D expects a 4D output gradient");

        let (n, c, h, w) = cache.input_dim;
        let (o, kh, kw) = (self.output_channels(), self.kernel_height(), self.kernel_width());
        let k = c * kh * kw;

        let (gradient_batch, gradient_channels, oh, ow) = delta.dim();
        assert_eq!(gradient_batch, n);
        assert_eq!(gradient_channels, o);

        // (n, o, oh, ow) -> (o, n * oh * ow)
        let delta_matrix = delta
            .permuted_axes([1, 0, 2, 3])
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order((o, n * oh * ow))
            .unwrap();

        let wm = self
            .weights
            .values
            .as_standard_layout()
            .into_shape_with_order((o, k))
            .expect("Weight reshape failed");

        // dW = delta * columns^T / n, scaled inside the GEMM.
        let inv_n = 1.0 / n as f32;
        let mut weight_gradient = Array2::<f32>::zeros((o, k));
        general_mat_mul(inv_n, &delta_matrix, &cache.columns.t(), 0.0, &mut weight_gradient);
        let weight_gradient = weight_gradient.into_shape_with_order((o, c, kh, kw)).unwrap();

        let bias_gradient = delta_matrix.sum_axis(Axis(1)) * inv_n;

        // dColumns = W^T * delta, then scatter-add each kernel offset with a strided add.
        let column_gradients = wm
            .t()
            .dot(&delta_matrix)
            .into_shape_with_order((k, n, oh, ow))
            .unwrap();

        let mut input_gradient = Array4::<f32>::zeros((n, c, h, w));

        for ci in 0..c {
            for ky in 0..kh {
                for kx in 0..kw {
                    let row = column_gradients.index_axis(Axis(0), (ci * kh + ky) * kw + kx);
                    let mut target =
                        patch_mut(&mut input_gradient, ci, ky, kx, oh, ow, self.stride);
                    target += &row;
                }
            }
        }

        (
            input_gradient.into_dyn(),
            vec![
                ParameterGradients { values: weight_gradient.into_dyn() },
                ParameterGradients { values: bias_gradient.into_dyn() },
            ],
        )
    }

    fn parameters(&self) -> Vec<&Parameter> {
        vec![&self.weights, &self.biases]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        vec![&mut self.weights, &mut self.biases]
    }
}