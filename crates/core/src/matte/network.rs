//! U²-Net (small variant), which finds the subject of a picture.

use image::{RgbImage, imageops};
use rten::{Model, ModelOptions, op_registry};
use rten_tensor::{NdTensor, prelude::*};

use crate::{CoreError, CoreResult};

/// See `models/u2netp/README.md` for where it comes from.
pub(super) static WEIGHTS: &[u8] = include_bytes!("../../models/u2netp/u2netp.onnx");

/// The network only takes pictures of this width and height.
pub(super) const INPUT_SIZE: usize = 320;
/// Mean and spread of the colors that it was trained with.
const NORMALIZATION: [(f32, f32); 3] = [(0.485, 0.229), (0.456, 0.224), (0.406, 0.225)];

pub(super) struct Network(Model);

impl Network {
    pub(super) fn load() -> CoreResult<Self> {
        let operators = op_registry!(
            Add, Cast, Concat, Conv, Gather, MaxPool, Relu, Resize, Shape, Sigmoid, Slice,
            Unsqueeze
        );
        ModelOptions::with_ops(operators)
            .load_static_slice(WEIGHTS)
            .map(Self)
            .map_err(failed)
    }

    /// How likely each pixel belongs to the subject, on a square grid. The picture
    /// is also judged as its mirror image: the network often misses a part on one
    /// side only.
    pub(super) fn find_subject(&self, picture: &RgbImage) -> CoreResult<Vec<f32>> {
        let size = INPUT_SIZE as u32;
        let picture = imageops::resize(picture, size, size, imageops::FilterType::Lanczos3);
        let mut result = self.run(&picture)?;
        let mirrored = self.run(&imageops::flip_horizontal(&picture))?;
        for (line, mirrored) in result
            .as_chunks_mut::<INPUT_SIZE>()
            .0
            .iter_mut()
            .zip(mirrored.as_chunks::<INPUT_SIZE>().0)
        {
            for (value, other) in line.iter_mut().zip(mirrored.iter().rev()) {
                *value = (*value + other) / 2.0;
            }
        }
        Ok(result)
    }

    fn run(&self, picture: &RgbImage) -> CoreResult<Vec<f32>> {
        let brightest = picture.iter().copied().max().unwrap_or(0).max(1);
        let input = NdTensor::from_fn([1, 3, INPUT_SIZE, INPUT_SIZE], |[_, channel, y, x]| {
            let (mean, spread) = NORMALIZATION[channel];
            let value = picture.get_pixel(x as u32, y as u32).0[channel];
            (f32::from(value) / f32::from(brightest) - mean) / spread
        });
        // The other outputs are drafts that the first one combines.
        let output = self.0.run_one(input.view().into(), None).map_err(failed)?;
        let output: NdTensor<f32, 4> = output.try_into().map_err(failed)?;
        Ok(output.to_vec())
    }
}

fn failed(error: impl std::fmt::Display) -> CoreError {
    CoreError::OperationUnavailable(format!("The background removal model failed: {error}"))
}
