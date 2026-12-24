//! Background removal: saves a stored picture as a PNG with a transparent
//! background, ready to generate a model from.

mod cutout;
mod map;
mod network;
#[cfg(test)]
mod tests;

use std::io::Cursor;

use image::{
    DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageReader, RgbaImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
    imageops,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

use self::cutout::{Area, Cutout};
use crate::{
    Asset, AssetKind, CoreError, CoreResult, MAX_IMAGE_BYTES, OperationCore,
    generation::read_generation_reference, job_execution::JobExecution,
};

pub const IMAGE_MATTE_OPERATION: &str = "image.matte";

/// Share of clearly transparent pixels from which a picture counts as cut out.
/// A few are common in screenshots with round corners.
const TRANSPARENT_SHARE: f64 = 0.01;
/// Space around a cropped subject, as a share of its longer side.
const CROP_MARGIN: f64 = 0.05;

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MatteOptions {
    /// Trim the picture to the subject, with a small margin.
    #[serde(default)]
    pub crop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MatteReport {
    /// The picture already had a transparent background. Nothing was saved, and the
    /// result is the source asset.
    pub already_transparent: bool,
    /// Size of the resulting picture in pixels.
    pub width: u32,
    pub height: u32,
    /// Share of the source picture that the subject covers, from 0 to 1.
    pub subject_share: f64,
    /// The part of the source picture that was kept, in its pixels. Only with
    /// `crop`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cropped_to: Option<CropArea>,
    /// The picture was made smaller, because its PNG would have been over the size
    /// limit for images.
    pub reduced: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CropArea {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatteResult {
    pub asset: Asset,
    pub report: MatteReport,
}

impl OperationCore {
    /// Check everything known before the job runs.
    pub fn check_image_matte(&self, asset_id: &str) -> CoreResult<Asset> {
        let source = self
            .store()
            .get_asset(asset_id)?
            .ok_or_else(|| CoreError::NotFound(format!("Asset '{asset_id}' was not found.")))?;
        if source.kind != AssetKind::Image {
            return Err(CoreError::InvalidInput(
                "Background removal needs a PNG or JPEG image.".into(),
            ));
        }
        if source.trashed {
            return Err(CoreError::Conflict(
                "This image is in Trash. Restore it in Inventory → Manage before editing.".into(),
            ));
        }
        Ok(source)
    }

    pub fn matte_image(&self, asset_id: &str, options: &MatteOptions) -> CoreResult<MatteResult> {
        self.matte_image_with_execution(asset_id, options, JobExecution::default())
    }

    /// Also finishes the job, unless it fails.
    pub fn matte_image_for_job(
        &self,
        asset_id: &str,
        options: &MatteOptions,
        job_id: &str,
    ) -> CoreResult<MatteResult> {
        let execution = JobExecution::for_job(self.store(), job_id);
        let result = self.matte_image_with_execution(asset_id, options, execution)?;
        if result.report.already_transparent {
            self.store().finish_job(
                job_id,
                Ok(json!({"asset_id": result.asset.id, "report": result.report})),
            )?;
        }
        Ok(result)
    }

    fn matte_image_with_execution(
        &self,
        asset_id: &str,
        options: &MatteOptions,
        execution: JobExecution<'_>,
    ) -> CoreResult<MatteResult> {
        execution.stage("load_image")?;
        let source = self.check_image_matte(asset_id)?;
        let (bytes, _) = read_generation_reference(self, &source)?;
        let picture = Picture::decode(&bytes)?;
        drop(bytes);
        if let Some(subject_share) = picture.existing_cutout() {
            if subject_share == 0.0 {
                return Err(cutout::nothing_found());
            }
            let report = MatteReport {
                already_transparent: true,
                width: picture.pixels.width(),
                height: picture.pixels.height(),
                subject_share,
                cropped_to: None,
                reduced: false,
            };
            return Ok(MatteResult {
                asset: source,
                report,
            });
        }
        execution.stage("find_subject")?;
        let (png, report) = remove_background(picture, options, execution)?;
        let metadata = json!({"operation": IMAGE_MATTE_OPERATION, "report": report});
        let job = execution.begin_asset_commit(json!({"report": report}))?;
        let asset = self
            .store()
            .save_derived_image(&source, "cutout", &png, metadata, job)?;
        Ok(MatteResult { asset, report })
    }
}

struct Picture {
    pixels: RgbaImage,
    color_profile: Option<Vec<u8>>,
}

impl Picture {
    fn decode(bytes: &[u8]) -> CoreResult<Self> {
        let failed = |error: image::ImageError| {
            CoreError::InvalidInput(format!("The image could not be read ({error})."))
        };
        let mut decoder = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()?
            .into_decoder()
            .map_err(failed)?;
        // The PNG has no camera orientation, so turn the pixels instead.
        let orientation = decoder.orientation().map_err(failed)?;
        // Profiles for gray or CMYK do not fit the RGB result.
        let color_profile = decoder
            .icc_profile()
            .map_err(failed)?
            .filter(|profile| profile.get(16..20) == Some(b"RGB "));
        let mut picture = DynamicImage::from_decoder(decoder).map_err(failed)?;
        picture.apply_orientation(orientation);
        Ok(Self {
            pixels: picture.into_rgba8(),
            color_profile,
        })
    }

    /// The share of the visible pixels, if the background is transparent already.
    fn existing_cutout(&self) -> Option<f64> {
        let visible = self.pixels.pixels().filter(|pixel| pixel.0[3] >= 128);
        let share = visible.count() as f64 / self.pixels.pixels().len() as f64;
        (share <= 1.0 - TRANSPARENT_SHARE).then_some(share)
    }

    fn encode(&self, pixels: &RgbaImage) -> CoreResult<Vec<u8>> {
        let failed = |error: String| {
            CoreError::OperationUnavailable(format!("The image could not be written ({error})."))
        };
        let mut png = Vec::new();
        let mut encoder =
            PngEncoder::new_with_quality(&mut png, CompressionType::Default, FilterType::Adaptive);
        if let Some(profile) = &self.color_profile {
            encoder
                .set_icc_profile(profile.clone())
                .map_err(|error| failed(error.to_string()))?;
        }
        encoder
            .write_image(
                pixels.as_raw(),
                pixels.width(),
                pixels.height(),
                ExtendedColorType::Rgba8,
            )
            .map_err(|error| failed(error.to_string()))?;
        Ok(png)
    }
}

fn remove_background(
    mut picture: Picture,
    options: &MatteOptions,
    execution: JobExecution<'_>,
) -> CoreResult<(Vec<u8>, MatteReport)> {
    let cutout = Cutout::find(&picture.pixels, || execution.checkpoint())?;
    execution.stage("remove_background")?;
    let original_size = picture.pixels.dimensions();
    let mut reduced = false;
    loop {
        let mut result = cutout.apply(&picture.pixels, || execution.checkpoint())?;
        let mut cropped_to = None;
        if options.crop {
            let (width, height) = (result.width() as usize, result.height() as usize);
            let raw = result.as_raw();
            let area = Area::around(width, height, |index| raw[index * 4 + 3] > 12)
                .ok_or_else(cutout::nothing_found)?
                .with_margin(CROP_MARGIN, width, height);
            let [left, top, width, height] =
                [area.left, area.top, area.width, area.height].map(|value| value as u32);
            result = imageops::crop_imm(&result, left, top, width, height).to_image();
            let scale = f64::from(original_size.0) / f64::from(picture.pixels.width());
            let [left, top, width, height] =
                [left, top, width, height].map(|value| (f64::from(value) * scale).round() as u32);
            cropped_to = Some(CropArea {
                left,
                top,
                width: width.min(original_size.0 - left),
                height: height.min(original_size.1 - top),
            });
        }
        execution.checkpoint()?;
        let png = picture.encode(&result)?;
        if png.len() <= MAX_IMAGE_BYTES {
            let report = MatteReport {
                already_transparent: false,
                width: result.width(),
                height: result.height(),
                subject_share: cutout.share,
                cropped_to,
                reduced,
            };
            return Ok((png, report));
        }
        // A photo that was a JPEG can be too large as a PNG.
        let scale = (MAX_IMAGE_BYTES as f64 / png.len() as f64).sqrt() * 0.95;
        let side = |length: u32| ((f64::from(length) * scale) as u32).max(1);
        let (width, height) = picture.pixels.dimensions();
        picture.pixels = imageops::resize(
            &picture.pixels,
            side(width),
            side(height),
            imageops::FilterType::Lanczos3,
        );
        reduced = true;
    }
}
