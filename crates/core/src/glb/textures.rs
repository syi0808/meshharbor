//! Shrink and convert the textures embedded in a GLB.

use super::{
    GlbFile,
    access::{buffer_view_range, has_external_resources, validate_single_embedded_buffer},
    array, compressed_geometry,
    generated::embedded_data,
    ktx2,
    repack::repack,
    webp,
};
use crate::{
    CoreError,
    parallel::{self, Stop},
};
use image::{ImageDecoder, ImageEncoder, ImageFormat, ImageReader};
use meshharbor_atlas_baker::glb::append_view;
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap},
    io::Cursor,
    sync::Arc,
};

/// Hosted generators can return 8K textures.
const MAX_SOURCE_DIMENSION: u32 = 8192;
/// Room for one 16-bit RGBA image of that size.
const MAX_DECODER_BYTES: u64 = 8 * 8192 * 8192;
/// Images are converted side by side only while they are together no larger than
/// one image of that size, so several need no more memory than one may need.
const MAX_PIXELS_AT_ONCE: u64 = 8192 * 8192;
/// Texture extensions that replace the core `source` of a texture.
const SOURCE_EXTENSIONS: [&str; 3] = [WEBP_EXTENSION, BASISU_EXTENSION, "MSFT_texture_dds"];
const WEBP_EXTENSION: &str = "EXT_texture_webp";
const BASISU_EXTENSION: &str = "KHR_texture_basisu";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureFormat {
    /// Keep PNG as PNG and JPEG as JPEG.
    Original,
    #[default]
    Webp,
    /// GPU-compressed textures, which stay small in video memory.
    Ktx2,
}

#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct TextureOptions {
    pub(crate) max_size: u32,
    pub(crate) format: TextureFormat,
    pub(crate) quality: u8,
}

impl Default for TextureOptions {
    fn default() -> Self {
        Self {
            max_size: 2048,
            format: TextureFormat::default(),
            quality: 85,
        }
    }
}

impl TextureOptions {
    pub(crate) fn validate(&self) -> Result<(), CoreError> {
        if !(16..=MAX_SOURCE_DIMENSION).contains(&self.max_size) {
            return Err(CoreError::InvalidInput(format!(
                "max_size must be from 16 to {MAX_SOURCE_DIMENSION}."
            )));
        }
        if !(1..=100).contains(&self.quality) {
            return Err(CoreError::InvalidInput(
                "quality must be from 1 to 100.".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct TextureChange {
    image: usize,
    role: Role,
    mime_type_before: String,
    mime_type_after: String,
    width_before: u32,
    height_before: u32,
    width_after: u32,
    height_after: u32,
    bytes_before: u64,
    bytes_after: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct TextureReport {
    pub(crate) input_bytes: u64,
    pub(crate) output_bytes: u64,
    format: TextureFormat,
    max_size: u32,
    textures: u64,
    changed_textures: u64,
    texture_bytes_before: u64,
    texture_bytes_after: u64,
    /// With mipmaps, as a viewer uploads them.
    estimated_gpu_bytes_before: u64,
    estimated_gpu_bytes_after: u64,
    changes: Vec<TextureChange>,
    pub(crate) warnings: Vec<String>,
}

/// What the numbers in a texture mean, which decides how they may be averaged
/// and how much a lossy encoder may change them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Role {
    /// sRGB color with optional coverage in alpha.
    Color,
    /// Tangent-space directions.
    Normal,
    /// Independent linear channels, such as roughness and metalness.
    Data,
}

pub(super) struct Pixels {
    pub(super) width: u32,
    pub(super) height: u32,
    /// Exactly `width * height` RGBA pixels.
    pub(super) rgba: Vec<u8>,
}

/// Returns `None` if no texture would change.
pub(crate) fn optimize_textures_glb(
    bytes: &[u8],
    options: TextureOptions,
    checkpoint: impl FnMut() -> Result<(), CoreError>,
) -> Result<Option<(Vec<u8>, TextureReport)>, CoreError> {
    ConvertedTextures::new(bytes, options, &[options.max_size], checkpoint)?.apply(bytes, 0)
}

/// The textures of one model, converted once for each of several size limits.
pub(crate) struct ConvertedTextures {
    options: TextureOptions,
    sizes: Vec<u32>,
    /// For every used image, its result for each size limit.
    images: Vec<Vec<Conversion>>,
}

impl ConvertedTextures {
    /// Every size is made from the original image, which is decoded only once.
    /// `sizes` replace the size limit of the options.
    pub(crate) fn new(
        bytes: &[u8],
        options: TextureOptions,
        sizes: &[u32],
        checkpoint: impl FnMut() -> Result<(), CoreError>,
    ) -> Result<Self, CoreError> {
        for max_size in sizes {
            TextureOptions {
                max_size: *max_size,
                ..options
            }
            .validate()?;
        }
        let glb = parse_with_textures(bytes)?;
        let sources = used_images(&glb.document)
            .into_iter()
            .map(|(image, role)| Ok((image, role, image_source(&glb, image)?)))
            .collect::<Result<Vec<_>, CoreError>>()?;
        // An unreadable image fails below, with its number in the message.
        let largest = sources
            .iter()
            .filter_map(|(_, _, source)| dimensions(source).ok())
            .map(|(width, height)| u64::from(width) * u64::from(height))
            .max()
            .unwrap_or(1);
        let mut workers = parallel::available_threads();
        if options.format == TextureFormat::Ktx2 {
            workers = workers.div_ceil(ktx2::encoder_threads());
        }
        let images = parallel::map(
            &sources,
            workers.min((MAX_PIXELS_AT_ONCE / largest.max(1)) as usize),
            |(image, role, source), stop| {
                convert(source, *role, options, sizes, stop).map_err(|error| match error {
                    CoreError::Cancelled => error,
                    _ => CoreError::OperationUnavailable(format!("Texture {image}: {error}")),
                })
            },
            checkpoint,
        )?;
        Ok(Self {
            options,
            sizes: sizes.to_vec(),
            images,
        })
    }

    /// Put the textures made for one of the size limits into the model they came
    /// from, or into a copy of it with other triangles. Returns `None` if no
    /// texture would change.
    pub(crate) fn apply(
        &self,
        bytes: &[u8],
        size: usize,
    ) -> Result<Option<(Vec<u8>, TextureReport)>, CoreError> {
        let mut glb = parse_with_textures(bytes)?;
        let used = used_images(&glb.document);
        if used.len() != self.images.len() {
            return Err(CoreError::InvalidInput(
                "The converted textures belong to another model.".into(),
            ));
        }
        let mut report = TextureReport {
            input_bytes: bytes.len() as u64,
            output_bytes: 0,
            format: self.options.format,
            max_size: self.sizes[size],
            textures: 0,
            changed_textures: 0,
            texture_bytes_before: 0,
            texture_bytes_after: 0,
            estimated_gpu_bytes_before: 0,
            estimated_gpu_bytes_after: 0,
            changes: Vec::new(),
            warnings: Vec::new(),
        };
        let mut replacements = HashMap::new();
        for ((image, role), sizes) in used.into_iter().zip(&self.images) {
            let source = image_source(&glb, image)?;
            report.textures += 1;
            report.texture_bytes_before += source.len() as u64;
            let Some(converted) = &sizes[size] else {
                report.texture_bytes_after += source.len() as u64;
                if ktx2::is_ktx2(&source) {
                    report
                        .warnings
                        .push(format!("Texture {image} is already KTX2 and was kept."));
                } else if let Ok((width, height)) = dimensions(&source) {
                    let gpu = gpu_bytes(width, height, 4);
                    report.estimated_gpu_bytes_before += gpu;
                    report.estimated_gpu_bytes_after += gpu;
                } else {
                    report.warnings.push(format!(
                        "Texture {image} uses an unsupported image format and was kept."
                    ));
                }
                continue;
            };
            let change = converted.change(image, role, &source);
            report.texture_bytes_after += change.bytes_after;
            report.estimated_gpu_bytes_before +=
                gpu_bytes(change.width_before, change.height_before, 4);
            // Transcoded blocks take one byte per texel.
            let texel_bytes = if converted.mime == "image/ktx2" { 1 } else { 4 };
            report.estimated_gpu_bytes_after +=
                gpu_bytes(change.width_after, change.height_after, texel_bytes);
            if converted.reduced_depth {
                report.warnings.push(format!(
                    "Texture {image} had 16 bits per channel and now has 8."
                ));
            }
            let entry = &mut glb.document["images"][image];
            entry["mimeType"] = json!(converted.mime);
            if let Some(entry) = entry.as_object_mut() {
                entry.remove("uri");
            }
            // Another image may share the old view, so always use a new one.
            if !glb.document["bufferViews"].is_array() {
                glb.document["bufferViews"] = json!([]);
            }
            let binary = glb.binary.get_or_insert_default();
            let view = append_view(&mut glb.document, binary, &[], None)?;
            glb.document["images"][image]["bufferView"] = json!(view);
            replacements.insert(view, converted.bytes.clone());
            report.changes.push(change);
        }
        report.changed_textures = report.changes.len() as u64;
        if report.changes.is_empty() {
            return Ok(None);
        }
        point_textures_at_their_format(&mut glb.document);
        drop_unused_images(&mut glb.document);
        repack(&mut glb, replacements)?;
        let output = glb.write()?;
        report.output_bytes = output.len() as u64;
        Ok(Some((output, report)))
    }
}

/// Read a GLB whose textures can be edited.
fn parse_with_textures(bytes: &[u8]) -> Result<GlbFile, CoreError> {
    let mut glb = GlbFile::parse(bytes)?;
    if compressed_geometry(&glb.document) {
        return Err(CoreError::OperationUnavailable(format!(
            "Textures of a compressed GLB cannot be edited. {}",
            super::COMPRESSED_GUIDANCE
        )));
    }
    if has_external_resources(&glb.document) {
        return Err(CoreError::OperationUnavailable(
            "Texture optimization requires embedded textures and buffers.".into(),
        ));
    }
    let binary = glb.binary.get_or_insert_default();
    validate_single_embedded_buffer(&glb.document, binary.len())?;
    Ok(glb)
}

/// The encoded bytes of an embedded image.
fn image_source(glb: &GlbFile, image: usize) -> Result<Cow<'_, [u8]>, CoreError> {
    let entry = &glb.document["images"][image];
    let binary = glb.binary.as_deref().unwrap_or_default();
    match (entry.get("uri"), entry["bufferView"].as_u64()) {
        (Some(uri), _) => Ok(embedded_data(uri)?.into()),
        (None, Some(view)) => {
            Ok(binary[buffer_view_range(&glb.document, view as usize, binary.len())?].into())
        }
        (None, None) => Err(CoreError::InvalidInput("GLB image has no data.".into())),
    }
}

/// The image a texture shows in a viewer that knows its extensions.
fn effective_source(texture: &Value) -> Option<usize> {
    SOURCE_EXTENSIONS
        .iter()
        .find_map(|name| texture["extensions"][name]["source"].as_u64())
        .or_else(|| texture["source"].as_u64())
        .map(|source| source as usize)
}

/// Every image shown by a texture, with its role in the materials.
fn used_images(document: &Value) -> Vec<(usize, Role)> {
    fn visit(value: &Value, found: &mut impl FnMut(&str, usize)) {
        let Some(fields) = value.as_object() else {
            return;
        };
        for (name, field) in fields {
            // Material extensions name their maps like the core properties.
            if name.ends_with("Texture")
                && let Some(texture) = field["index"].as_u64()
            {
                found(name, texture as usize);
            } else {
                visit(field, found);
            }
        }
    }

    let textures = array(document, "textures");
    let mut roles = vec![None; array(document, "images").len()];
    let mut assign = |texture: usize, role: Role| {
        if let Some(source) = textures.get(texture).and_then(effective_source)
            && let Some(known) = roles.get_mut(source)
        {
            *known = Some(match *known {
                None => role,
                Some(previous) if previous == role => role,
                // One image for two purposes: treat its channels as numbers.
                Some(_) => Role::Data,
            });
        }
    };
    let mut mapped = BTreeSet::new();
    for material in array(document, "materials") {
        visit(material, &mut |name, texture| {
            mapped.insert(texture);
            assign(
                texture,
                match name {
                    "baseColorTexture"
                    | "emissiveTexture"
                    | "diffuseTexture"
                    | "specularColorTexture"
                    | "specularGlossinessTexture"
                    | "sheenColorTexture" => Role::Color,
                    _ if name.to_ascii_lowercase().contains("normal") => Role::Normal,
                    _ => Role::Data,
                },
            );
        });
    }
    for texture in (0..textures.len()).filter(|texture| !mapped.contains(texture)) {
        assign(texture, Role::Color);
    }
    roles
        .into_iter()
        .enumerate()
        .filter_map(|(image, role)| Some((image, role?)))
        .collect()
}

/// `None` if an image is best left as it is. Several sizes can share one result.
type Conversion = Option<Arc<Converted>>;

struct Converted {
    bytes: Vec<u8>,
    mime: &'static str,
    mime_before: &'static str,
    size_before: (u32, u32),
    size_after: (u32, u32),
    reduced_depth: bool,
}

impl Converted {
    fn change(&self, image: usize, role: Role, source: &[u8]) -> TextureChange {
        TextureChange {
            image,
            role,
            mime_type_before: self.mime_before.into(),
            mime_type_after: self.mime.into(),
            width_before: self.size_before.0,
            height_before: self.size_before.1,
            width_after: self.size_after.0,
            height_after: self.size_after.1,
            bytes_before: source.len() as u64,
            bytes_after: self.bytes.len() as u64,
        }
    }
}

fn gpu_bytes(width: u32, height: u32, texel_bytes: u64) -> u64 {
    u64::from(width) * u64::from(height) * texel_bytes * 4 / 3
}

fn image_error(error: image::ImageError) -> CoreError {
    CoreError::InvalidInput(format!("the image could not be read ({error})"))
}

fn reader(source: &[u8]) -> Result<ImageReader<Cursor<&[u8]>>, CoreError> {
    let mut reader = ImageReader::new(Cursor::new(source)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_DIMENSION);
    limits.max_image_height = Some(MAX_SOURCE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODER_BYTES);
    reader.limits(limits);
    Ok(reader)
}

fn dimensions(source: &[u8]) -> Result<(u32, u32), CoreError> {
    reader(source)?.into_dimensions().map_err(image_error)
}

/// Decode an image once and convert it for every size limit.
fn convert(
    source: &[u8],
    role: Role,
    options: TextureOptions,
    sizes: &[u32],
    stop: &Stop,
) -> Result<Vec<Conversion>, CoreError> {
    let reader = reader(source)?;
    let (format, mime_before) = match reader.format() {
        Some(format @ ImageFormat::Png) => (format, "image/png"),
        Some(format @ ImageFormat::Jpeg) => (format, "image/jpeg"),
        Some(format @ ImageFormat::WebP) => (format, "image/webp"),
        _ => return Ok(vec![None; sizes.len()]),
    };
    let decoder = reader.into_decoder().map_err(image_error)?;
    let size_before = decoder.dimensions();
    let deep = decoder.color_type().bytes_per_pixel() / decoder.color_type().channel_count() > 1;
    let same_format = match options.format {
        TextureFormat::Original => true,
        TextureFormat::Webp => format == ImageFormat::WebP,
        TextureFormat::Ktx2 => false,
    };
    let mut decoder = Some(decoder);
    let mut original = None;
    // Limits above the size of the image all have the same result.
    let mut done: Vec<((u32, u32), Conversion)> = Vec::new();
    let mut results = Vec::with_capacity(sizes.len());
    for max_size in sizes {
        let mut size = fit(size_before, *max_size);
        if options.format == TextureFormat::Ktx2 {
            size = (whole_blocks(size.0), whole_blocks(size.1));
        }
        if let Some((_, result)) = done.iter().find(|(known, _)| *known == size) {
            results.push(result.clone());
            continue;
        }
        let resized = size != size_before;
        if !resized && same_format {
            done.push((size, None));
            results.push(None);
            continue;
        }
        if let Some(decoder) = decoder.take() {
            let decoded = image::DynamicImage::from_decoder(decoder).map_err(image_error)?;
            original = Some(Pixels {
                width: size_before.0,
                height: size_before.1,
                rgba: decoded.into_rgba8().into_raw(),
            });
        }
        let original = original.as_ref().expect("decoded above");
        stop.check()?;
        let smaller = resized.then(|| resize(original, size.0, size.1, role));
        let pixels = smaller.as_ref().unwrap_or(original);
        stop.check()?;
        let (bytes, mime) = match (options.format, format) {
            (TextureFormat::Ktx2, _) => {
                (ktx2::encode(pixels, role, options.quality)?, "image/ktx2")
            }
            (TextureFormat::Original, ImageFormat::Png) => (encode_png(pixels)?, mime_before),
            (TextureFormat::Original, ImageFormat::Jpeg) => {
                (encode_jpeg(pixels, options.quality)?, mime_before)
            }
            _ => (
                webp::encode(pixels, role, options.quality, stop)?,
                "image/webp",
            ),
        };
        let kept = !resized && options.format != TextureFormat::Ktx2 && bytes.len() >= source.len();
        let result = (!kept).then(|| {
            Arc::new(Converted {
                bytes,
                mime,
                mime_before,
                size_before,
                size_after: size,
                reduced_depth: deep,
            })
        });
        done.push((size, result.clone()));
        results.push(result);
    }
    Ok(results)
}

fn fit((width, height): (u32, u32), max_size: u32) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= max_size {
        return (width, height);
    }
    let scale = |side: u32| {
        let scaled = u64::from(side) * u64::from(max_size) + u64::from(longest) / 2;
        ((scaled / u64::from(longest)) as u32).max(1)
    };
    (scale(width), scale(height))
}

fn whole_blocks(side: u32) -> u32 {
    ((side + ktx2::BLOCK / 2) / ktx2::BLOCK).max(1) * ktx2::BLOCK
}

/// Average the source area under every output pixel.
fn resize(source: &Pixels, width: u32, height: u32, role: Role) -> Pixels {
    let columns = coverage(source.width, width);
    let rows = coverage(source.height, height);
    let decode = Decode::new(role);
    let stride = source.width as usize * 4;
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    let mut narrowed: Vec<[f32; 5]> = vec![[0.0; 5]; columns.len()];
    let mut narrowed_row = None;
    let mut sums = vec![[0.0f32; 5]; columns.len()];
    for row in &rows {
        sums.fill([0.0; 5]);
        for (offset, row_weight) in row.weights.iter().enumerate() {
            let y = row.start + offset;
            if narrowed_row != Some(y) {
                let pixels = &source.rgba[y * stride..][..stride];
                for (sum, column) in narrowed.iter_mut().zip(&columns) {
                    *sum = [0.0; 5];
                    for (offset, weight) in column.weights.iter().enumerate() {
                        let pixel = decode.pixel(&pixels[(column.start + offset) * 4..][..4]);
                        for (sum, value) in sum.iter_mut().zip(pixel) {
                            *sum += value * weight;
                        }
                    }
                }
                narrowed_row = Some(y);
            }
            for (sum, narrowed) in sums.iter_mut().zip(&narrowed) {
                for (sum, value) in sum.iter_mut().zip(narrowed) {
                    *sum += value * row_weight;
                }
            }
        }
        rgba.extend(sums.iter().flat_map(|sum| encode_pixel(role, *sum)));
    }
    Pixels {
        width,
        height,
        rgba,
    }
}

struct Coverage {
    start: usize,
    /// How much of the output pixel each source pixel covers. They add up to 1.
    weights: Vec<f32>,
}

fn coverage(source: u32, output: u32) -> Vec<Coverage> {
    let scale = f64::from(source) / f64::from(output);
    (0..output)
        .map(|index| {
            let from = f64::from(index) * scale;
            let to = (from + scale).min(f64::from(source));
            let start = (from as usize).min(source as usize - 1);
            let end = (to.ceil() as usize).clamp(start + 1, source as usize);
            let covered =
                |pixel: usize| (to.min((pixel + 1) as f64) - from.max(pixel as f64)).max(0.0);
            let total: f64 = (start..end).map(covered).sum();
            Coverage {
                start,
                weights: (start..end)
                    .map(|pixel| (covered(pixel) / total) as f32)
                    .collect(),
            }
        })
        .collect()
}

/// Turns a stored pixel into numbers that can be averaged: three channels
/// scaled by the pixel's weight, its alpha, and that weight.
struct Decode {
    role: Role,
    linear: [f32; 256],
}

impl Decode {
    fn new(role: Role) -> Self {
        let linear = std::array::from_fn(|value| {
            let value = value as f32 / 255.0;
            if role != Role::Color {
                value
            } else if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        });
        Self { role, linear }
    }

    fn pixel(&self, pixel: &[u8]) -> [f32; 5] {
        let alpha = f32::from(pixel[3]) / 255.0;
        // Hidden colors must not bleed into visible ones, but a fully hidden
        // area still keeps its color.
        let weight = if self.role == Role::Color {
            alpha + 1e-4
        } else {
            1.0
        };
        let [red, green, blue] = [0, 1, 2].map(|channel| self.linear[pixel[channel] as usize]);
        [red * weight, green * weight, blue * weight, alpha, weight]
    }
}

fn encode_pixel(role: Role, [red, green, blue, alpha, weight]: [f32; 5]) -> [u8; 4] {
    let mut channels = [red, green, blue].map(|channel| channel / weight);
    match role {
        Role::Color => {
            channels = channels.map(|value| {
                if value <= 0.003_130_8 {
                    value * 12.92
                } else {
                    1.055 * value.powf(1.0 / 2.4) - 0.055
                }
            });
        }
        Role::Normal => {
            let direction = channels.map(|value| value * 2.0 - 1.0);
            let length = direction.iter().map(|value| value * value).sum::<f32>();
            // Opposite directions cancel out. Leave such an average alone.
            if length > 1e-6 {
                channels = direction.map(|value| value / length.sqrt() * 0.5 + 0.5);
            }
        }
        Role::Data => {}
    }
    let byte = |value: f32| (value * 255.0).round().clamp(0.0, 255.0) as u8;
    [
        byte(channels[0]),
        byte(channels[1]),
        byte(channels[2]),
        byte(alpha),
    ]
}

fn is_opaque(pixels: &Pixels) -> bool {
    pixels
        .rgba
        .iter()
        .skip(3)
        .step_by(4)
        .all(|alpha| *alpha == 255)
}

fn rgb(pixels: &Pixels) -> Vec<u8> {
    let (pixels, _) = pixels.rgba.as_chunks::<4>();
    pixels
        .iter()
        .flat_map(|[red, green, blue, _]| [*red, *green, *blue])
        .collect()
}

fn encode_error(error: image::ImageError) -> CoreError {
    CoreError::OperationUnavailable(format!("the image could not be written ({error})"))
}

fn encode_png(pixels: &Pixels) -> Result<Vec<u8>, CoreError> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    let mut bytes = Vec::new();
    let encoder =
        PngEncoder::new_with_quality(&mut bytes, CompressionType::Default, FilterType::Adaptive);
    let (data, color) = if is_opaque(pixels) {
        (&rgb(pixels), image::ExtendedColorType::Rgb8)
    } else {
        (&pixels.rgba, image::ExtendedColorType::Rgba8)
    };
    encoder
        .write_image(data, pixels.width, pixels.height, color)
        .map_err(encode_error)?;
    Ok(bytes)
}

fn encode_jpeg(pixels: &Pixels, quality: u8) -> Result<Vec<u8>, CoreError> {
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
        .write_image(
            &rgb(pixels),
            pixels.width,
            pixels.height,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(encode_error)?;
    Ok(bytes)
}

/// Give every texture the one source, and the extension, that its image needs.
fn point_textures_at_their_format(document: &mut Value) {
    let formats: Vec<_> = array(document, "images")
        .iter()
        .map(|image| match image["mimeType"].as_str() {
            Some("image/webp") => Some(Some(WEBP_EXTENSION)),
            Some("image/ktx2") => Some(Some(BASISU_EXTENSION)),
            Some("image/png" | "image/jpeg") => Some(None),
            _ => None,
        })
        .collect();
    let mut used = [false; 2];
    for texture in document["textures"].as_array_mut().into_iter().flatten() {
        let Some(source) = effective_source(texture) else {
            continue;
        };
        let Some(extension) = formats.get(source).copied().flatten() else {
            continue;
        };
        let Some(fields) = texture.as_object_mut() else {
            continue;
        };
        fields.remove("source");
        if let Some(extensions) = fields.get_mut("extensions").and_then(Value::as_object_mut) {
            for name in SOURCE_EXTENSIONS {
                extensions.remove(name);
            }
            if extensions.is_empty() {
                fields.remove("extensions");
            }
        }
        match extension {
            Some(name) => texture["extensions"][name] = json!({"source": source}),
            None => texture["source"] = json!(source),
        }
    }
    for texture in array(document, "textures") {
        for (used, name) in used.iter_mut().zip([WEBP_EXTENSION, BASISU_EXTENSION]) {
            *used |= texture["extensions"].get(name).is_some();
        }
    }
    for (used, name) in used.into_iter().zip([WEBP_EXTENSION, BASISU_EXTENSION]) {
        for list in ["extensionsUsed", "extensionsRequired"] {
            super::set_extension(document, list, name, used);
        }
    }
}

/// Remove the fallback images that no texture shows any more.
fn drop_unused_images(document: &mut Value) {
    // This extension refers to images directly.
    if document["extensions"]
        .get("EXT_lights_image_based")
        .is_some()
    {
        return;
    }
    let mut sources = BTreeSet::new();
    for texture in array(document, "textures") {
        sources.extend(texture["source"].as_u64());
        for name in SOURCE_EXTENSIONS {
            sources.extend(texture["extensions"][name]["source"].as_u64());
        }
    }
    let position: HashMap<u64, usize> = sources
        .iter()
        .enumerate()
        .map(|(new, old)| (*old, new))
        .collect();
    let renumber = |source: &mut Value| {
        if let Some(new) = source.as_u64().and_then(|old| position.get(&old)) {
            *source = json!(new);
        }
    };
    for texture in document["textures"].as_array_mut().into_iter().flatten() {
        if let Some(source) = texture.get_mut("source") {
            renumber(source);
        }
        for name in SOURCE_EXTENSIONS {
            if let Some(source) = texture
                .get_mut("extensions")
                .and_then(|extensions| extensions.get_mut(name)?.get_mut("source"))
            {
                renumber(source);
            }
        }
    }
    let images = array(document, "images");
    document["images"] = sources
        .iter()
        .filter_map(|source| images.get(*source as usize).cloned())
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;
    use meshharbor_atlas_baker::glb::write_glb;

    fn png(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        encode_png(&Pixels {
            width,
            height,
            rgba: (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .flat_map(|(x, y)| pixel(x, y))
                .collect(),
        })
        .unwrap()
    }

    fn noise(x: u32, y: u32) -> [u8; 4] {
        let value = (x * 7919 + y * 104_729) ^ (x * y);
        [value as u8, (value >> 3) as u8, (value >> 5) as u8, 255]
    }

    /// A triangle with a base color, a normal map and a WebP color map that has
    /// a PNG fallback.
    fn textured_glb(size: u32) -> Vec<u8> {
        let color = png(size, size, noise);
        let normal = png(size, size, |x, _| {
            if x % 2 == 0 {
                [255, 128, 128, 255]
            } else {
                [0, 128, 128, 255]
            }
        });
        let fallback = png(4, 4, |_, _| [9, 9, 9, 255]);
        let emissive = webp::encode(
            &Pixels {
                width: size,
                height: size,
                rgba: vec![200; (size * size * 4) as usize],
            },
            Role::Color,
            80,
            &Stop::default(),
        )
        .unwrap();
        let mut document = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": [WEBP_EXTENSION],
            "bufferViews": [],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "materials": [{
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                "normalTexture": {"index": 1},
                "emissiveTexture": {"index": 2}
            }],
            "textures": [
                {"source": 0},
                {"source": 1},
                {"source": 2, "extensions": {WEBP_EXTENSION: {"source": 3}}}
            ],
            "images": [
                {"bufferView": 2, "mimeType": "image/png"},
                {"bufferView": 3, "mimeType": "image/png"},
                {"bufferView": 4, "mimeType": "image/png"},
                {"bufferView": 5, "mimeType": "image/webp"}
            ],
            "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0
        });
        let positions: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let indices = [0u16, 1, 2].map(u16::to_le_bytes).concat();
        let mut binary = Vec::new();
        for data in [&positions, &indices, &color, &normal, &fallback, &emissive] {
            append_view(&mut document, &mut binary, data, None).unwrap();
        }
        document["buffers"] = json!([{"byteLength": binary.len()}]);
        write_glb(&document, Some(&binary), &[]).unwrap()
    }

    fn optimize(bytes: &[u8], options: TextureOptions) -> Option<(GlbFile, TextureReport)> {
        let (output, report) = optimize_textures_glb(bytes, options, || Ok(())).unwrap()?;
        super::super::inspect_asset("result.glb", &output).unwrap();
        assert_eq!(report.output_bytes, output.len() as u64);
        Some((GlbFile::parse(&output).unwrap(), report))
    }

    fn image_bytes(glb: &GlbFile, image: usize) -> &[u8] {
        let view = glb.document["images"][image]["bufferView"]
            .as_u64()
            .unwrap() as usize;
        let binary = glb.binary.as_ref().unwrap();
        &binary[buffer_view_range(&glb.document, view, binary.len()).unwrap()]
    }

    #[test]
    fn textures_are_shrunk_converted_and_repacked_without_touching_geometry() {
        let source = textured_glb(64);
        let (glb, report) = optimize(
            &source,
            TextureOptions {
                max_size: 32,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((report.textures, report.changed_textures), (3, 3));
        // The PNG fallback of the WebP texture is gone, along with its data.
        assert_eq!(array(&glb.document, "images").len(), 3);
        assert_eq!(array(&glb.document, "bufferViews").len(), 5);
        for (index, texture) in array(&glb.document, "textures").iter().enumerate() {
            assert!(texture.get("source").is_none());
            assert_eq!(texture["extensions"][WEBP_EXTENSION]["source"], index);
            assert_eq!(dimensions(image_bytes(&glb, index)).unwrap(), (32, 32));
        }
        assert_eq!(glb.document["extensionsRequired"], json!([WEBP_EXTENSION]));
        let before = GlbFile::parse(&source).unwrap();
        assert_eq!(
            glb.binary.as_ref().unwrap()[..42],
            before.binary.as_ref().unwrap()[..42]
        );
        // Nothing is left to do, so no identical version is offered.
        let again = glb.write().unwrap();
        assert!(
            optimize(
                &again,
                TextureOptions {
                    max_size: 32,
                    ..Default::default()
                }
            )
            .is_none()
        );
    }

    #[test]
    fn original_format_only_shrinks_and_keeps_core_gltf() {
        let options = TextureOptions {
            max_size: 16,
            format: TextureFormat::Original,
            quality: 85,
        };
        let (glb, report) = optimize(&textured_glb(64), options).unwrap();
        assert_eq!(glb.document["images"][0]["mimeType"], "image/png");
        assert_eq!(glb.document["textures"][0]["source"], 0);
        // The third texture was WebP and stays so.
        assert_eq!(glb.document["images"][2]["mimeType"], "image/webp");
        assert!(report.estimated_gpu_bytes_after < report.estimated_gpu_bytes_before);
    }

    #[test]
    fn several_sizes_from_one_decode_equal_separate_conversions() {
        let source = textured_glb(64);
        // Limits above the image, repeated ones and any order are allowed.
        let sizes = [4096, 32, 64, 16, 32];
        for format in [
            TextureFormat::Original,
            TextureFormat::Webp,
            TextureFormat::Ktx2,
        ] {
            let options = TextureOptions {
                format,
                ..Default::default()
            };
            let textures = ConvertedTextures::new(&source, options, &sizes, || Ok(())).unwrap();
            for (index, max_size) in sizes.into_iter().enumerate() {
                let shared = textures.apply(&source, index).unwrap();
                let separate = optimize_textures_glb(
                    &source,
                    TextureOptions {
                        max_size,
                        ..options
                    },
                    || Ok(()),
                )
                .unwrap();
                let report = |result: &Option<(Vec<u8>, TextureReport)>| {
                    result
                        .as_ref()
                        .map(|(bytes, report)| (bytes.clone(), json!(report)))
                };
                assert_eq!(report(&shared), report(&separate), "{format:?} {max_size}");
            }
        }
        let cancelled = ConvertedTextures::new(&source, TextureOptions::default(), &sizes, || {
            Err(CoreError::Cancelled)
        });
        assert!(matches!(cancelled, Err(CoreError::Cancelled)));
    }

    #[test]
    fn averaging_follows_what_a_texture_stores() {
        let two = |left: [u8; 4], right: [u8; 4], role| {
            let source = Pixels {
                width: 2,
                height: 1,
                rgba: [left, right].concat(),
            };
            <[u8; 4]>::try_from(resize(&source, 1, 1, role).rgba).unwrap()
        };
        let (black, white) = ([0, 0, 0, 255], [255, 255, 255, 255]);
        assert_eq!(two(black, white, Role::Color), [188, 188, 188, 255]);
        assert_eq!(two(black, white, Role::Data), [128, 128, 128, 255]);
        // A hidden pixel does not darken its neighbor.
        assert_eq!(
            two([0, 0, 0, 0], [200, 100, 50, 255], Role::Color),
            [200, 100, 50, 128]
        );
        // Two slopes average to a direction of full length.
        let normal = two([255, 128, 128, 255], [128, 255, 128, 255], Role::Normal);
        let length: f32 = normal[..3]
            .iter()
            .map(|value| (f32::from(*value) / 127.5 - 1.0).powi(2))
            .sum();
        assert!((length - 1.0).abs() < 0.02, "{normal:?}");
    }

    #[test]
    fn sizes_keep_their_proportions_and_whole_blocks() {
        assert_eq!(fit((4096, 1024), 2048), (2048, 512));
        assert_eq!(fit((100, 3000), 1000), (33, 1000));
        assert_eq!(fit((3000, 1), 16), (16, 1));
        assert_eq!(fit((64, 64), 2048), (64, 64));
        assert_eq!([1, 5, 6, 33, 1000].map(whole_blocks), [4, 4, 8, 32, 1000]);
    }

    #[test]
    fn ktx2_textures_describe_their_blocks_and_mip_levels() {
        let options = TextureOptions {
            format: TextureFormat::Ktx2,
            ..Default::default()
        };
        let (glb, report) = optimize(&textured_glb(64), options).unwrap();
        assert_eq!(report.changed_textures, 3);
        assert_eq!(
            glb.document["extensionsRequired"],
            json!([BASISU_EXTENSION])
        );
        for (image, model, supercompression) in [(0, 163, 1), (1, 166, 0)] {
            let file = image_bytes(&glb, image);
            assert!(ktx2::is_ktx2(file));
            let word = |offset: usize| {
                u32::from_le_bytes(file[offset..offset + 4].try_into().unwrap()) as usize
            };
            assert_eq!((word(20), word(24)), (64, 64));
            assert_eq!(word(40), 7, "64 to 1 texels");
            assert_eq!(word(44), supercompression);
            assert_eq!(file[word(48) + 12], model);
            // The largest level is listed first and stored last.
            assert_eq!(word(80) + word(88), file.len());
        }
        // A converted texture is not converted again, and Blender cannot read it.
        let bytes = glb.write().unwrap();
        assert!(optimize(&bytes, options).is_none());
        assert!(matches!(
            crate::prepare_blender_glb(bytes),
            Err(CoreError::OperationUnavailable(message)) if message.contains("KTX2")
        ));
    }

    #[test]
    fn unusable_textures_and_options_are_refused() {
        let mut glb = GlbFile::parse(&textured_glb(16)).unwrap();
        for options in [
            TextureOptions {
                max_size: 8,
                ..Default::default()
            },
            TextureOptions {
                quality: 0,
                ..Default::default()
            },
        ] {
            assert!(options.validate().is_err());
        }
        glb.document["images"][0] = json!({"uri": "color.png"});
        let external = glb.write().unwrap();
        assert!(optimize_textures_glb(&external, TextureOptions::default(), || Ok(())).is_err());
    }
}
