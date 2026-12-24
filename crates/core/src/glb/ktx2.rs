//! Encode textures as KTX2 with Basis Universal, for `KHR_texture_basisu`.
//!
//! The encoder writes its own `.basis` container. KTX2 holds the same compressed
//! data behind different headers, so [`from_basis`] only moves it over.

use super::textures::{Pixels, Role};
use crate::{CoreError, parallel};
use basis_universal::{
    BasisTextureFormat, ColorSpace, Compressor, CompressorParams, ETC1S_QUALITY_MAX,
    UASTC_QUALITY_DEFAULT,
};

const IDENTIFIER: [u8; 12] = [
    0xab, b'K', b'T', b'X', b' ', b'2', b'0', 0xbb, b'\r', b'\n', 0x1a, b'\n',
];
/// Both block formats encode 4 × 4 texels, and glTF requires whole blocks.
pub(super) const BLOCK: u32 = 4;
const MAX_ENCODER_THREADS: usize = 4;

/// The encoder splits its codebooks among its threads, so their number changes the
/// output. Convert fewer images at once instead of giving each fewer threads.
pub(super) fn encoder_threads() -> usize {
    parallel::available_threads().min(MAX_ENCODER_THREADS)
}

pub(super) fn is_ktx2(bytes: &[u8]) -> bool {
    bytes.starts_with(&IDENTIFIER)
}

/// Colors and packed data use the small ETC1S format. Its blocks are too coarse
/// for directions, so normal maps use UASTC.
pub(super) fn encode(pixels: &Pixels, role: Role, quality: u8) -> Result<Vec<u8>, CoreError> {
    if !pixels.width.is_multiple_of(BLOCK) || !pixels.height.is_multiple_of(BLOCK) {
        return Err(invalid("the image is not a whole number of blocks"));
    }
    let mut params = CompressorParams::new();
    params
        .source_image_mut(0)
        .init(&pixels.rgba, pixels.width, pixels.height, 4);
    params.set_color_space(match role {
        Role::Color => ColorSpace::Srgb,
        Role::Normal | Role::Data => ColorSpace::Linear,
    });
    if role == Role::Normal {
        params.set_basis_format(BasisTextureFormat::UASTC4x4);
        params.set_uastc_quality_level(UASTC_QUALITY_DEFAULT);
    } else {
        params.set_basis_format(BasisTextureFormat::ETC1S);
        params.set_etc1s_quality_level(
            (u32::from(quality) * ETC1S_QUALITY_MAX / 100).clamp(1, ETC1S_QUALITY_MAX),
        );
    }
    params.set_generate_mipmaps(true);
    let mut compressor = Compressor::new(encoder_threads() as u32);
    // SAFETY: the image holds `width * height` RGBA pixels, checked by `Pixels`,
    // and every parameter comes from the encoder's own range.
    let encoded = unsafe {
        if !compressor.init(&params) {
            return Err(invalid("the encoder rejected the image"));
        }
        compressor.process()
    };
    encoded.map_err(|error| invalid(&format!("{error:?}")))?;
    from_basis(compressor.basis_file(), role == Role::Color)
}

fn invalid(reason: &str) -> CoreError {
    CoreError::OperationUnavailable(format!("Could not encode a KTX2 texture: {reason}."))
}

/// Little-endian fields of the `.basis` container, read at fixed offsets.
struct Basis<'a>(&'a [u8]);

impl<'a> Basis<'a> {
    fn number(&self, offset: usize, size: usize) -> Result<usize, CoreError> {
        let mut value = [0; 4];
        value[..size].copy_from_slice(self.slice(offset, size)?);
        Ok(u32::from_le_bytes(value) as usize)
    }

    fn slice(&self, offset: usize, length: usize) -> Result<&'a [u8], CoreError> {
        offset
            .checked_add(length)
            .and_then(|end| self.0.get(offset..end))
            .ok_or_else(|| invalid("the encoder returned a truncated file"))
    }
}

struct Level<'a> {
    width: u32,
    height: u32,
    color: &'a [u8],
    /// ETC1S stores alpha as a second image.
    alpha: &'a [u8],
}

fn from_basis(basis: &[u8], srgb: bool) -> Result<Vec<u8>, CoreError> {
    const SLICE_BYTES: usize = 23;
    const HAS_ALPHA_SLICES: usize = 4;
    let basis = Basis(basis);
    if basis.slice(0, 2)? != b"sB" {
        return Err(invalid("the encoder returned an unknown file"));
    }
    let slice_count = basis.number(14, 3)?;
    let uastc = basis.number(20, 1)? == 1;
    let has_alpha = basis.number(21, 2)? & HAS_ALPHA_SLICES != 0;
    let slices_offset = basis.number(65, 4)?;
    let mut levels: Vec<Level<'_>> = Vec::new();
    for index in 0..slice_count {
        let slice = slices_offset + index * SLICE_BYTES;
        let level = basis.number(slice + 3, 1)?;
        let data = basis.slice(basis.number(slice + 13, 4)?, basis.number(slice + 17, 4)?)?;
        if level == levels.len() {
            levels.push(Level {
                width: basis.number(slice + 5, 2)? as u32,
                height: basis.number(slice + 7, 2)? as u32,
                color: data,
                alpha: &[],
            });
        } else if level + 1 == levels.len() && !uastc {
            levels[level].alpha = data;
        } else {
            return Err(invalid("the encoder returned mip levels out of order"));
        }
    }
    let base = levels
        .first()
        .ok_or_else(|| invalid("the encoder returned no image"))?;

    let mut file = Vec::new();
    let mut put = |value: u32| file.extend_from_slice(&value.to_le_bytes());
    // The Vulkan format is undefined for data that is transcoded before use.
    for value in [0, 1, base.width, base.height, 0, 0, 1, levels.len() as u32] {
        put(value);
    }
    let supercompression = u32::from(!uastc);
    put(supercompression);

    let descriptor = data_format_descriptor(uastc, has_alpha, srgb);
    let writer = b"KTXwriter\0MeshHarbor\0";
    let mut key_values = (writer.len() as u32).to_le_bytes().to_vec();
    key_values.extend_from_slice(writer);
    key_values.resize(key_values.len().next_multiple_of(4), 0);

    let mut global = Vec::new();
    if !uastc {
        let codebook = |count, offset, size| -> Result<_, CoreError> {
            Ok((
                basis.number(count, 2)? as u16,
                basis.slice(basis.number(offset, 4)?, basis.number(size, 3)?)?,
            ))
        };
        let (endpoint_count, endpoints) = codebook(39, 41, 45)?;
        let (selector_count, selectors) = codebook(48, 50, 54)?;
        let tables = basis.slice(basis.number(57, 4)?, basis.number(61, 4)?)?;
        global.extend_from_slice(&endpoint_count.to_le_bytes());
        global.extend_from_slice(&selector_count.to_le_bytes());
        for length in [endpoints.len(), selectors.len(), tables.len(), 0] {
            global.extend_from_slice(&(length as u32).to_le_bytes());
        }
        for level in &levels {
            let color = level.color.len() as u32;
            let alpha = level.alpha.len() as u32;
            let alpha_offset = if alpha == 0 { 0 } else { color };
            for value in [0, 0, color, alpha_offset, alpha] {
                global.extend_from_slice(&value.to_le_bytes());
            }
        }
        for part in [endpoints, selectors, tables] {
            global.extend_from_slice(part);
        }
    }

    let descriptor_offset = 80 + levels.len() * 24;
    let key_values_offset = descriptor_offset + descriptor.len();
    let mut end = key_values_offset + key_values.len();
    let mut index = Vec::new();
    for value in [
        descriptor_offset,
        descriptor.len(),
        key_values_offset,
        key_values.len(),
    ] {
        index.extend_from_slice(&(value as u32).to_le_bytes());
    }
    let global_offset = if global.is_empty() {
        0
    } else {
        end = end.next_multiple_of(8) + global.len();
        end - global.len()
    };
    index.extend_from_slice(&(global_offset as u64).to_le_bytes());
    index.extend_from_slice(&(global.len() as u64).to_le_bytes());
    // Levels are stored from the smallest up, but listed from the largest down.
    let alignment = if uastc { 16 } else { 1 };
    let mut offsets = vec![0; levels.len()];
    for (offset, level) in offsets.iter_mut().zip(&levels).rev() {
        end = end.next_multiple_of(alignment);
        *offset = end;
        end += level.color.len() + level.alpha.len();
    }
    for (offset, level) in offsets.iter().zip(&levels) {
        let length = level.color.len() + level.alpha.len();
        let uncompressed = if uastc { length } else { 0 };
        for value in [*offset, length, uncompressed] {
            index.extend_from_slice(&(value as u64).to_le_bytes());
        }
    }

    let mut output = Vec::with_capacity(end);
    output.extend_from_slice(&IDENTIFIER);
    output.extend_from_slice(&file);
    output.extend_from_slice(&index);
    output.extend_from_slice(&descriptor);
    output.extend_from_slice(&key_values);
    if !global.is_empty() {
        output.resize(global_offset, 0);
        output.extend_from_slice(&global);
    }
    for (offset, level) in offsets.iter().zip(&levels).rev() {
        output.resize(*offset, 0);
        output.extend_from_slice(level.color);
        output.extend_from_slice(level.alpha);
    }
    Ok(output)
}

/// The Khronos basic data format descriptor of a Basis Universal texture.
fn data_format_descriptor(uastc: bool, has_alpha: bool, srgb: bool) -> Vec<u8> {
    const ETC1S: u32 = 163;
    const UASTC: u32 = 166;
    const BT709: u32 = 1;
    let (model, plane_bytes) = if uastc { (UASTC, 16) } else { (ETC1S, 0) };
    // Bit offset, last bit and channel. An opaque UASTC block is RGB (0).
    let samples: &[(u32, u32, u32)] = match (uastc, has_alpha) {
        (true, true) => &[(0, 127, 3)],
        (true, false) => &[(0, 127, 0)],
        (false, true) => &[(0, 63, 0), (64, 63, 15)],
        (false, false) => &[(0, 63, 0)],
    };
    let block_bytes = 24 + 16 * samples.len() as u32;
    let transfer = if srgb { 2 } else { 1 };
    let mut words = vec![
        block_bytes + 4,
        0,
        2 | block_bytes << 16,
        model | BT709 << 8 | transfer << 16,
        (BLOCK - 1) | (BLOCK - 1) << 8,
        plane_bytes,
        0,
    ];
    for (offset, last_bit, channel) in samples {
        words.extend([offset | last_bit << 16 | channel << 24, 0, 0, u32::MAX]);
    }
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}
