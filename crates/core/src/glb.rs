use meshopt::{SimplifyOptions, SimplifyVertex, VertexDataAdapter};

mod blender;
mod generated;
mod indices;
mod mlx;
pub use blender::{export_embedded_gltf, prepare_blender_glb};
pub(crate) use generated::validate_generated_glb;
use indices::{append_index_accessor, read_primitive_indices};
pub(crate) use mlx::compact_mlx_output;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::{
    AssetKind, CoreError, RetopologyOptions, RetopologyReport, remesh_triangles_in_worker,
};

const GLB_MAGIC: &[u8; 4] = b"glTF";
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const JSON_CHUNK: u32 = 0x4e4f_534a;
const BIN_CHUNK: u32 = 0x004e_4942;

/// Maximum total byte size accepted for any imported asset.
pub const MAX_ASSET_BYTES: usize = 512 * 1024 * 1024;
/// Maximum container size accepted for PNG and JPEG inputs.
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum pixel dimensions accepted for PNG and JPEG headers.
pub const MAX_IMAGE_PIXELS: u64 = 16_000_000;

const fn make_png_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut index = 0usize;
    while index < table.len() {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 1 {
                (value >> 1) ^ 0xedb8_8320
            } else {
                value >> 1
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

const PNG_CRC_TABLE: [u32; 256] = make_png_crc_table();

fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for byte in bytes {
        let index = ((crc ^ u32::from(*byte)) & 0xff) as usize;
        crc = PNG_CRC_TABLE[index] ^ (crc >> 8);
    }
    !crc
}

fn validate_asset_size(size: usize) -> Result<(), CoreError> {
    if size > MAX_ASSET_BYTES {
        return Err(CoreError::InvalidInput(format!(
            "Asset exceeds the {} MiB input limit.",
            MAX_ASSET_BYTES / (1024 * 1024)
        )));
    }
    Ok(())
}

fn validate_image_size(size: usize) -> Result<(), CoreError> {
    if size > MAX_IMAGE_BYTES {
        return Err(CoreError::InvalidInput(format!(
            "PNG and JPEG inputs must not exceed {} MiB.",
            MAX_IMAGE_BYTES / (1024 * 1024)
        )));
    }
    Ok(())
}

fn validate_image_dimensions(width: u32, height: u32, max_pixels: u64) -> Result<(), CoreError> {
    if width == 0 || height == 0 {
        return Err(CoreError::InvalidInput(
            "Image dimensions must be greater than zero.".into(),
        ));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| CoreError::InvalidInput("Image dimensions are too large.".into()))?;
    if pixels > max_pixels {
        return Err(CoreError::InvalidInput(format!(
            "Images must not exceed {} megapixels.",
            max_pixels / 1_000_000
        )));
    }
    Ok(())
}

fn validate_png(bytes: &[u8], max_pixels: u64) -> Result<(), CoreError> {
    if !bytes.starts_with(PNG_SIGNATURE) {
        return Err(CoreError::InvalidInput("PNG signature is invalid.".into()));
    }

    let mut offset = PNG_SIGNATURE.len();
    let mut dimensions = None;
    let mut palette_seen = false;
    let mut image_data_seen = false;
    let mut image_data_ended = false;
    let mut image_data_bytes = 0usize;

    while offset < bytes.len() {
        let header_end = offset
            .checked_add(8)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| CoreError::InvalidInput("PNG chunk header is truncated.".into()))?;
        let chunk_length = usize::try_from(u32::from_be_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .expect("four-byte slice"),
        ))
        .map_err(|_| CoreError::InvalidInput("PNG chunk length is not representable.".into()))?;
        let chunk_data_end = header_end
            .checked_add(chunk_length)
            .filter(|end| {
                end.checked_add(4)
                    .is_some_and(|crc_end| crc_end <= bytes.len())
            })
            .ok_or_else(|| CoreError::InvalidInput("PNG chunk exceeds file bounds.".into()))?;
        let chunk_end = chunk_data_end + 4;
        let chunk_type = &bytes[offset + 4..header_end];
        if !chunk_type.iter().all(u8::is_ascii_alphabetic) || chunk_type[2].is_ascii_lowercase() {
            return Err(CoreError::InvalidInput("PNG chunk type is invalid.".into()));
        }
        let expected_crc = u32::from_be_bytes(
            bytes[chunk_data_end..chunk_end]
                .try_into()
                .expect("four-byte CRC"),
        );
        if png_crc32(&bytes[offset + 4..chunk_data_end]) != expected_crc {
            return Err(CoreError::InvalidInput(
                "PNG chunk checksum is invalid.".into(),
            ));
        }
        let chunk_data = &bytes[header_end..chunk_data_end];

        if dimensions.is_none() {
            if chunk_type != b"IHDR" || chunk_data.len() != 13 {
                return Err(CoreError::InvalidInput(
                    "PNG must begin with a 13-byte IHDR chunk.".into(),
                ));
            }
            let width = u32::from_be_bytes(chunk_data[0..4].try_into().expect("four-byte width"));
            let height = u32::from_be_bytes(chunk_data[4..8].try_into().expect("four-byte height"));
            let bit_depth = chunk_data[8];
            let color_type = chunk_data[9];
            let valid_depth = match color_type {
                0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                2 => matches!(bit_depth, 8 | 16),
                3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                4 | 6 => matches!(bit_depth, 8 | 16),
                _ => false,
            };
            if !valid_depth || chunk_data[10] != 0 || chunk_data[11] != 0 || chunk_data[12] > 1 {
                return Err(CoreError::InvalidInput(
                    "PNG IHDR fields are invalid.".into(),
                ));
            }
            validate_image_dimensions(width, height, max_pixels)?;
            dimensions = Some((width, height, bit_depth, color_type));
        } else if chunk_type == b"IHDR" {
            return Err(CoreError::InvalidInput(
                "PNG contains duplicate IHDR chunks.".into(),
            ));
        }

        if image_data_seen && chunk_type != b"IDAT" {
            image_data_ended = true;
        }
        match chunk_type {
            b"IHDR" => {}
            b"PLTE" => {
                let (_, _, bit_depth, color_type) = dimensions.expect("IHDR validated");
                if palette_seen
                    || image_data_seen
                    || matches!(color_type, 0 | 4)
                    || !(3..=768).contains(&chunk_data.len())
                    || !chunk_data.len().is_multiple_of(3)
                    || (color_type == 3 && chunk_data.len() / 3 > (1usize << bit_depth))
                {
                    return Err(CoreError::InvalidInput("PNG PLTE chunk is invalid.".into()));
                }
                palette_seen = true;
            }
            b"IDAT" => {
                let (_, _, _, color_type) = dimensions.expect("IHDR validated");
                if image_data_ended || (color_type == 3 && !palette_seen) {
                    return Err(CoreError::InvalidInput(
                        "PNG IDAT ordering is invalid.".into(),
                    ));
                }
                image_data_seen = true;
                image_data_bytes =
                    image_data_bytes
                        .checked_add(chunk_data.len())
                        .ok_or_else(|| {
                            CoreError::InvalidInput("PNG image data is too large.".into())
                        })?;
            }
            b"IEND" => {
                let (_, _, _, color_type) = dimensions.expect("IHDR validated");
                if !chunk_data.is_empty()
                    || !image_data_seen
                    || image_data_bytes == 0
                    || (color_type == 3 && !palette_seen)
                    || chunk_end != bytes.len()
                {
                    return Err(CoreError::InvalidInput(
                        "PNG IEND or image data is invalid.".into(),
                    ));
                }
                return Ok(());
            }
            _ if chunk_type[0].is_ascii_uppercase() => {
                return Err(CoreError::InvalidInput(
                    "PNG contains an unsupported critical chunk.".into(),
                ));
            }
            _ => {}
        }
        offset = chunk_end;
    }

    Err(CoreError::InvalidInput(
        "PNG is truncated before its IEND chunk.".into(),
    ))
}

fn is_jpeg_sof(marker: u8) -> bool {
    matches!(
        marker,
        0xc0 | 0xc1 | 0xc2 | 0xc3 | 0xc5 | 0xc6 | 0xc7 | 0xc9 | 0xca | 0xcb | 0xcd | 0xce | 0xcf
    )
}

fn jpeg_sof_details(data: &[u8], max_pixels: u64) -> Result<(u32, u32, Vec<u8>), CoreError> {
    if data.len() < 6 || data[0] == 0 || data[0] > 16 {
        return Err(CoreError::InvalidInput(
            "JPEG frame header is invalid.".into(),
        ));
    }
    let height = u32::from(u16::from_be_bytes([data[1], data[2]]));
    let width = u32::from(u16::from_be_bytes([data[3], data[4]]));
    let component_count = usize::from(data[5]);
    if component_count == 0 || component_count > 4 || data.len() != 6 + component_count * 3 {
        return Err(CoreError::InvalidInput(
            "JPEG frame header is invalid.".into(),
        ));
    }
    validate_image_dimensions(width, height, max_pixels)?;
    let mut component_ids = Vec::with_capacity(component_count);
    for component in data[6..].chunks_exact(3) {
        if component_ids.contains(&component[0]) {
            return Err(CoreError::InvalidInput(
                "JPEG frame contains duplicate components.".into(),
            ));
        }
        component_ids.push(component[0]);
    }
    Ok((width, height, component_ids))
}

fn validate_jpeg(bytes: &[u8], max_pixels: u64) -> Result<(), CoreError> {
    if bytes.get(..2) != Some(&[0xff, 0xd8][..]) {
        return Err(CoreError::InvalidInput("JPEG signature is invalid.".into()));
    }

    let mut offset = 2usize;
    let mut frame_components: Option<Vec<u8>> = None;
    let mut scan_seen = false;
    loop {
        if offset >= bytes.len() || bytes[offset] != 0xff {
            return Err(CoreError::InvalidInput(
                "JPEG marker stream is truncated or invalid.".into(),
            ));
        }
        offset += 1;
        while offset < bytes.len() && bytes[offset] == 0xff {
            offset += 1;
        }
        let marker = *bytes
            .get(offset)
            .ok_or_else(|| CoreError::InvalidInput("JPEG marker is truncated.".into()))?;
        offset += 1;

        match marker {
            0xd9 if frame_components.is_some() && scan_seen => {
                if offset == bytes.len() {
                    return Ok(());
                }
                return Err(CoreError::InvalidInput(
                    "JPEG contains trailing data after EOI.".into(),
                ));
            }
            0xd9 => {
                return Err(CoreError::InvalidInput(
                    "JPEG ends before a complete image scan.".into(),
                ));
            }
            0xd8 => {
                return Err(CoreError::InvalidInput(
                    "JPEG contains an unexpected start marker.".into(),
                ));
            }
            0x00 | 0xd0..=0xd7 => {
                return Err(CoreError::InvalidInput("JPEG marker is invalid.".into()));
            }
            0x01 => continue,
            _ => {}
        }

        let length_end = offset
            .checked_add(2)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| CoreError::InvalidInput("JPEG segment length is truncated.".into()))?;
        let segment_length = usize::from(u16::from_be_bytes(
            bytes[offset..length_end].try_into().expect("length"),
        ));
        if segment_length < 2 {
            return Err(CoreError::InvalidInput(
                "JPEG segment length is invalid.".into(),
            ));
        }
        let segment_end = offset
            .checked_add(segment_length)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| CoreError::InvalidInput("JPEG segment exceeds file bounds.".into()))?;
        let segment_data = &bytes[length_end..segment_end];

        if is_jpeg_sof(marker) {
            if frame_components.is_some() {
                return Err(CoreError::InvalidInput(
                    "JPEG contains duplicate frame headers.".into(),
                ));
            }
            frame_components = Some(jpeg_sof_details(segment_data, max_pixels)?.2);
        }

        if marker == 0xda {
            let components = frame_components.as_ref().ok_or_else(|| {
                CoreError::InvalidInput("JPEG scan appears before its frame header.".into())
            })?;
            let scan_components = segment_data.first().copied().map(usize::from).unwrap_or(0);
            if scan_components == 0
                || scan_components > components.len()
                || segment_data.len() != 4 + scan_components * 2
            {
                return Err(CoreError::InvalidInput(
                    "JPEG scan header is invalid.".into(),
                ));
            }
            let mut selected_components = Vec::with_capacity(scan_components);
            for component in segment_data[1..1 + scan_components * 2].chunks_exact(2) {
                if !components.contains(&component[0])
                    || selected_components.contains(&component[0])
                {
                    return Err(CoreError::InvalidInput(
                        "JPEG scan component list is invalid.".into(),
                    ));
                }
                selected_components.push(component[0]);
            }
            scan_seen = true;
            offset = segment_end;
            let mut scan_data_bytes = 0usize;
            loop {
                let next_marker_offset = bytes[offset..]
                    .iter()
                    .position(|byte| *byte == 0xff)
                    .map(|relative| offset + relative)
                    .ok_or_else(|| {
                        CoreError::InvalidInput("JPEG scan is truncated before EOI.".into())
                    })?;
                scan_data_bytes = scan_data_bytes
                    .checked_add(next_marker_offset - offset)
                    .ok_or_else(|| CoreError::InvalidInput("JPEG scan is too large.".into()))?;
                let mut marker_offset = next_marker_offset + 1;
                while marker_offset < bytes.len() && bytes[marker_offset] == 0xff {
                    marker_offset += 1;
                }
                let scan_marker = *bytes.get(marker_offset).ok_or_else(|| {
                    CoreError::InvalidInput("JPEG scan marker is truncated.".into())
                })?;
                match scan_marker {
                    0x00 => {
                        scan_data_bytes = scan_data_bytes.saturating_add(1);
                        offset = marker_offset + 1;
                    }
                    0xd0..=0xd7 => {
                        offset = marker_offset + 1;
                    }
                    0xd9 if scan_data_bytes > 0 => {
                        if marker_offset + 1 == bytes.len() {
                            return Ok(());
                        }
                        return Err(CoreError::InvalidInput(
                            "JPEG contains trailing data after EOI.".into(),
                        ));
                    }
                    0xd9 => {
                        return Err(CoreError::InvalidInput(
                            "JPEG scan contains no image data.".into(),
                        ));
                    }
                    _ if scan_data_bytes > 0 => {
                        offset = next_marker_offset;
                        break;
                    }
                    _ => {
                        return Err(CoreError::InvalidInput(
                            "JPEG scan contains no image data.".into(),
                        ));
                    }
                }
            }
        } else {
            offset = segment_end;
        }
    }
}

#[derive(Debug, Clone)]
pub struct AssetDescriptor {
    pub kind: AssetKind,
    pub mime_type: &'static str,
    pub metadata: Value,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SimplificationReport {
    pub triangles_before: u64,
    pub triangles_after: u64,
    pub target_triangles: u64,
    pub geometric_error: f32,
    pub optimized_primitives: u64,
    pub preserved: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MeshCleanupReport {
    pub triangles_before: u64,
    pub triangles_after: u64,
    pub repeated_index_triangles_removed: u64,
    pub zero_area_triangles_removed: u64,
    pub duplicate_triangles_removed: u64,
    #[serde(default)]
    pub simplified_triangles_removed: u64,
    pub modified_primitives: u64,
    pub preserved: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RenderOptimizationReport {
    pub triangles: u64,
    pub processed_primitives: u64,
    pub reordered_primitives: u64,
    pub skipped_translucent_primitives: u64,
    pub vertex_cache_size: usize,
    pub vertex_cache_misses_before: u64,
    pub vertex_cache_misses_after: u64,
    pub overdraw_threshold: f32,
    pub preserved: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CompressionReport {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub compressed_buffer_views: u64,
    pub uncompressed_buffer_views: u64,
    pub bytes_saved: u64,
    pub extension: String,
    pub extension_required: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug)]
struct GlbFile {
    document: Value,
    binary: Option<Vec<u8>>,
    other_chunks: Vec<(u32, Vec<u8>)>,
}

impl GlbFile {
    fn has_external_resources(&self) -> bool {
        array(&self.document, "buffers")
            .iter()
            .chain(array(&self.document, "images"))
            .filter_map(|resource| resource.get("uri"))
            .any(|uri| !uri.as_str().is_some_and(|s| s.starts_with("data:")))
    }

    fn parse(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() < 20 || bytes.get(..4) != Some(GLB_MAGIC.as_slice()) {
            return Err(CoreError::InvalidInput(
                "GLB header is missing or truncated.".into(),
            ));
        }
        let version = read_u32(bytes, 4)?;
        let declared_length = usize::try_from(read_u32(bytes, 8)?)
            .map_err(|_| CoreError::InvalidInput("GLB length is not representable.".into()))?;
        if version != 2 || declared_length != bytes.len() {
            return Err(CoreError::InvalidInput(
                "Only complete glTF binary version 2 files are supported.".into(),
            ));
        }

        let mut cursor = 12usize;
        let mut document = None;
        let mut binary = None;
        let mut other_chunks = Vec::new();
        let mut chunk_index = 0usize;
        while cursor < bytes.len() {
            let header_end = cursor
                .checked_add(8)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| CoreError::InvalidInput("GLB chunk header is truncated.".into()))?;
            let chunk_length = usize::try_from(read_u32(bytes, cursor)?).map_err(|_| {
                CoreError::InvalidInput("GLB chunk length is not representable.".into())
            })?;
            let chunk_type = read_u32(bytes, cursor + 4)?;
            if chunk_length % 4 != 0 {
                return Err(CoreError::InvalidInput(
                    "GLB chunk length must be 4-byte aligned.".into(),
                ));
            }
            let chunk_start = header_end;
            let chunk_end = chunk_start
                .checked_add(chunk_length)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| CoreError::InvalidInput("GLB chunk exceeds file bounds.".into()))?;
            let chunk = &bytes[chunk_start..chunk_end];
            if chunk_index == 0 && chunk_type != JSON_CHUNK {
                return Err(CoreError::InvalidInput(
                    "GLB must begin with a JSON chunk.".into(),
                ));
            }
            match chunk_type {
                JSON_CHUNK if document.is_none() && chunk_index == 0 => {
                    document = Some(serde_json::from_slice(chunk).map_err(|_| {
                        CoreError::InvalidInput("GLB JSON chunk is invalid.".into())
                    })?);
                }
                JSON_CHUNK => {
                    return Err(CoreError::InvalidInput(
                        "GLB contains more than one JSON chunk.".into(),
                    ));
                }
                BIN_CHUNK if binary.is_none() => binary = Some(chunk.to_vec()),
                BIN_CHUNK => {
                    return Err(CoreError::InvalidInput(
                        "GLB contains more than one BIN chunk.".into(),
                    ));
                }
                unknown => other_chunks.push((unknown, chunk.to_vec())),
            }
            cursor = chunk_end;
            chunk_index += 1;
        }
        let document =
            document.ok_or_else(|| CoreError::InvalidInput("GLB JSON chunk is missing.".into()))?;
        Ok(Self {
            document,
            binary,
            other_chunks,
        })
    }

    fn write(&self) -> Result<Vec<u8>, CoreError> {
        let mut chunks: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut json_bytes = serde_json::to_vec(&self.document)?;
        pad_vec(&mut json_bytes, b' ');
        chunks.push((JSON_CHUNK, json_bytes));
        if let Some(binary) = &self.binary {
            let mut binary_bytes = binary.clone();
            pad_vec(&mut binary_bytes, 0);
            chunks.push((BIN_CHUNK, binary_bytes));
        }
        chunks.extend(self.other_chunks.iter().cloned());

        let total = chunks
            .iter()
            .try_fold(12usize, |sum, (_, chunk)| {
                sum.checked_add(8)?.checked_add(chunk.len())
            })
            .ok_or_else(|| {
                CoreError::InvalidInput("Output GLB would exceed supported file size.".into())
            })?;
        let total_u32 = u32::try_from(total).map_err(|_| {
            CoreError::InvalidInput("Output GLB exceeds the 4 GiB format limit.".into())
        })?;
        let mut output = Vec::with_capacity(total);
        output.extend_from_slice(GLB_MAGIC);
        output.extend_from_slice(&2u32.to_le_bytes());
        output.extend_from_slice(&total_u32.to_le_bytes());
        for (kind, chunk) in chunks {
            let length = u32::try_from(chunk.len()).map_err(|_| {
                CoreError::InvalidInput("GLB chunk exceeds the 4 GiB format limit.".into())
            })?;
            output.extend_from_slice(&length.to_le_bytes());
            output.extend_from_slice(&kind.to_le_bytes());
            output.extend_from_slice(&chunk);
        }
        Ok(output)
    }
}

#[cfg(test)]
pub(crate) fn test_png_with_dimensions(width: u32, height: u32) -> Vec<u8> {
    fn append_chunk(bytes: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        bytes.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        let crc_start = bytes.len();
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(data);
        bytes.extend_from_slice(&png_crc32(&bytes[crc_start..]).to_be_bytes());
    }

    let mut bytes = PNG_SIGNATURE.to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    append_chunk(&mut bytes, b"IHDR", &ihdr);

    let idat = [
        0x78, 0x01, 0x01, 0x05, 0x00, 0xfa, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00,
        0x01,
    ];
    append_chunk(&mut bytes, b"IDAT", &idat);
    append_chunk(&mut bytes, b"IEND", &[]);
    bytes
}

pub fn inspect_asset(filename: &str, bytes: &[u8]) -> Result<AssetDescriptor, CoreError> {
    validate_asset_size(bytes.len())?;
    if bytes.starts_with(PNG_SIGNATURE) {
        validate_image_size(bytes.len())?;
        validate_png(bytes, MAX_IMAGE_PIXELS)?;
        return Ok(AssetDescriptor {
            kind: AssetKind::Image,
            mime_type: "image/png",
            metadata: json!({ "format": "png" }),
        });
    }
    if bytes.starts_with(&[0xff, 0xd8]) {
        validate_image_size(bytes.len())?;
        validate_jpeg(bytes, MAX_IMAGE_PIXELS)?;
        return Ok(AssetDescriptor {
            kind: AssetKind::Image,
            mime_type: "image/jpeg",
            metadata: json!({ "format": "jpeg" }),
        });
    }
    if bytes.get(..4) == Some(GLB_MAGIC.as_slice()) {
        return inspect_glb(bytes);
    }

    let extension = filename
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    Err(CoreError::InvalidInput(format!(
        "Unsupported or malformed asset '{}'. Accepted inputs are PNG, JPEG, and GLB.",
        if extension.is_empty() {
            "file"
        } else {
            extension.as_str()
        }
    )))
}

pub(crate) fn inspect_generated_fbx(bytes: &[u8]) -> Result<AssetDescriptor, CoreError> {
    validate_asset_size(bytes.len())?;
    let binary = bytes.len() > 27 && bytes.starts_with(b"Kaydara FBX Binary  \0\x1a\0");
    let header = &bytes[..bytes.len().min(4096)];
    let ascii = header.starts_with(b"; FBX")
        && header.windows(18).any(|part| part == b"FBXHeaderExtension");
    if !binary && !ascii {
        return Err(CoreError::InvalidInput(
            "The provider did not return a valid FBX file.".into(),
        ));
    }
    Ok(AssetDescriptor {
        kind: AssetKind::Mesh,
        mime_type: "application/vnd.autodesk.fbx",
        metadata: json!({ "format": "fbx" }),
    })
}

fn inspect_glb(bytes: &[u8]) -> Result<AssetDescriptor, CoreError> {
    describe_glb(&GlbFile::parse(bytes)?)
}

fn describe_glb(glb: &GlbFile) -> Result<AssetDescriptor, CoreError> {
    let accessors = array(&glb.document, "accessors");
    let meshes = array(&glb.document, "meshes");
    let mut primitive_count = 0u64;
    let mut has_morph_targets = false;
    let mut triangles = 0u64;
    for mesh in meshes {
        for primitive in array(mesh, "primitives") {
            primitive_count += 1;
            has_morph_targets |= !array(primitive, "targets").is_empty();
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode == 4 {
                let count = primitive
                    .get("indices")
                    .and_then(Value::as_u64)
                    .and_then(|index| accessors.get(index as usize))
                    .and_then(|accessor| accessor.get("count"))
                    .and_then(Value::as_u64)
                    .or_else(|| {
                        primitive
                            .get("attributes")
                            .and_then(|attributes| attributes.get("POSITION"))
                            .and_then(Value::as_u64)
                            .and_then(|index| accessors.get(index as usize))
                            .and_then(|accessor| accessor.get("count"))
                            .and_then(Value::as_u64)
                    })
                    .unwrap_or(0);
                triangles = triangles
                    .checked_add(count / 3)
                    .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            }
        }
    }
    let mut metadata = Map::new();
    metadata.insert("format".into(), json!("glb"));
    metadata.insert("version".into(), json!(2));
    if compressed_geometry(&glb.document) {
        metadata.insert("compressed".into(), json!(true));
    }
    metadata.insert("mesh_count".into(), json!(meshes.len()));
    metadata.insert("primitive_count".into(), json!(primitive_count));
    if has_skins(&glb.document) {
        metadata.insert("has_skins".into(), json!(true));
    }
    if has_morph_targets {
        metadata.insert("has_morph_targets".into(), json!(true));
    }
    metadata.insert("triangles".into(), json!(triangles));
    metadata.insert(
        "material_count".into(),
        json!(array(&glb.document, "materials").len()),
    );
    metadata.insert(
        "has_animations".into(),
        json!(!array(&glb.document, "animations").is_empty()),
    );
    Ok(AssetDescriptor {
        kind: AssetKind::Mesh,
        mime_type: "model/gltf-binary",
        metadata: Value::Object(metadata),
    })
}

/// Compresses supported geometry bufferViews with the Khronos
/// KHR_meshopt_compression extension. The output requires consumers to support
/// that extension; uncompressed fallback geometry is intentionally not copied.
pub fn compress_mesh_glb(bytes: &[u8]) -> Result<(Vec<u8>, CompressionReport), CoreError> {
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let original_binary = glb
        .binary
        .as_ref()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, original_binary.len())?;
    let declared_original_length = array(&glb.document, "buffers")[0]
        .get("byteLength")
        .and_then(Value::as_u64)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or_else(|| {
            CoreError::InvalidInput("Embedded buffer byteLength is missing or invalid.".into())
        })?;
    if array(&glb.document, "bufferViews")
        .iter()
        .any(|view| view.get("extensions").is_some())
        || array(&glb.document, "buffers")
            .iter()
            .any(|buffer| buffer.get("extensions").is_some())
    {
        return Err(CoreError::OperationUnavailable(
            "Compression does not rewrite bufferView or buffer extensions.".into(),
        ));
    }

    let buffer_views = array(&glb.document, "bufferViews").to_vec();
    let accessors = array(&glb.document, "accessors").to_vec();
    let mut accessor_roles: HashMap<usize, u8> = HashMap::new();
    for (mesh_index, mesh) in array(&glb.document, "meshes").iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; compression currently supports indexed triangles only."
                )));
            }
            let index_accessor = primitive
                .get("indices")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    CoreError::OperationUnavailable(
                        "Compression requires indexed triangle primitives.".into(),
                    )
                })? as usize;
            mark_accessor_role(&mut accessor_roles, index_accessor, 2)?;
            let attributes = primitive
                .get("attributes")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    CoreError::InvalidInput("Triangle primitive has no attributes.".into())
                })?;
            for accessor in attributes.values() {
                let accessor_index = accessor.as_u64().ok_or_else(|| {
                    CoreError::InvalidInput("Primitive attribute accessor is invalid.".into())
                })? as usize;
                mark_accessor_role(&mut accessor_roles, accessor_index, 1)?;
            }
        }
    }

    let mut accessors_by_view = vec![Vec::<usize>::new(); buffer_views.len()];
    for (accessor_index, accessor) in accessors.iter().enumerate() {
        if let Some(view_index) = accessor.get("bufferView").and_then(Value::as_u64) {
            let view_index = view_index as usize;
            let by_view = accessors_by_view.get_mut(view_index).ok_or_else(|| {
                CoreError::InvalidInput("Accessor references a missing bufferView.".into())
            })?;
            by_view.push(accessor_index);
        }
    }
    let image_views: HashSet<usize> = array(&glb.document, "images")
        .iter()
        .filter_map(|image| image.get("bufferView").and_then(Value::as_u64))
        .map(|view| view as usize)
        .collect();
    let mut sparse_views = HashSet::new();
    for accessor in &accessors {
        if let Some(sparse) = accessor.get("sparse") {
            for sparse_view in ["indices", "values"]
                .iter()
                .copied()
                .filter_map(|key| sparse.get(key))
                .filter_map(|entry| entry.get("bufferView").and_then(Value::as_u64))
            {
                sparse_views.insert(sparse_view as usize);
            }
        }
    }

    let mut candidates = BTreeMap::<usize, MeshoptCandidate>::new();
    let mut warnings = Vec::new();
    for (view_index, view) in buffer_views.iter().enumerate() {
        if image_views.contains(&view_index)
            || sparse_views.contains(&view_index)
            || accessors_by_view[view_index].is_empty()
        {
            continue;
        }
        if accessors_by_view[view_index]
            .iter()
            .any(|accessor_index| !accessor_roles.contains_key(accessor_index))
        {
            continue;
        }
        let roles: HashSet<u8> = accessors_by_view[view_index]
            .iter()
            .filter_map(|accessor_index| accessor_roles.get(accessor_index).copied())
            .collect();
        if roles.len() != 1 {
            continue;
        }
        let (start, byte_length) =
            buffer_view_range(&glb.document, view_index, declared_original_length)?;
        let role = *roles.iter().next().expect("one accessor role");
        let candidate = if role == 1 {
            encode_attribute_buffer_view(
                view_index,
                view,
                &accessors_by_view[view_index],
                &accessors,
                start,
                byte_length,
                original_binary,
            )?
        } else {
            encode_triangle_buffer_view(
                view_index,
                view,
                &accessors_by_view[view_index],
                &accessors,
                start,
                byte_length,
                original_binary,
            )?
        };
        if let Some(candidate) = candidate {
            if candidate.encoded.len() < candidate.byte_length {
                candidates.insert(view_index, candidate);
            } else {
                warnings.push(format!(
                    "Kept bufferView {view_index} uncompressed because meshoptimizer did not reduce its size."
                ));
            }
        }
    }
    if candidates.is_empty() {
        return Err(CoreError::OperationUnavailable(
            "No supported mesh bufferView could be compressed with a net payload reduction.".into(),
        ));
    }

    let mut compressed_binary = Vec::new();
    for view_index in 0..buffer_views.len() {
        if candidates.contains_key(&view_index) {
            continue;
        }
        let (start, byte_length) =
            buffer_view_range(&glb.document, view_index, declared_original_length)?;
        while !compressed_binary.len().is_multiple_of(4) {
            compressed_binary.push(0);
        }
        let new_offset = compressed_binary.len();
        let end = start
            .checked_add(byte_length)
            .ok_or_else(|| CoreError::InvalidInput("bufferView range overflowed.".into()))?;
        compressed_binary.extend_from_slice(&original_binary[start..end]);
        glb.document["bufferViews"][view_index]["buffer"] = json!(0);
        glb.document["bufferViews"][view_index]["byteOffset"] = json!(new_offset);
    }

    let mut compressed_view_count = 0u64;
    for (view_index, candidate) in candidates {
        while !compressed_binary.len().is_multiple_of(4) {
            compressed_binary.push(0);
        }
        let encoded_offset = compressed_binary.len();
        compressed_binary.extend_from_slice(&candidate.encoded);
        compressed_view_count += 1;
        let view = &mut glb.document["bufferViews"][view_index];
        view["buffer"] = json!(1);
        view["byteOffset"] = json!(candidate.original_offset);
        view["extensions"]["KHR_meshopt_compression"] = json!({
            "buffer": 0,
            "byteOffset": encoded_offset,
            "byteLength": candidate.encoded.len(),
            "byteStride": candidate.byte_stride,
            "count": candidate.count,
            "mode": candidate.mode,
        });
    }

    ensure_extension(
        &mut glb.document,
        "extensionsUsed",
        "KHR_meshopt_compression",
    );
    ensure_extension(
        &mut glb.document,
        "extensionsRequired",
        "KHR_meshopt_compression",
    );
    let buffers = glb
        .document
        .get_mut("buffers")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| CoreError::InvalidInput("GLB buffer metadata is missing.".into()))?;
    let original_buffer = buffers
        .first()
        .cloned()
        .ok_or_else(|| CoreError::InvalidInput("GLB buffer metadata is missing.".into()))?;
    let mut output_buffer = original_buffer.clone();
    output_buffer["byteLength"] = json!(compressed_binary.len());
    let mut fallback_buffer = original_buffer;
    fallback_buffer["byteLength"] = json!(declared_original_length);
    fallback_buffer["extensions"]["KHR_meshopt_compression"] = json!({ "fallback": true });
    *buffers = vec![output_buffer, fallback_buffer];
    glb.binary = Some(compressed_binary);
    let encoded = glb.write()?;
    let output_bytes = encoded.len();
    if output_bytes >= bytes.len() {
        return Err(CoreError::OperationUnavailable(
            "KHR_meshopt_compression payloads were generated, but extension metadata outweighed the savings; source asset was left unchanged.".into(),
        ));
    }
    Ok((
        encoded,
        CompressionReport {
            input_bytes: bytes.len() as u64,
            output_bytes: output_bytes as u64,
            compressed_buffer_views: compressed_view_count,
            uncompressed_buffer_views: buffer_views.len() as u64 - compressed_view_count,
            bytes_saved: bytes.len() as u64 - output_bytes as u64,
            extension: "KHR_meshopt_compression".into(),
            extension_required: true,
            warnings: {
                warnings.push(
                    "This GLB requires KHR_meshopt_compression support; uncompressed geometry fallback data is not embedded.".into(),
                );
                warnings
            },
        },
    ))
}

#[derive(Debug, Clone)]
struct MeshoptCandidate {
    original_offset: usize,
    byte_length: usize,
    byte_stride: usize,
    count: usize,
    mode: &'static str,
    encoded: Vec<u8>,
}

fn mark_accessor_role(
    roles: &mut HashMap<usize, u8>,
    accessor_index: usize,
    role: u8,
) -> Result<(), CoreError> {
    if let Some(previous) = roles.insert(accessor_index, role)
        && previous != role
    {
        return Err(CoreError::OperationUnavailable(
            "An accessor is used as both vertex attributes and indices.".into(),
        ));
    }
    Ok(())
}

fn buffer_view_range(
    document: &Value,
    view_index: usize,
    binary_len: usize,
) -> Result<(usize, usize), CoreError> {
    let view = array(document, "bufferViews")
        .get(view_index)
        .ok_or_else(|| CoreError::InvalidInput("bufferView does not exist.".into()))?;
    if view.get("buffer").and_then(Value::as_u64).unwrap_or(0) != 0 {
        return Err(CoreError::OperationUnavailable(
            "Compression supports bufferViews that reference the embedded GLB buffer only.".into(),
        ));
    }
    let offset = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let length = view
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("bufferView byteLength is missing.".into()))?
        as usize;
    offset
        .checked_add(length)
        .filter(|end| *end <= binary_len)
        .ok_or_else(|| {
            CoreError::InvalidInput("bufferView exceeds the embedded GLB buffer.".into())
        })?;
    Ok((offset, length))
}

fn encode_attribute_buffer_view(
    _view_index: usize,
    view: &Value,
    accessor_indices: &[usize],
    accessors: &[Value],
    start: usize,
    byte_length: usize,
    binary: &[u8],
) -> Result<Option<MeshoptCandidate>, CoreError> {
    let Some(first_accessor) = accessor_indices
        .first()
        .and_then(|index| accessors.get(*index))
    else {
        return Ok(None);
    };
    let count = first_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Attribute accessor count is missing.".into()))?
        as usize;
    if count == 0
        || accessor_indices.iter().any(|index| {
            accessors
                .get(*index)
                .and_then(|accessor| accessor.get("count"))
                .and_then(Value::as_u64)
                != Some(count as u64)
        })
    {
        return Ok(None);
    }
    let explicit_stride = view.get("byteStride").and_then(Value::as_u64);
    if accessor_indices.len() > 1 && explicit_stride.is_none() {
        return Ok(None);
    }
    let stride = explicit_stride
        .map(|stride| stride as usize)
        .unwrap_or_else(|| byte_length / count);
    if !(4..=256).contains(&stride)
        || !stride.is_multiple_of(4)
        || stride.checked_mul(count) != Some(byte_length)
    {
        return Ok(None);
    }
    for accessor_index in accessor_indices {
        let accessor = &accessors[*accessor_index];
        let Some(component_type) = accessor.get("componentType").and_then(Value::as_u64) else {
            return Ok(None);
        };
        let component_size = component_size(component_type)?;
        let Some(accessor_type) = accessor.get("type").and_then(Value::as_str) else {
            return Ok(None);
        };
        let dimensions = match accessor_type {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => return Ok(None),
        };
        let element_length = component_size * dimensions;
        let accessor_offset = accessor
            .get("byteOffset")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        if accessor_offset
            .checked_add(element_length)
            .is_none_or(|end| end > stride)
        {
            return Ok(None);
        }
        if explicit_stride.is_none() && (element_length != stride || accessor_offset != 0) {
            return Ok(None);
        }
    }
    let Some(encoded) =
        encode_vertex_buffer_with_stride(&binary[start..start + byte_length], count, stride)?
    else {
        return Ok(None);
    };
    Ok(Some(MeshoptCandidate {
        original_offset: start,
        byte_length,
        byte_stride: stride,
        count,
        mode: "ATTRIBUTES",
        encoded,
    }))
}

fn encode_triangle_buffer_view(
    view_index: usize,
    _view: &Value,
    accessor_indices: &[usize],
    accessors: &[Value],
    start: usize,
    byte_length: usize,
    binary: &[u8],
) -> Result<Option<MeshoptCandidate>, CoreError> {
    if accessor_indices.len() != 1 {
        return Ok(None);
    }
    let accessor = &accessors[accessor_indices[0]];
    let component_type = accessor
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index componentType is missing.".into()))?;
    let byte_stride = match component_type {
        5123 => 2usize,
        5125 => 4,
        _ => return Ok(None),
    };
    let count = accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index accessor count is missing.".into()))?
        as usize;
    if count == 0
        || !count.is_multiple_of(3)
        || accessor.get("type").and_then(Value::as_str) != Some("SCALAR")
        || accessor.get("sparse").is_some()
        || accessor
            .get("byteOffset")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
        || count.checked_mul(byte_stride) != Some(byte_length)
    {
        return Ok(None);
    }
    let mut indices = Vec::with_capacity(count);
    for chunk in binary[start..start + byte_length].chunks_exact(byte_stride) {
        let index = if byte_stride == 2 {
            u16::from_le_bytes([chunk[0], chunk[1]]) as u32
        } else {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        };
        indices.push(index);
    }
    let vertex_count = indices
        .iter()
        .max()
        .copied()
        .unwrap_or(0)
        .checked_add(1)
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| {
            CoreError::InvalidInput("Index vertex count is not representable.".into())
        })?;
    let encoded = meshopt::encode_index_buffer(&indices, vertex_count).map_err(|error| {
        CoreError::OperationUnavailable(format!(
            "meshoptimizer could not encode bufferView {view_index}: {error}"
        ))
    })?;
    Ok(Some(MeshoptCandidate {
        original_offset: start,
        byte_length,
        byte_stride,
        count,
        mode: "TRIANGLES",
        encoded,
    }))
}

fn encode_vertex_buffer_with_stride(
    bytes: &[u8],
    count: usize,
    stride: usize,
) -> Result<Option<Vec<u8>>, CoreError> {
    macro_rules! encode_stride {
        ($size:literal) => {{
            let records: Vec<[u8; $size]> = bytes
                .chunks_exact($size)
                .map(|chunk| {
                    let mut record = [0u8; $size];
                    record.copy_from_slice(chunk);
                    record
                })
                .collect();
            meshopt::encode_vertex_buffer(&records)
                .map(Some)
                .map_err(|error| {
                    CoreError::OperationUnavailable(format!(
                        "meshoptimizer could not encode vertex buffer: {error}"
                    ))
                })
        }};
    }
    if bytes.len() != count.saturating_mul(stride) {
        return Ok(None);
    }
    match stride {
        4 => encode_stride!(4),
        8 => encode_stride!(8),
        12 => encode_stride!(12),
        16 => encode_stride!(16),
        20 => encode_stride!(20),
        24 => encode_stride!(24),
        28 => encode_stride!(28),
        32 => encode_stride!(32),
        36 => encode_stride!(36),
        40 => encode_stride!(40),
        44 => encode_stride!(44),
        48 => encode_stride!(48),
        52 => encode_stride!(52),
        56 => encode_stride!(56),
        60 => encode_stride!(60),
        64 => encode_stride!(64),
        68 => encode_stride!(68),
        72 => encode_stride!(72),
        76 => encode_stride!(76),
        80 => encode_stride!(80),
        84 => encode_stride!(84),
        88 => encode_stride!(88),
        92 => encode_stride!(92),
        96 => encode_stride!(96),
        100 => encode_stride!(100),
        104 => encode_stride!(104),
        108 => encode_stride!(108),
        112 => encode_stride!(112),
        116 => encode_stride!(116),
        120 => encode_stride!(120),
        124 => encode_stride!(124),
        128 => encode_stride!(128),
        132 => encode_stride!(132),
        136 => encode_stride!(136),
        140 => encode_stride!(140),
        144 => encode_stride!(144),
        148 => encode_stride!(148),
        152 => encode_stride!(152),
        156 => encode_stride!(156),
        160 => encode_stride!(160),
        164 => encode_stride!(164),
        168 => encode_stride!(168),
        172 => encode_stride!(172),
        176 => encode_stride!(176),
        180 => encode_stride!(180),
        184 => encode_stride!(184),
        188 => encode_stride!(188),
        192 => encode_stride!(192),
        196 => encode_stride!(196),
        200 => encode_stride!(200),
        204 => encode_stride!(204),
        208 => encode_stride!(208),
        212 => encode_stride!(212),
        216 => encode_stride!(216),
        220 => encode_stride!(220),
        224 => encode_stride!(224),
        228 => encode_stride!(228),
        232 => encode_stride!(232),
        236 => encode_stride!(236),
        240 => encode_stride!(240),
        244 => encode_stride!(244),
        248 => encode_stride!(248),
        252 => encode_stride!(252),
        256 => encode_stride!(256),
        _ => Ok(None),
    }
}

fn ensure_extension(document: &mut Value, list_name: &str, extension: &str) {
    if !document[list_name].is_array() {
        document[list_name] = json!([]);
    }
    let list = document[list_name]
        .as_array_mut()
        .expect("extension list is an array");
    if !list.iter().any(|item| item.as_str() == Some(extension)) {
        list.push(json!(extension));
    }
}

/// Removes repeated-index and exactly zero-area triangles plus duplicate
/// same-winding faces from indexed, static GLB triangle primitives, then tries
/// low-error simplification within supported primitives without welding or
/// compacting vertex streams.
pub fn cleanup_glb(bytes: &[u8]) -> Result<(Vec<u8>, MeshCleanupReport), CoreError> {
    cleanup_glb_with_options(bytes, MeshCleanupOptions::default())
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct MeshCleanupOptions {
    pub(crate) for_retopology: bool,
}

pub(crate) fn cleanup_glb_with_options(
    bytes: &[u8],
    options: MeshCleanupOptions,
) -> Result<(Vec<u8>, MeshCleanupReport), CoreError> {
    const CLEANUP_MAX_ERROR: f32 = 0.001;
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let binary = glb
        .binary
        .as_mut()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;

    let meshes = glb
        .document
        .get("meshes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut total_before = 0u64;
    let mut repeated_removed = 0u64;
    let mut zero_area_removed = 0u64;
    let mut duplicate_removed = 0u64;
    let mut reversed_removed = 0u64;
    let mut simplified_removed = 0u64;
    let mut per_primitive = Vec::new();

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; cleanup supports triangles only."
                )));
            }
            let indices = read_primitive_indices(&glb.document, binary, primitive)?;
            total_before = total_before
                .checked_add((indices.len() / 3) as u64)
                .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            let positions = read_primitive_positions(&glb.document, binary, primitive)?;
            if indices
                .iter()
                .any(|index| *index as usize >= positions.len())
            {
                return Err(CoreError::InvalidInput(
                    "Primitive index refers to a vertex outside POSITION.".into(),
                ));
            }

            let mut seen_faces = HashSet::with_capacity(indices.len() / 3);
            let mut cleaned = Vec::with_capacity(indices.len());
            let mut has_opposite_winding = false;
            for face in indices.chunks_exact(3) {
                let [a, b, c] = [face[0], face[1], face[2]];
                if a == b || b == c || c == a {
                    repeated_removed += 1;
                    continue;
                }
                if triangle_has_zero_area(
                    positions[a as usize],
                    positions[b as usize],
                    positions[c as usize],
                ) {
                    zero_area_removed += 1;
                    continue;
                }
                if !seen_faces.insert(canonical_oriented_triangle(a, b, c)) {
                    duplicate_removed += 1;
                    continue;
                }
                has_opposite_winding |= has_reversed_face([a, b, c], &seen_faces);
                cleaned.extend_from_slice(&[a, b, c]);
            }
            if options.for_retopology && has_opposite_winding {
                reversed_removed +=
                    remove_resolvable_reversed_duplicates(&mut cleaned, &seen_faces);
            }
            if cleaned.is_empty() {
                return Err(CoreError::OperationUnavailable(format!(
                    "Cleanup would remove every triangle from mesh {mesh_index} primitive {primitive_index}; the source asset was left unchanged."
                )));
            }
            if cleaned.len() > 3
                && !options.for_retopology
                && !has_opposite_winding
                && primitive["attributes"]
                    .as_object()
                    .is_some_and(|attributes| {
                        attributes.keys().all(|semantic| {
                            matches!(semantic.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0")
                        })
                    })
                && !primitive_uses_blending(&glb.document, primitive)?
            {
                match reduce_primitive_indices(
                    &glb.document,
                    binary,
                    primitive,
                    &positions,
                    &cleaned,
                    ReductionGoal {
                        triangles: 0,
                        max_error: CLEANUP_MAX_ERROR,
                        guide_colors: false,
                    },
                ) {
                    Ok(Some(reduction)) => {
                        simplified_removed +=
                            ((cleaned.len() - reduction.indices.len()) / 3) as u64;
                        cleaned = reduction.indices;
                    }
                    Ok(None) | Err(CoreError::OperationUnavailable(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            if cleaned.len() != indices.len() {
                per_primitive.push((mesh_index, primitive_index, cleaned));
            }
        }
    }
    if total_before == 0 {
        return Err(CoreError::InvalidInput(
            "GLB contains no indexed triangle primitives to clean.".into(),
        ));
    }

    let modified_primitives = per_primitive.len() as u64;

    let total_removed = repeated_removed
        + zero_area_removed
        + duplicate_removed
        + reversed_removed
        + simplified_removed;
    let encoded = if total_removed == 0 {
        bytes.to_vec()
    } else {
        glb.rewrite_indices(per_primitive)?;
        glb.write()?
    };
    let mut preserved = vec![
        "vertex streams, including UV seams".into(),
        "materials and texture references".into(),
        "mesh and node hierarchy".into(),
    ];
    if reversed_removed == 0 {
        preserved.push("opposite-winding faces".into());
    }
    let mut warnings = vec![
        "Cleanup intentionally does not weld vertices or compact unused vertex data.".into(),
        "Defect removal detects exact zero area in decoded FLOAT POSITION space, not near-zero area.".into(),
    ];
    if options.for_retopology {
        warnings.push("Retopology cleanup only removes reversed duplicates with matching indices and unambiguous neighboring winding; it does not simplify the mesh.".into());
    }
    Ok((
        encoded,
        MeshCleanupReport {
            triangles_before: total_before,
            triangles_after: total_before - total_removed,
            repeated_index_triangles_removed: repeated_removed,
            zero_area_triangles_removed: zero_area_removed,
            duplicate_triangles_removed: duplicate_removed + reversed_removed,
            simplified_triangles_removed: simplified_removed,
            modified_primitives,
            preserved,
            warnings,
        },
    ))
}

pub(crate) fn validate_overdraw_threshold(overdraw_threshold: f32) -> Result<(), CoreError> {
    if !overdraw_threshold.is_finite() || !(1.0..=1.5).contains(&overdraw_threshold) {
        return Err(CoreError::InvalidInput(
            "overdraw_threshold must be finite and between 1.0 and 1.5.".into(),
        ));
    }
    Ok(())
}

/// Reorders opaque and alpha-masked indexed triangle primitives for the GPU
/// vertex cache and overdraw, without changing vertex streams or triangle count.
/// Translucent primitives are preserved byte-for-byte because their order can
/// affect blending.
pub fn optimize_render_glb(
    bytes: &[u8],
    overdraw_threshold: f32,
) -> Result<(Vec<u8>, RenderOptimizationReport), CoreError> {
    const CACHE_SIZE: usize = 16;
    validate_overdraw_threshold(overdraw_threshold)?;
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let binary = glb
        .binary
        .as_mut()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;
    let meshes = glb
        .document
        .get("meshes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut triangles = 0u64;
    let mut processed_primitives = 0u64;
    let mut reordered_primitives = 0u64;
    let mut skipped_translucent_primitives = 0u64;
    let mut cache_misses_before = 0u64;
    let mut cache_misses_after = 0u64;
    let mut per_primitive = Vec::new();

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; render optimization supports triangles only."
                )));
            }
            let indices = read_primitive_indices(&glb.document, binary, primitive)?;
            if !indices.len().is_multiple_of(3) {
                return Err(CoreError::InvalidInput(
                    "Triangle index count is not divisible by three.".into(),
                ));
            }
            triangles = triangles
                .checked_add((indices.len() / 3) as u64)
                .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            let misses_before = simulate_vertex_cache_misses(&indices, CACHE_SIZE);
            cache_misses_before += misses_before;
            if primitive_uses_blending(&glb.document, primitive)? {
                skipped_translucent_primitives += 1;
                cache_misses_after += misses_before;
                continue;
            }

            let positions = read_primitive_positions(&glb.document, binary, primitive)?;
            if indices
                .iter()
                .any(|index| *index as usize >= positions.len())
            {
                return Err(CoreError::InvalidInput(
                    "Primitive index refers to a vertex outside POSITION.".into(),
                ));
            }
            let mut position_bytes = Vec::with_capacity(positions.len() * 12);
            for position in &positions {
                for component in position {
                    position_bytes.extend_from_slice(&component.to_le_bytes());
                }
            }
            let adapter = VertexDataAdapter::new(&position_bytes, 12, 0).map_err(|error| {
                CoreError::InvalidInput(format!("Invalid POSITION data: {error}"))
            })?;
            let mut optimized = meshopt::optimize_vertex_cache(&indices, positions.len());
            meshopt::optimize_overdraw_in_place(&mut optimized, &adapter, overdraw_threshold);
            let misses_after = simulate_vertex_cache_misses(&optimized, CACHE_SIZE);
            cache_misses_after += misses_after;
            processed_primitives += 1;
            if optimized != indices {
                reordered_primitives += 1;
                per_primitive.push((mesh_index, primitive_index, optimized));
            }
        }
    }
    if triangles == 0 {
        return Err(CoreError::InvalidInput(
            "GLB contains no indexed triangle primitives to optimize.".into(),
        ));
    }

    let encoded = if reordered_primitives == 0 {
        bytes.to_vec()
    } else {
        glb.rewrite_indices(per_primitive)?;
        glb.write()?
    };
    let mut warnings = Vec::new();
    if skipped_translucent_primitives > 0 {
        warnings.push(format!(
            "Skipped {skipped_translucent_primitives} BLEND primitive(s) because triangle order affects alpha blending."
        ));
    }
    if cache_misses_after > cache_misses_before {
        warnings.push("The selected overdraw threshold traded vertex-cache efficiency for front-to-back order; inspect the report before using this asset in a vertex-bound workload.".into());
    }
    Ok((
        encoded,
        RenderOptimizationReport {
            triangles,
            processed_primitives,
            reordered_primitives,
            skipped_translucent_primitives,
            vertex_cache_size: CACHE_SIZE,
            vertex_cache_misses_before: cache_misses_before,
            vertex_cache_misses_after: cache_misses_after,
            overdraw_threshold,
            preserved: vec![
                "triangle count and vertex references".into(),
                "vertex attributes, materials, and textures".into(),
                "primitive and node hierarchy".into(),
                "translucent primitive order".into(),
            ],
            warnings,
        },
    ))
}

fn read_primitive_positions(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
) -> Result<Vec<[f32; 3]>, CoreError> {
    let position_index = primitive
        .get("attributes")
        .and_then(|attributes| attributes.get("POSITION"))
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Triangle primitive is missing POSITION.".into()))?
        as usize;
    let accessor = array(document, "accessors")
        .get(position_index)
        .ok_or_else(|| CoreError::InvalidInput("POSITION accessor does not exist.".into()))?;
    if accessor.get("componentType").and_then(Value::as_u64) != Some(5126)
        || accessor
            .get("normalized")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        return Err(CoreError::OperationUnavailable(
            "POSITION must use unnormalized FLOAT components.".into(),
        ));
    }
    decode_float_vectors(document, binary, position_index, "VEC3", "POSITION")?
        .into_iter()
        .map(|position| {
            let result = [position[0], position[1], position[2]];
            if result.iter().any(|component| !component.is_finite()) {
                return Err(CoreError::InvalidInput(
                    "POSITION contains a non-finite value.".into(),
                ));
            }
            Ok(result)
        })
        .collect()
}

pub(crate) fn triangle_has_zero_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
    let ab = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let ac = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    cross.iter().all(|component| *component == 0.0)
}

fn canonical_oriented_triangle(a: u32, b: u32, c: u32) -> [u32; 3] {
    if a <= b && a <= c {
        [a, b, c]
    } else if b <= a && b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    }
}

fn remove_resolvable_reversed_duplicates(
    indices: &mut Vec<u32>,
    oriented_faces: &HashSet<[u32; 3]>,
) -> u64 {
    let mut edge_faces = HashMap::<[u32; 2], [u8; 2]>::new();
    for triangle in indices.chunks_exact(3) {
        let face = [triangle[0], triangle[1], triangle[2]];
        if has_reversed_face(face, oriented_faces) {
            for (edge, _) in directed_triangle_edges(face) {
                edge_faces.entry(edge).or_default();
            }
        }
    }
    for triangle in indices.chunks_exact(3) {
        for (edge, direction) in directed_triangle_edges([triangle[0], triangle[1], triangle[2]]) {
            if let Some(count) = edge_faces.get_mut(&edge) {
                count[direction] = count[direction].saturating_add(1);
            }
        }
    }

    let mut retained = 0;
    for offset in (0..indices.len()).step_by(3) {
        let face = [indices[offset], indices[offset + 1], indices[offset + 2]];
        let wrong_winding_on_all_edges = has_reversed_face(face, oriented_faces)
            && directed_triangle_edges(face).all(|(edge, direction)| {
                let counts = edge_faces[&edge];
                counts[direction] == 2 && counts[1 - direction] == 1
            });
        if !wrong_winding_on_all_edges {
            indices[retained..retained + 3].copy_from_slice(&face);
            retained += 3;
        }
    }
    let removed = (indices.len() - retained) / 3;
    indices.truncate(retained);
    removed as u64
}

fn has_reversed_face([first, second, third]: [u32; 3], faces: &HashSet<[u32; 3]>) -> bool {
    faces.contains(&canonical_oriented_triangle(first, third, second))
}

fn directed_triangle_edges(
    [first, second, third]: [u32; 3],
) -> impl Iterator<Item = ([u32; 2], usize)> {
    [(first, second), (second, third), (third, first)]
        .into_iter()
        .map(|(start, end)| {
            if start < end {
                ([start, end], 0)
            } else {
                ([end, start], 1)
            }
        })
}

fn primitive_uses_blending(document: &Value, primitive: &Value) -> Result<bool, CoreError> {
    let Some(material_index) = primitive.get("material").and_then(Value::as_u64) else {
        return Ok(false);
    };
    let material = array(document, "materials")
        .get(material_index as usize)
        .ok_or_else(|| {
            CoreError::InvalidInput("Primitive references a missing material.".into())
        })?;
    Ok(material
        .get("alphaMode")
        .and_then(Value::as_str)
        .is_some_and(|mode| mode == "BLEND"))
}

fn simulate_vertex_cache_misses(indices: &[u32], cache_size: usize) -> u64 {
    let mut cache = VecDeque::with_capacity(cache_size);
    let mut misses = 0u64;
    for index in indices {
        if let Some(position) = cache.iter().position(|cached| cached == index) {
            let _ = cache.remove(position);
            cache.push_front(*index);
        } else {
            misses += 1;
            cache.push_front(*index);
            if cache.len() > cache_size {
                cache.pop_back();
            }
        }
    }
    misses
}

pub(crate) fn validate_simplify_options(
    target_triangles: u64,
    max_error: f32,
) -> Result<(), CoreError> {
    if target_triangles == 0 {
        return Err(CoreError::InvalidInput(
            "target_triangles must be greater than zero.".into(),
        ));
    }
    if !max_error.is_finite() || !(0.0..=1.0).contains(&max_error) {
        return Err(CoreError::InvalidInput(
            "max_error must be a finite value from 0 to 1.".into(),
        ));
    }

    Ok(())
}

pub(crate) fn validate_triangle_budget(
    target_triangles: u64,
    total_triangles: u64,
    primitive_count: u64,
) -> Result<(), CoreError> {
    if target_triangles >= total_triangles {
        return Err(CoreError::InvalidInput(format!(
            "target_triangles ({target_triangles}) must be lower than the input triangle count ({total_triangles})."
        )));
    }
    if target_triangles < primitive_count {
        return Err(CoreError::InvalidInput(format!(
            "The {target_triangles}-triangle limit is below the minimum of {primitive_count} needed to keep every primitive. Increase the triangle limit. No result was saved."
        )));
    }

    Ok(())
}

/// Simplifies triangle primitives in a GLB with meshoptimizer and returns an
/// independently encoded derived GLB plus an auditable summary. Returns an
/// error if the hard triangle limit across all primitives cannot be met.
/// Vertex streams, materials, and textures stay byte-for-byte unchanged;
/// only primitive index references are replaced.
pub fn simplify_glb(
    bytes: &[u8],
    target_triangles: u64,
    max_error: f32,
) -> Result<(Vec<u8>, SimplificationReport), CoreError> {
    validate_simplify_options(target_triangles, max_error)?;
    let mut glb = GlbFile::parse(bytes)?;
    validate_static_glb(&glb.document)?;
    let binary = glb
        .binary
        .as_mut()
        .ok_or_else(|| CoreError::InvalidInput("GLB has no embedded BIN chunk.".into()))?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;

    let meshes = glb
        .document
        .get("meshes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut primitives = Vec::new();
    let mut total_triangles = 0u64;
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            let mode = primitive.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses primitive mode {mode}; only triangles are supported by simplification."
                )));
            }
            let indices = read_primitive_indices(&glb.document, binary, primitive)?;
            let count = (indices.len() / 3) as u64;
            if count == 0 {
                return Err(CoreError::InvalidInput(
                    "Cannot simplify an empty triangle primitive.".into(),
                ));
            }
            total_triangles = total_triangles
                .checked_add(count)
                .ok_or_else(|| CoreError::InvalidInput("Triangle count overflowed.".into()))?;
            primitives.push((mesh_index, primitive_index, count));
        }
    }
    if primitives.is_empty() || total_triangles == 0 {
        return Err(CoreError::InvalidInput(
            "GLB contains no indexed triangle primitives to simplify.".into(),
        ));
    }
    let primitive_count = primitives.len() as u64;
    validate_triangle_budget(target_triangles, total_triangles, primitive_count)?;
    let simplify_primitive = |mesh_index, primitive_index, triangles, guide_colors| {
        let primitive = &array(&meshes[mesh_index], "primitives")[primitive_index];
        let indices = read_primitive_indices(&glb.document, binary, primitive)?;
        let positions = read_primitive_positions(&glb.document, binary, primitive)?;
        reduce_primitive_indices(
            &glb.document,
            binary,
            primitive,
            &positions,
            &indices,
            ReductionGoal {
                triangles,
                max_error,
                guide_colors,
            },
        )
    };
    let extra_budget = u128::from(target_triangles - primitive_count);
    let extra_triangles = u128::from(total_triangles - primitive_count);
    let reduce_primitives = |guide_colors| -> Result<_, CoreError> {
        let mut accumulated_triangles = 0u128;
        let mut allocated_budget = 0u128;
        let mut actual_triangles = 0u64;
        let mut per_primitive = Vec::with_capacity(primitives.len());
        for &(mesh_index, primitive_index, original_count) in &primitives {
            accumulated_triangles += u128::from(original_count - 1);
            let cumulative_budget = accumulated_triangles * extra_budget / extra_triangles;
            let budget = (1 + cumulative_budget - allocated_budget) as usize;
            allocated_budget = cumulative_budget;
            let result = simplify_primitive(mesh_index, primitive_index, budget, guide_colors)?;
            let actual = result.as_ref().map_or(original_count, Reduction::triangles);
            actual_triangles += actual;
            per_primitive.push((mesh_index, primitive_index, budget, actual, result));
        }

        for (mesh_index, primitive_index, budget, actual, result) in &mut per_primitive {
            if actual_triangles <= target_triangles {
                break;
            }
            let revised_budget = actual
                .saturating_sub(actual_triangles - target_triangles)
                .max(1);
            if revised_budget >= *actual || revised_budget >= *budget as u64 {
                continue;
            }
            if let Some(reduced) = simplify_primitive(
                *mesh_index,
                *primitive_index,
                revised_budget as usize,
                guide_colors,
            )? && reduced.triangles() < *actual
            {
                actual_triangles -= *actual - reduced.triangles();
                *result = Some(reduced);
            }
        }
        Ok((actual_triangles, per_primitive))
    };
    let (mut actual_triangles, mut per_primitive) = reduce_primitives(true)?;
    // The error tolerance also covers vertex colors. Meet the triangle limit
    // without them rather than refuse it.
    if actual_triangles > target_triangles
        && meshes
            .iter()
            .flat_map(|mesh| array(mesh, "primitives"))
            .any(|primitive| primitive["attributes"].get("COLOR_0").is_some())
    {
        (actual_triangles, per_primitive) = reduce_primitives(false)?;
    }
    if actual_triangles > target_triangles {
        return Err(CoreError::OperationUnavailable(format!(
            "Could not meet the {target_triangles}-triangle limit with the current error tolerance and locked borders (reached {actual_triangles}). Increase the triangle limit or the error tolerance. No result was saved."
        )));
    }

    let mut report_error = 0.0f32;
    let mut updates = Vec::new();
    let mut unguided = BTreeSet::new();
    for (mesh_index, primitive_index, _, _, result) in per_primitive {
        if let Some(reduction) = result {
            report_error = report_error.max(reduction.error);
            unguided.extend(reduction.unguided);
            updates.push((mesh_index, primitive_index, reduction.indices));
        }
    }
    let mut warnings = Vec::new();
    if !unguided.is_empty() {
        warnings.push(format!(
            "These vertex attributes did not guide the simplification and may look different: {}.",
            Vec::from_iter(unguided).join(", ")
        ));
    }
    let optimized_primitives = updates.len() as u64;
    glb.rewrite_indices(updates)?;
    let encoded = glb.write()?;
    Ok((
        encoded,
        SimplificationReport {
            triangles_before: total_triangles,
            triangles_after: actual_triangles,
            target_triangles,
            geometric_error: report_error,
            optimized_primitives,
            preserved: vec![
                "vertex positions".into(),
                "vertex normals (where supported)".into(),
                "UV coordinates (where supported)".into(),
                "materials and textures".into(),
                "primitive and node hierarchy".into(),
            ],
            warnings,
        },
    ))
}

#[derive(Clone, Copy)]
struct ReductionGoal {
    triangles: usize,
    max_error: f32,
    guide_colors: bool,
}

struct Reduction {
    indices: Vec<u32>,
    error: f32,
    /// Vertex attributes left out of the error metric.
    unguided: Vec<String>,
}

impl Reduction {
    fn triangles(&self) -> u64 {
        (self.indices.len() / 3) as u64
    }
}

fn reduce_primitive_indices(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
    positions: &[[f32; 3]],
    indices: &[u32],
    goal: ReductionGoal,
) -> Result<Option<Reduction>, CoreError> {
    if indices
        .iter()
        .any(|index| *index as usize >= positions.len())
    {
        return Err(CoreError::InvalidInput(
            "Primitive index refers to a vertex outside POSITION.".into(),
        ));
    }
    let target_indices = goal.triangles * 3;
    if target_indices >= indices.len() {
        return Ok(None);
    }
    let mut position_bytes = Vec::with_capacity(positions.len() * 12);
    for position in positions {
        for component in position {
            position_bytes.extend_from_slice(&component.to_le_bytes());
        }
    }
    let adapter = VertexDataAdapter::new(&position_bytes, 12, 0)
        .map_err(|error| CoreError::InvalidInput(format!("Invalid POSITION data: {error}")))?;
    let (attributes, weights, unguided) = decode_simplification_attributes(
        document,
        binary,
        primitive,
        positions.len(),
        goal.guide_colors,
    )?;
    let mut error = 0.0;
    let reduced = if attributes.is_empty() {
        meshopt::simplify(
            indices,
            &adapter,
            target_indices,
            goal.max_error,
            SimplifyOptions::LockBorder,
            Some(&mut error),
        )
    } else {
        meshopt::simplify_with_attributes_and_locks(
            indices,
            &adapter,
            &attributes,
            &weights,
            weights.len() * size_of::<f32>(),
            &vec![SimplifyVertex::None; positions.len()],
            target_indices,
            goal.max_error,
            SimplifyOptions::LockBorder,
            Some(&mut error),
        )
    };
    Ok((!reduced.is_empty()
        && reduced.len() < indices.len()
        && reduced.len().is_multiple_of(3)
        && error <= goal.max_error)
        .then_some(Reduction {
            indices: reduced,
            error,
            unguided,
        }))
}

const MAX_RETOPOLOGY_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_RETOPOLOGY_OUTPUT_BYTES: usize = 128 * 1024 * 1024;

pub(crate) fn extract_voxel_remesh_geometry(
    bytes: &[u8],
) -> Result<(Vec<[f32; 3]>, Vec<u32>), CoreError> {
    use crate::retopology::{MAX_TRIANGLES, MAX_VERTICES};

    let glb = GlbFile::parse(bytes)?;
    let binary = glb.binary.as_deref().ok_or_else(|| {
        CoreError::OperationUnavailable("Voxel Remesh requires an embedded GLB buffer.".into())
    })?;
    let document = &glb.document;
    validate_static_glb(document)?;
    validate_single_embedded_buffer(document, binary.len())?;
    if !glb.other_chunks.is_empty() || !array(document, "extensionsRequired").is_empty() {
        return Err(CoreError::OperationUnavailable(
            "Voxel Remesh does not support required extensions or unknown GLB chunks.".into(),
        ));
    }
    let geometry_error = || {
        CoreError::OperationUnavailable(
            "Voxel Remesh requires one static indexed triangle primitive.".into(),
        )
    };
    let [mesh] = array(document, "meshes") else {
        return Err(geometry_error());
    };
    let [primitive] = array(mesh, "primitives") else {
        return Err(geometry_error());
    };
    if primitive
        .get("mode")
        .is_some_and(|mode| mode.as_u64() != Some(4))
        || mesh.get("weights").is_some()
    {
        return Err(geometry_error());
    }
    validate_voxel_remesh_scene(document)?;

    let accessors = array(document, "accessors");
    for (reference, limit) in [
        (&primitive["attributes"]["POSITION"], MAX_VERTICES),
        (&primitive["indices"], MAX_TRIANGLES * 3),
    ] {
        let count = reference
            .as_u64()
            .and_then(|index| accessors.get(index as usize))
            .and_then(|accessor| accessor["count"].as_u64())
            .ok_or_else(geometry_error)?;
        if count == 0 || count > limit as u64 {
            return Err(CoreError::OperationUnavailable(format!(
                "Voxel Remesh accepts up to {MAX_VERTICES} vertices and {MAX_TRIANGLES} triangles."
            )));
        }
    }
    let positions = read_primitive_positions(document, binary, primitive)?;
    let indices = read_primitive_indices(document, binary, primitive)?;
    if indices
        .iter()
        .any(|index| *index as usize >= positions.len())
    {
        return Err(CoreError::InvalidInput(
            "Voxel Remesh index references a missing position.".into(),
        ));
    }
    Ok((positions, indices))
}

fn validate_voxel_remesh_scene(document: &Value) -> Result<(), CoreError> {
    let scene_error = || {
        CoreError::OperationUnavailable(
        "Voxel Remesh requires a single scene with one untransformed mesh node or parent chain.".into(),
    )
    };
    let nodes = array(document, "nodes");
    let [scene] = array(document, "scenes") else {
        return Err(scene_error());
    };
    let [root] = array(scene, "nodes") else {
        return Err(scene_error());
    };
    if !(1..=32).contains(&nodes.len())
        || document
            .get("scene")
            .is_some_and(|active| active.as_u64() != Some(0))
        || !array(document, "cameras").is_empty()
    {
        return Err(scene_error());
    }
    let mut next = root.as_u64().ok_or_else(scene_error)?;
    for depth in 1..=nodes.len() {
        let node = nodes
            .get(next as usize)
            .and_then(Value::as_object)
            .ok_or_else(scene_error)?;
        if node
            .keys()
            .any(|key| !matches!(key.as_str(), "name" | "extras" | "mesh" | "children"))
        {
            return Err(scene_error());
        }
        let children = match node.get("children") {
            None => &[][..],
            Some(children) => children.as_array().ok_or_else(scene_error)?.as_slice(),
        };
        match (node.get("mesh"), children) {
            (Some(mesh), []) if mesh.as_u64() == Some(0) && depth == nodes.len() => return Ok(()),
            (None, [child]) => next = child.as_u64().ok_or_else(scene_error)?,
            _ => return Err(scene_error()),
        }
    }
    Err(scene_error())
}

pub(crate) fn encode_position_only_glb(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<u8>, CoreError> {
    encode_triangle_geometry_glb(positions, indices, "MeshHarbor Voxel Remesh")
}

pub(crate) fn encode_triangle_geometry_glb(
    positions: &[[f32; 3]],
    indices: &[u32],
    generator: &str,
) -> Result<Vec<u8>, CoreError> {
    let mut document = json!({
        "asset": { "version": "2.0", "generator": generator },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [],
        "buffers": [],
        "bufferViews": [],
        "accessors": [],
    });
    let mut binary = Vec::new();
    let position_accessor =
        append_float_vec3_accessor(&mut document, &mut binary, positions, true)?;
    let index_accessor = append_index_accessor(&mut document, &mut binary, indices)?;
    document["meshes"] = json!([{ "primitives": [{
        "attributes": { "POSITION": position_accessor },
        "indices": index_accessor,
        "mode": 4,
    }] }]);
    document["buffers"] = json!([{ "byteLength": binary.len() }]);
    GlbFile {
        document,
        binary: Some(binary),
        other_chunks: Vec::new(),
    }
    .write()
}

pub(crate) fn extract_retopology_geometry(
    bytes: &[u8],
) -> Result<(Vec<[f32; 3]>, Vec<u32>), CoreError> {
    if bytes.len() > MAX_RETOPOLOGY_INPUT_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts GLB files up to 64 MiB.".into(),
        ));
    }

    let glb = GlbFile::parse(bytes)?;
    let binary = glb.binary.as_ref().ok_or_else(|| {
        CoreError::OperationUnavailable("Retopology requires an embedded GLB buffer.".into())
    })?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;
    validate_retopology_glb_document(&glb.document)?;

    let primitive = &glb.document["meshes"][0]["primitives"][0];
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    let position_accessor_index = attributes
        .get("POSITION")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("POSITION accessor is missing.".into()))?
        as usize;
    let accessors = array(&glb.document, "accessors");
    let position_accessor = accessors
        .get(position_accessor_index)
        .ok_or_else(|| CoreError::InvalidInput("POSITION references a missing accessor.".into()))?;
    if position_accessor
        .get("componentType")
        .and_then(Value::as_u64)
        != Some(5126)
        || position_accessor.get("normalized").and_then(Value::as_bool) == Some(true)
        || position_accessor.get("type").and_then(Value::as_str) != Some("VEC3")
        || position_accessor.get("sparse").is_some()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires a non-sparse float32 VEC3 POSITION accessor.".into(),
        ));
    }
    let position_count = position_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("POSITION count is missing.".into()))?
        as usize;
    if position_count == 0 || position_count > 100_000 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts 1 to 100,000 POSITION vertices.".into(),
        ));
    }

    let index_accessor_index = primitive
        .get("indices")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::OperationUnavailable("Retopology requires indexed triangles.".into())
        })? as usize;
    let index_accessor = accessors.get(index_accessor_index).ok_or_else(|| {
        CoreError::InvalidInput("Primitive references a missing index accessor.".into())
    })?;
    let index_count = index_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index count is missing.".into()))?
        as usize;
    if index_count == 0 || !index_count.is_multiple_of(3) || index_count > 600_000 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts 1 to 200,000 indexed triangles.".into(),
        ));
    }
    if index_accessor.get("normalized").and_then(Value::as_bool) == Some(true) {
        return Err(CoreError::OperationUnavailable(
            "Normalized index accessors are not supported.".into(),
        ));
    }

    let position_vectors = decode_float_vectors(
        &glb.document,
        binary,
        position_accessor_index,
        "VEC3",
        "POSITION",
    )?;
    let positions = position_vectors
        .into_iter()
        .map(|position| [position[0], position[1], position[2]])
        .collect();
    let indices = read_primitive_indices(&glb.document, binary, primitive)?;
    Ok((positions, indices))
}

pub fn retopology_glb(
    bytes: &[u8],
    options: RetopologyOptions,
) -> Result<(Vec<u8>, RetopologyReport), CoreError> {
    if bytes.len() > MAX_RETOPOLOGY_INPUT_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts GLB files up to 64 MiB.".into(),
        ));
    }

    let mut glb = GlbFile::parse(bytes)?;
    let mut binary = glb.binary.take().ok_or_else(|| {
        CoreError::OperationUnavailable("Retopology requires an embedded GLB buffer.".into())
    })?;
    validate_single_embedded_buffer(&glb.document, binary.len())?;
    validate_retopology_glb_document(&glb.document)?;
    if array(&glb.document, "accessors").len() != 2
        || array(&glb.document, "bufferViews").len() != 2
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires one POSITION accessor and one index accessor.".into(),
        ));
    }

    let primitive = &glb.document["meshes"][0]["primitives"][0];
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    let position_accessor_index = attributes
        .get("POSITION")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("POSITION accessor is missing.".into()))?
        as usize;
    let accessors = array(&glb.document, "accessors");
    let position_accessor = accessors
        .get(position_accessor_index)
        .ok_or_else(|| CoreError::InvalidInput("POSITION references a missing accessor.".into()))?;
    if position_accessor
        .get("componentType")
        .and_then(Value::as_u64)
        != Some(5126)
        || position_accessor.get("normalized").and_then(Value::as_bool) == Some(true)
        || position_accessor.get("type").and_then(Value::as_str) != Some("VEC3")
        || position_accessor.get("sparse").is_some()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires a non-sparse float32 VEC3 POSITION accessor.".into(),
        ));
    }
    let position_count = position_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("POSITION count is missing.".into()))?
        as usize;
    if position_count == 0 || position_count > 100_000 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts 1 to 100,000 POSITION vertices.".into(),
        ));
    }

    let index_accessor_index = primitive
        .get("indices")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::OperationUnavailable("Retopology requires indexed triangles.".into())
        })? as usize;
    let index_accessor = accessors.get(index_accessor_index).ok_or_else(|| {
        CoreError::InvalidInput("Primitive references a missing index accessor.".into())
    })?;
    let index_count = index_accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput("Index count is missing.".into()))?
        as usize;
    if index_count == 0 || !index_count.is_multiple_of(3) || index_count > 600_000 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts 1 to 200,000 indexed triangles.".into(),
        ));
    }
    if index_accessor.get("normalized").and_then(Value::as_bool) == Some(true) {
        return Err(CoreError::OperationUnavailable(
            "Normalized index accessors are not supported.".into(),
        ));
    }

    let position_vectors = decode_float_vectors(
        &glb.document,
        &binary,
        position_accessor_index,
        "VEC3",
        "POSITION",
    )?;
    let mut positions = Vec::with_capacity(position_vectors.len());
    for position in position_vectors {
        positions.push([position[0], position[1], position[2]]);
    }
    let input_indices = read_primitive_indices(&glb.document, &binary, primitive)?;
    let (response, mut report) = remesh_triangles_in_worker(&positions, &input_indices, options)?;

    let normals = generate_vertex_normals(&response.positions, &response.indices)?;
    let new_position_accessor =
        append_float_vec3_accessor(&mut glb.document, &mut binary, &response.positions, true)?;
    let new_normal_accessor =
        append_float_vec3_accessor(&mut glb.document, &mut binary, &normals, false)?;
    let new_index_accessor =
        append_index_accessor(&mut glb.document, &mut binary, &response.indices)?;

    let primitive = &mut glb.document["meshes"][0]["primitives"][0];
    primitive["attributes"] = json!({
        "POSITION": new_position_accessor,
        "NORMAL": new_normal_accessor,
    });
    primitive["indices"] = json!(new_index_accessor);
    primitive["mode"] = json!(4);
    glb.document["buffers"][0]["byteLength"] = json!(binary.len());
    glb.binary = Some(binary);

    report.warnings.push(
        "GLB mode is limited to one closed, untextured static triangle mesh; vertex normals are recomputed, and source textures/UVs are not transferred.".into(),
    );
    let output = glb.write()?;
    if output.len() > MAX_RETOPOLOGY_OUTPUT_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Retopology output exceeds the 128 MiB GLB limit.".into(),
        ));
    }
    Ok((output, report))
}

fn validate_retopology_glb_document(document: &Value) -> Result<(), CoreError> {
    if !array(document, "animations").is_empty() || !array(document, "skins").is_empty() {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support animated or skinned GLB assets.".into(),
        ));
    }
    if !array(document, "extensionsUsed").is_empty()
        || !array(document, "extensionsRequired").is_empty()
        || has_nonempty_extensions(document)
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support GLB extensions.".into(),
        ));
    }
    if !array(document, "textures").is_empty()
        || !array(document, "images").is_empty()
        || !array(document, "samplers").is_empty()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology is geometry-only and does not support textures or images.".into(),
        ));
    }

    let meshes = array(document, "meshes");
    if meshes.len() != 1 || array(&meshes[0], "primitives").len() != 1 {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires exactly one mesh with one primitive.".into(),
        ));
    }
    if meshes[0].get("weights").is_some() {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support mesh morph weights.".into(),
        ));
    }
    let nodes = array(document, "nodes");
    let scenes = array(document, "scenes");
    if nodes.len() != 1
        || nodes[0].get("mesh").and_then(Value::as_u64) != Some(0)
        || nodes[0].get("skin").is_some()
        || nodes[0].get("camera").is_some()
        || !array(&nodes[0], "children").is_empty()
        || ["matrix", "translation", "rotation", "scale"]
            .iter()
            .any(|transform| nodes[0].get(*transform).is_some())
        || scenes.len() != 1
        || array(&scenes[0], "nodes").len() != 1
        || array(&scenes[0], "nodes")[0].as_u64() != Some(0)
        || document.get("scene").and_then(Value::as_u64).unwrap_or(0) != 0
        || !array(document, "cameras").is_empty()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology requires one scene containing a single node that references mesh 0 with no node transform; bake transforms into vertex positions first.".into(),
        ));
    }

    let primitive = &meshes[0]["primitives"][0];
    if primitive.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4
        || primitive.get("targets").is_some()
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology supports static TRIANGLES primitives without morph targets.".into(),
        ));
    }
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    if attributes.len() != 1 || !attributes.contains_key("POSITION") {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts POSITION only; normals, UVs, colors, skinning, and custom attributes are not transferable.".into(),
        ));
    }

    let materials = array(document, "materials");
    if materials.len() > 1
        || primitive
            .get("material")
            .and_then(Value::as_u64)
            .is_some_and(|index| index as usize >= materials.len())
    {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts at most one supported untextured material.".into(),
        ));
    }
    if materials.iter().any(|material| {
        material.get("alphaMode").and_then(Value::as_str) == Some("BLEND")
            || contains_texture_reference(material)
    }) {
        return Err(CoreError::OperationUnavailable(
            "Retopology does not support textured or blended materials.".into(),
        ));
    }

    Ok(())
}

fn has_nonempty_extensions(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().any(|(key, value)| {
            (key == "extensions"
                && value
                    .as_object()
                    .is_some_and(|extensions| !extensions.is_empty()))
                || has_nonempty_extensions(value)
        }),
        Value::Array(values) => values.iter().any(has_nonempty_extensions),
        _ => false,
    }
}

fn contains_texture_reference(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().any(|(key, value)| {
            (key.ends_with("Texture") && !value.is_null()) || contains_texture_reference(value)
        }),
        Value::Array(values) => values.iter().any(contains_texture_reference),
        _ => false,
    }
}

fn generate_vertex_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<[f32; 3]>, CoreError> {
    let mut normals = vec![[0.0f64; 3]; positions.len()];
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let pa = positions[a].map(f64::from);
        let pb = positions[b].map(f64::from);
        let pc = positions[c].map(f64::from);
        let edge_a = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let edge_b = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let normal = [
            edge_a[1] * edge_b[2] - edge_a[2] * edge_b[1],
            edge_a[2] * edge_b[0] - edge_a[0] * edge_b[2],
            edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0],
        ];
        for vertex in [a, b, c] {
            for axis in 0..3 {
                normals[vertex][axis] += normal[axis];
            }
        }
    }
    normals
        .into_iter()
        .map(|normal| {
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            if !length.is_finite() || length <= 1.0e-30 {
                return Err(CoreError::OperationUnavailable(
                    "Retopology could not recompute a vertex normal.".into(),
                ));
            }
            Ok([
                (normal[0] / length) as f32,
                (normal[1] / length) as f32,
                (normal[2] / length) as f32,
            ])
        })
        .collect()
}

fn append_float_vec3_accessor(
    document: &mut Value,
    binary: &mut Vec<u8>,
    values: &[[f32; 3]],
    include_bounds: bool,
) -> Result<usize, CoreError> {
    pad_vec(binary, 0);
    let byte_offset = binary.len();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for value in values {
        if value.iter().any(|component| !component.is_finite()) {
            return Err(CoreError::OperationUnavailable(
                "Retopology produced non-finite vertex data.".into(),
            ));
        }
        for axis in 0..3 {
            min[axis] = min[axis].min(value[axis]);
            max[axis] = max[axis].max(value[axis]);
            binary.extend_from_slice(&value[axis].to_le_bytes());
        }
    }
    let byte_length = values
        .len()
        .checked_mul(12)
        .ok_or_else(|| CoreError::InvalidInput("Vertex buffer length overflowed.".into()))?;
    let views = document
        .get_mut("bufferViews")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| CoreError::InvalidInput("GLB bufferViews are missing.".into()))?;
    let view_index = views.len();
    views.push(json!({
        "buffer": 0,
        "byteOffset": byte_offset,
        "byteLength": byte_length,
        "byteStride": 12,
        "target": 34962
    }));
    let accessors = document
        .get_mut("accessors")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| CoreError::InvalidInput("GLB accessors are missing.".into()))?;
    let accessor_index = accessors.len();
    let mut accessor = json!({
        "bufferView": view_index,
        "byteOffset": 0,
        "componentType": 5126,
        "count": values.len(),
        "type": "VEC3"
    });
    if include_bounds {
        accessor["min"] = json!(min);
        accessor["max"] = json!(max);
    }
    accessors.push(accessor);
    Ok(accessor_index)
}

pub(crate) const COMPRESSED_GUIDANCE: &str =
    "Select an earlier uncompressed version in Version history or import an uncompressed GLB.";

fn compressed_geometry(document: &Value) -> bool {
    ["extensionsUsed", "extensionsRequired"]
        .iter()
        .flat_map(|key| array(document, key))
        .any(|extension| {
            matches!(
                extension.as_str(),
                Some(
                    "KHR_meshopt_compression"
                        | "EXT_meshopt_compression"
                        | "KHR_draco_mesh_compression"
                )
            )
        })
}

fn has_skins(document: &Value) -> bool {
    !array(document, "skins").is_empty()
        || array(document, "nodes")
            .iter()
            .any(|node| node.get("skin").is_some())
}

fn validate_static_glb(document: &Value) -> Result<(), CoreError> {
    if compressed_geometry(document) {
        return Err(CoreError::OperationUnavailable(format!(
            "Compressed GLB geometry cannot be edited. {COMPRESSED_GUIDANCE}"
        )));
    }
    if !array(document, "animations").is_empty() {
        return Err(CoreError::OperationUnavailable(
            "Animated GLB assets are not supported by this mesh operation.".into(),
        ));
    }
    if has_skins(document) {
        return Err(CoreError::OperationUnavailable(
            "Skinned GLB assets are not supported by this mesh operation.".into(),
        ));
    }
    for (mesh_index, mesh) in array(document, "meshes").iter().enumerate() {
        for (primitive_index, primitive) in array(mesh, "primitives").iter().enumerate() {
            if !array(primitive, "targets").is_empty() {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} has morph targets, which are not supported."
                )));
            }
            if primitive.get("extensions").is_some() {
                return Err(CoreError::OperationUnavailable(format!(
                    "Mesh {mesh_index} primitive {primitive_index} uses an extension that may encode vertex or index data; extension-bearing primitives are not supported."
                )));
            }
        }
    }
    Ok(())
}

fn validate_single_embedded_buffer(document: &Value, binary_len: usize) -> Result<(), CoreError> {
    let buffers = array(document, "buffers");
    if buffers.len() != 1 || buffers[0].get("uri").is_some() {
        return Err(CoreError::OperationUnavailable(
            "Mesh processing supports one embedded GLB buffer and does not resolve external URIs."
                .into(),
        ));
    }
    let declared = buffers[0]
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::InvalidInput("Embedded buffer byteLength is missing or invalid.".into())
        })? as usize;
    if declared > binary_len {
        return Err(CoreError::InvalidInput(
            "Embedded buffer is shorter than its declared byteLength.".into(),
        ));
    }
    Ok(())
}

fn decode_float_vectors(
    document: &Value,
    binary: &[u8],
    accessor_index: usize,
    expected_type: &str,
    semantic: &str,
) -> Result<Vec<Vec<f32>>, CoreError> {
    let accessor = array(document, "accessors")
        .get(accessor_index)
        .ok_or_else(|| CoreError::InvalidInput(format!("{semantic} accessor does not exist.")))?;
    if accessor.get("type").and_then(Value::as_str) != Some(expected_type)
        || accessor.get("sparse").is_some()
    {
        return Err(CoreError::OperationUnavailable(format!(
            "{semantic} accessor must be a non-sparse {expected_type}."
        )));
    }
    let component_type = accessor
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput(format!("{semantic} componentType is missing.")))?;
    let component_size = component_size(component_type)?;
    let dimensions = match expected_type {
        "VEC2" => 2usize,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => {
            return Err(CoreError::InvalidInput(
                "Unsupported vector accessor type.".into(),
            ));
        }
    };
    if component_type == 5125 {
        return Err(CoreError::OperationUnavailable(format!(
            "{semantic} cannot use unsigned-int components."
        )));
    }
    let view_index = accessor
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::OperationUnavailable(format!("{semantic} accessor has no bufferView."))
        })? as usize;
    let view = array(document, "bufferViews")
        .get(view_index)
        .ok_or_else(|| {
            CoreError::InvalidInput(format!("{semantic} references a missing bufferView."))
        })?;
    if view.get("buffer").and_then(Value::as_u64).unwrap_or(0) != 0 {
        return Err(CoreError::OperationUnavailable(format!(
            "{semantic} references a non-GLB buffer."
        )));
    }
    let count = accessor
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| CoreError::InvalidInput(format!("{semantic} count is missing.")))?
        as usize;
    let element_size = component_size * dimensions;
    let stride = view
        .get("byteStride")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(element_size);
    if stride < element_size || !stride.is_multiple_of(component_size) {
        return Err(CoreError::InvalidInput(format!(
            "{semantic} byteStride is invalid."
        )));
    }
    let view_offset = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let view_length = view
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CoreError::InvalidInput(format!("{semantic} bufferView byteLength is missing."))
        })? as usize;
    let view_end = view_offset
        .checked_add(view_length)
        .filter(|end| *end <= binary.len())
        .ok_or_else(|| {
            CoreError::InvalidInput(format!(
                "{semantic} bufferView exceeds the GLB binary chunk."
            ))
        })?;
    let start = view_offset
        .checked_add(
            accessor
                .get("byteOffset")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
        )
        .ok_or_else(|| CoreError::InvalidInput(format!("{semantic} byte offset overflowed.")))?;
    let normalized = accessor
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // Bound the allocation by the validated view, not by an untrusted count.
    let fits = count == 0
        || (count - 1)
            .checked_mul(stride)
            .and_then(|last| start.checked_add(last)?.checked_add(element_size))
            .is_some_and(|end| end <= view_end);
    if !fits {
        return Err(CoreError::InvalidInput(format!(
            "{semantic} accessor exceeds the GLB binary chunk."
        )));
    }
    let mut vectors = Vec::with_capacity(count);
    for vertex in 0..count {
        let offset = start + vertex * stride;
        let element = &binary[offset..offset + element_size];
        let mut vector = Vec::with_capacity(dimensions);
        for component in 0..dimensions {
            let part = &element[component * component_size..(component + 1) * component_size];
            vector.push(decode_component(part, component_type, normalized)?);
        }
        vectors.push(vector);
    }
    Ok(vectors)
}

fn decode_simplification_attributes(
    document: &Value,
    binary: &[u8],
    primitive: &Value,
    vertex_count: usize,
    guide_colors: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<String>), CoreError> {
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| CoreError::InvalidInput("Primitive attributes are missing.".into()))?;
    let mut streams: Vec<(&str, Vec<Vec<f32>>, f32)> = Vec::new();
    for (semantic, shape, weight) in [("NORMAL", "VEC3", 1.0f32), ("TEXCOORD_0", "VEC2", 25.0f32)] {
        let Some(index) = attributes.get(semantic).and_then(Value::as_u64) else {
            continue;
        };
        let values = decode_float_vectors(document, binary, index as usize, shape, semantic)?;
        if values.len() != vertex_count {
            return Err(CoreError::InvalidInput(format!(
                "{semantic} count does not match POSITION count."
            )));
        }
        streams.push((semantic, values, weight));
    }
    if guide_colors
        && let Some(values) = decode_vertex_colors(document, binary, attributes, vertex_count)
    {
        streams.push(("COLOR_0", values, 0.2));
    }
    let unguided = attributes
        .keys()
        .filter(|name| *name != "POSITION" && !streams.iter().any(|(used, ..)| name == used))
        .cloned()
        .collect();
    let stride = streams
        .iter()
        .map(|(_, values, _)| values.first().map(Vec::len).unwrap_or(0))
        .sum::<usize>();
    if stride == 0 {
        return Ok((Vec::new(), Vec::new(), unguided));
    }
    let mut flat = Vec::with_capacity(vertex_count * stride);
    let mut weights = Vec::with_capacity(stride);
    for (_, values, weight) in &streams {
        let components = values.first().map(Vec::len).unwrap_or(0);
        weights.extend(std::iter::repeat_n(*weight, components));
    }
    for vertex in 0..vertex_count {
        for (_, values, _) in &streams {
            flat.extend(values[vertex].iter().copied());
        }
    }
    Ok((flat, weights, unguided))
}

/// Vertex colors on a 0 to 1 scale, or `None` if the accessor is not a usable
/// color stream. Colors only guide the reduction, so they never stop it.
fn decode_vertex_colors(
    document: &Value,
    binary: &[u8],
    attributes: &Map<String, Value>,
    vertex_count: usize,
) -> Option<Vec<Vec<f32>>> {
    let index = attributes.get("COLOR_0")?.as_u64()? as usize;
    let accessor = array(document, "accessors").get(index)?;
    let shape = accessor.get("type")?.as_str()?;
    let normalized = accessor.get("normalized").and_then(Value::as_bool) == Some(true);
    let is_color = matches!(shape, "VEC3" | "VEC4")
        && match accessor.get("componentType")?.as_u64()? {
            5126 => !normalized,
            5121 | 5123 => normalized,
            _ => false,
        };
    is_color
        .then(|| decode_float_vectors(document, binary, index, shape, "COLOR_0").ok())?
        .filter(|values| values.len() == vertex_count)
}

fn decode_component(bytes: &[u8], component_type: u64, normalized: bool) -> Result<f32, CoreError> {
    let value = match component_type {
        5126 => f32::from_le_bytes(bytes.try_into().expect("4-byte float")),
        5120 => {
            let value = bytes[0] as i8;
            if normalized {
                (value as f32 / 127.0).max(-1.0)
            } else {
                value as f32
            }
        }
        5121 => {
            if normalized {
                bytes[0] as f32 / 255.0
            } else {
                bytes[0] as f32
            }
        }
        5122 => {
            let value = i16::from_le_bytes([bytes[0], bytes[1]]);
            if normalized {
                (value as f32 / 32767.0).max(-1.0)
            } else {
                value as f32
            }
        }
        5123 => {
            let value = u16::from_le_bytes([bytes[0], bytes[1]]);
            if normalized {
                value as f32 / 65535.0
            } else {
                value as f32
            }
        }
        _ => {
            return Err(CoreError::OperationUnavailable(format!(
                "Unsupported vertex attribute component type {component_type}."
            )));
        }
    };
    if !value.is_finite() {
        return Err(CoreError::InvalidInput(
            "Vertex attributes contain a non-finite value.".into(),
        ));
    }
    Ok(value)
}

fn component_size(component_type: u64) -> Result<usize, CoreError> {
    match component_type {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err(CoreError::OperationUnavailable(format!(
            "Unsupported accessor component type {component_type}."
        ))),
    }
}

fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn pad_vec(bytes: &mut Vec<u8>, padding: u8) {
    while !bytes.len().is_multiple_of(4) {
        bytes.push(padding);
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, CoreError> {
    let end = offset
        .checked_add(4)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| CoreError::InvalidInput("GLB header is truncated.".into()))?;
    Ok(u32::from_le_bytes(
        bytes[offset..end].try_into().expect("four-byte slice"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_png(width: u32, height: u32) -> Vec<u8> {
        test_png_with_dimensions(width, height)
    }

    fn append_jpeg_segment(bytes: &mut Vec<u8>, marker: u8, data: &[u8]) {
        bytes.extend_from_slice(&[0xff, marker]);
        bytes.extend_from_slice(&u16::try_from(data.len() + 2).unwrap().to_be_bytes());
        bytes.extend_from_slice(data);
    }

    fn minimal_jpeg(width: u16, height: u16) -> Vec<u8> {
        let mut bytes = vec![0xff, 0xd8];

        let mut quantization = vec![0u8; 65];
        quantization[1..].fill(1);
        append_jpeg_segment(&mut bytes, 0xdb, &quantization);

        let width_bytes = width.to_be_bytes();
        let height_bytes = height.to_be_bytes();
        append_jpeg_segment(
            &mut bytes,
            0xc0,
            &[
                8,
                height_bytes[0],
                height_bytes[1],
                width_bytes[0],
                width_bytes[1],
                1,
                1,
                0x11,
                0,
            ],
        );

        let bits = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut huffman = vec![0x00];
        huffman.extend_from_slice(&bits);
        huffman.push(0);
        huffman.push(0x10);
        huffman.extend_from_slice(&bits);
        huffman.push(0);
        append_jpeg_segment(&mut bytes, 0xc4, &huffman);

        append_jpeg_segment(&mut bytes, 0xda, &[1, 1, 0, 0, 63, 0]);
        bytes.extend_from_slice(&[0x3f, 0xff, 0xd9]);
        bytes
    }

    fn pack_glb(mut document: Value, mut binary: Vec<u8>) -> Vec<u8> {
        while !binary.len().is_multiple_of(4) {
            binary.push(0);
        }
        document["buffers"] = json!([{ "byteLength": binary.len() }]);
        let mut json_bytes = serde_json::to_vec(&document).unwrap();
        pad_vec(&mut json_bytes, b' ');
        let total_length = 12 + 8 + json_bytes.len() + 8 + binary.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(GLB_MAGIC);
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_length as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&JSON_CHUNK.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        glb.extend_from_slice(&BIN_CHUNK.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }

    fn triangle_list_glb(
        positions: &[[f32; 3]],
        indices: &[u16],
        alpha_mode: Option<&str>,
    ) -> Vec<u8> {
        let mut binary = Vec::new();
        for position in positions {
            for component in position {
                binary.extend_from_slice(&component.to_le_bytes());
            }
        }
        let index_offset = binary.len();
        for index in indices {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        let mut document = json!({
            "asset": { "version": "2.0" },
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": positions.len() * 12, "byteStride": 12, "target": 34962 },
                { "buffer": 0, "byteOffset": index_offset, "byteLength": indices.len() * 2, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": positions.len(), "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 }] }],
            "materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.5, 0.2, 1.0] } }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        if let Some(mode) = alpha_mode {
            document["materials"][0]["alphaMode"] = json!(mode);
        }
        pack_glb(document, binary)
    }

    fn tetrahedron_glb() -> Vec<u8> {
        let positions = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let indices = [0u16, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        let mut binary = Vec::new();
        for position in positions {
            for component in position {
                binary.extend_from_slice(&component.to_le_bytes());
            }
        }
        let index_offset = binary.len();
        for index in indices {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        pack_glb(
            json!({
                "asset": { "version": "2.0" },
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 12, "target": 34962 },
                    { "buffer": 0, "byteOffset": index_offset, "byteLength": 24, "target": 34963 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0] },
                    { "bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR", "min": [0], "max": [3] }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "mode": 4 }] }],
                "nodes": [{ "mesh": 0 }],
                "scenes": [{ "nodes": [0] }],
                "scene": 0
            }),
            binary,
        )
    }

    fn grid_glb(side: usize) -> Vec<u8> {
        let mut binary = Vec::new();
        let mut indices = Vec::<u16>::new();
        for y in 0..side {
            for x in 0..side {
                for value in [x as f32, 0.0, y as f32] {
                    binary.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let index_offset = binary.len();
        for y in 0..side - 1 {
            for x in 0..side - 1 {
                let a = (y * side + x) as u16;
                let b = a + 1;
                let c = a + side as u16;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        for index in indices {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        let position_bytes = side * side * 12;
        let index_count = (side - 1) * (side - 1) * 6;
        pack_glb(
            json!({
                "asset": { "version": "2.0" },
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": position_bytes, "byteStride": 12, "target": 34962 },
                    { "buffer": 0, "byteOffset": index_offset, "byteLength": index_count * 2, "target": 34963 }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": side * side, "type": "VEC3" },
                    { "bufferView": 1, "componentType": 5123, "count": index_count, "type": "SCALAR" }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 }] }],
                "materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.5, 0.2, 1.0] } }],
                "nodes": [{ "mesh": 0 }],
                "scenes": [{ "nodes": [0] }],
                "scene": 0
            }),
            binary,
        )
    }

    #[test]
    fn retopology_gate_accepts_a_minimal_untextured_tetrahedron() {
        let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        validate_retopology_glb_document(&glb.document).unwrap();
        validate_single_embedded_buffer(&glb.document, glb.binary.as_ref().unwrap().len()).unwrap();
    }

    #[test]
    fn retopology_gate_rejects_uvs_textures_extensions_and_extra_primitives() {
        let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        let mut document = glb.document.clone();
        document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = json!(2);
        assert!(validate_retopology_glb_document(&document).is_err());

        let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        let mut document = glb.document.clone();
        document["textures"] = json!([{}]);
        assert!(validate_retopology_glb_document(&document).is_err());

        let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        let mut document = glb.document.clone();
        document["nodes"][0]["translation"] = json!([2.0, 0.0, 0.0]);
        assert!(validate_retopology_glb_document(&document).is_err());

        let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        let mut document = glb.document.clone();
        document["nodes"][0]["extensions"] = json!({ "VENDOR_example": {} });
        assert!(validate_retopology_glb_document(&document).is_err());

        let glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        let mut document = glb.document.clone();
        document["meshes"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "mode": 4
            }));
        assert!(validate_retopology_glb_document(&document).is_err());
    }

    #[test]
    fn generated_vertex_normals_are_finite_and_unit_length() {
        let positions = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let indices = [0u32, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        let normals = generate_vertex_normals(&positions, &indices).unwrap();
        assert_eq!(normals.len(), positions.len());
        for normal in normals {
            assert!(normal.iter().all(|component| component.is_finite()));
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert!((length - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn recognizes_structurally_complete_png_and_jpeg_images() {
        let png = minimal_png(1, 1);
        let png_asset = inspect_asset("photo.png", &png).unwrap();
        assert_eq!(png_asset.kind, AssetKind::Image);
        assert_eq!(png_asset.mime_type, "image/png");

        let jpeg = minimal_jpeg(1, 1);
        let jpeg_asset = inspect_asset("photo.jpg", &jpeg).unwrap();
        assert_eq!(jpeg_asset.kind, AssetKind::Image);
        assert_eq!(jpeg_asset.mime_type, "image/jpeg");
    }

    #[test]
    fn rejects_truncated_or_corrupt_image_containers() {
        let png = minimal_png(1, 1);
        assert!(inspect_asset("truncated.png", &png[..PNG_SIGNATURE.len()]).is_err());
        assert!(inspect_asset("missing-iend.png", &png[..png.len() - 12]).is_err());

        let mut corrupt_png = png;
        corrupt_png[29] ^= 1;
        assert!(inspect_asset("corrupt.png", &corrupt_png).is_err());

        let jpeg = minimal_jpeg(1, 1);
        assert!(inspect_asset("truncated.jpg", &jpeg[..jpeg.len() - 2]).is_err());

        let mut trailing_jpeg = jpeg;
        trailing_jpeg.push(0);
        assert!(inspect_asset("trailing.jpg", &trailing_jpeg).is_err());
    }

    #[test]
    fn rejects_images_above_declared_size_and_pixel_limits() {
        assert!(validate_image_size(MAX_IMAGE_BYTES).is_ok());
        assert!(validate_image_size(MAX_IMAGE_BYTES + 1).is_err());
        assert!(validate_asset_size(MAX_ASSET_BYTES).is_ok());
        assert!(validate_asset_size(MAX_ASSET_BYTES + 1).is_err());

        assert!(inspect_asset("too-large.png", &minimal_png(16_000_001, 1)).is_err());
        assert!(inspect_asset("too-large.jpg", &minimal_jpeg(u16::MAX, u16::MAX)).is_err());
    }
    #[test]
    fn serialized_indices_never_use_primitive_restart_values() {
        for (last, expected) in [
            (254, 5121),
            (255, 5123),
            (256, 5123),
            (65534, 5123),
            (65535, 5125),
            (65536, 5125),
        ] {
            let mut document = json!({"bufferViews":[],"accessors":[]});
            let mut binary = Vec::new();
            let indices = [0, last, 1];
            let id = append_index_accessor(&mut document, &mut binary, &indices).unwrap();
            assert_eq!(document["accessors"][id]["componentType"], expected);
            let primitive = json!({"indices":id});
            assert_eq!(
                read_primitive_indices(&document, &binary, &primitive).unwrap(),
                indices
            );
        }
    }

    #[test]
    fn generation_requires_self_contained_meshes_even_when_import_can_inspect_them() {
        let original = tetrahedron_glb();
        validate_generated_glb(&original).unwrap();
        let mutations: &[fn(&mut GlbFile)] = &[
            |glb| glb.document["buffers"][0]["uri"] = json!("model.bin"),
            |glb| glb.document["images"] = json!([{"uri": "albedo.png"}]),
            |glb| glb.binary = None,
            |glb| glb.document["nodes"][0]["mesh"] = json!(1),
            |glb| glb.document["scenes"] = json!([{"nodes":[]}]),
            |glb| glb.document["scene"] = json!(4),
            |glb| glb.document["nodes"][0]["children"] = json!([88]),
            |glb| glb.binary.as_mut().unwrap()[48..].fill(0),
            |glb| glb.binary.as_mut().unwrap()[..48].fill(0),
            |glb| glb.document["images"] = json!([{"bufferView":0,"mimeType":"image/png"}]),
            |glb| glb.document["images"] = json!([{"uri":"data:image/jpeg;base64,AAAA"}]),
            |glb| glb.document["bufferViews"][0]["byteOffset"] = json!(u64::MAX),
            |glb| glb.document["accessors"][0]["count"] = json!(5),
            |glb| glb.binary.as_mut().unwrap()[48] = 4,
            |glb| glb.binary.as_mut().unwrap()[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
            |glb| glb.document["textures"] = json!([{"source": 0}]),
            |glb| glb.document["materials"] = json!([{"normalTexture":{"index":0}}]),
        ];
        for change in mutations {
            let mut glb = GlbFile::parse(&original).unwrap();
            change(&mut glb);
            let bytes = glb.write().unwrap();
            inspect_glb(&bytes).unwrap();
            assert!(validate_generated_glb(&bytes).is_err(), "{}", glb.document);
        }
    }

    #[test]
    fn generated_mesh_can_have_partial_degeneracy_nested_nodes_and_4k_textures() {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        glb.binary.as_mut().unwrap()[48..54].fill(0);
        glb.document["nodes"] = json!([{"children":[1]}, {"mesh":0}]);
        glb.document["scenes"] = json!([{"nodes":[0]}]);
        glb.document["images"] = json!([{"uri":format!("data:image/png;base64,{}",STANDARD.encode(minimal_png(4096,4096)))}]);
        validate_generated_glb(&glb.write().unwrap()).unwrap();
        glb.document["nodes"][0]["children"] = json!([0]);
        assert!(validate_generated_glb(&glb.write().unwrap()).is_err());
    }

    #[test]
    fn generation_accepts_inline_nonindexed_and_meshopt_geometry() {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        glb.document["meshes"][0]["primitives"][0]
            .as_object_mut()
            .unwrap()
            .remove("indices");
        glb.document["accessors"][0]["count"] = json!(3);
        glb.document["buffers"][0]["uri"] = json!(format!(
            "data:application/octet-stream;base64,{}",
            STANDARD.encode(glb.binary.take().unwrap())
        ));
        validate_generated_glb(&glb.write().unwrap()).unwrap();
        let (compressed, _) = compress_mesh_glb(&grid_glb(32)).unwrap();
        assert_eq!(
            validate_generated_glb(&compressed).unwrap().metadata["compressed"],
            true
        );
    }

    #[test]
    fn inspection_marks_skin_and_morph_restrictions_for_submission() {
        let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        glb.document["nodes"][0]["skin"] = json!(0);
        glb.document["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION":0}]);
        let metadata = inspect_glb(&glb.write().unwrap()).unwrap().metadata;
        assert_eq!(metadata["has_skins"], true);
        assert_eq!(metadata["has_morph_targets"], true);
    }

    #[test]
    fn parses_glb_and_counts_triangle_indices() {
        let bytes = grid_glb(2);
        let descriptor = inspect_asset("grid.glb", &bytes).unwrap();
        assert_eq!(descriptor.kind, AssetKind::Mesh);
        assert_eq!(descriptor.metadata["triangles"], 2);
    }

    #[test]
    fn meshoptimizer_reduces_a_mesh_and_preserves_material_metadata() {
        let original = grid_glb(12);
        let (reduced, report) = simplify_glb(&original, 80, 1.0).unwrap();
        let descriptor = inspect_asset("reduced.glb", &reduced).unwrap();
        assert!(report.triangles_after <= 80);
        assert_eq!(descriptor.metadata["triangles"], report.triangles_after);
        assert_eq!(descriptor.metadata["material_count"], 1);
        let parsed = GlbFile::parse(&reduced).unwrap();
        assert_eq!(parsed.document["meshes"][0]["primitives"][0]["material"], 0);
        assert_eq!(
            parsed.document["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0],
            0.8
        );
    }

    #[test]
    fn meshoptimizer_simplifies_normals_and_uvs_without_changing_the_streams() {
        let side = 12usize;
        let mut glb = GlbFile::parse(&grid_glb(side)).unwrap();
        let binary = glb.binary.as_mut().unwrap();
        for (semantic, shape, size) in [("NORMAL", "VEC3", 12), ("TEXCOORD_0", "VEC2", 8)] {
            let offset = binary.len();
            for y in 0..side {
                for x in 0..side {
                    if semantic == "NORMAL" {
                        for value in [0.0f32, 1.0, 0.0] {
                            binary.extend_from_slice(&value.to_le_bytes());
                        }
                    } else {
                        for value in [x as f32 / (side - 1) as f32, y as f32 / (side - 1) as f32] {
                            binary.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
            let views = glb.document["bufferViews"].as_array_mut().unwrap();
            let view = views.len();
            views.push(json!({
                "buffer": 0, "byteOffset": offset, "byteLength": side * side * size,
                "byteStride": size, "target": 34962
            }));
            let accessors = glb.document["accessors"].as_array_mut().unwrap();
            let accessor = accessors.len();
            accessors.push(json!({
                "bufferView": view, "componentType": 5126, "count": side * side, "type": shape
            }));
            glb.document["meshes"][0]["primitives"][0]["attributes"][semantic] = json!(accessor);
        }
        let original = pack_glb(glb.document.clone(), binary.clone());
        let (reduced, report) = simplify_glb(&original, 80, 1.0).unwrap();
        let parsed = GlbFile::parse(&reduced).unwrap();
        assert!(report.triangles_after < report.triangles_before);
        assert_eq!(
            parsed.document["meshes"][0]["primitives"][0]["attributes"],
            glb.document["meshes"][0]["primitives"][0]["attributes"]
        );
        for id in [0, 2, 3] {
            let before = &glb.document["bufferViews"][id];
            let after = &parsed.document["bufferViews"][id];
            let len = before["byteLength"].as_u64().unwrap() as usize;
            assert_eq!(before["byteLength"], after["byteLength"]);
            let old = before["byteOffset"].as_u64().unwrap() as usize;
            let new = after["byteOffset"].as_u64().unwrap() as usize;
            assert_eq!(
                &parsed.binary.as_ref().unwrap()[new..new + len],
                &binary[old..old + len]
            );
        }
    }

    /// A flat grid with an RGBA8 vertex color for each cell corner.
    fn colored_grid_glb(side: usize, color: impl Fn(usize, usize) -> [u8; 4]) -> GlbFile {
        let mut glb = GlbFile::parse(&grid_glb(side)).unwrap();
        let colors: Vec<_> = (0..side * side)
            .flat_map(|vertex| color(vertex % side, vertex / side))
            .collect();
        let accessor = append_vertex_stream(&mut glb, &colors, 4);
        accessor["normalized"] = json!(true);
        accessor["componentType"] = json!(5121);
        accessor["type"] = json!("VEC4");
        glb.document["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(2);
        glb
    }

    fn append_vertex_stream<'a>(
        glb: &'a mut GlbFile,
        bytes: &[u8],
        element_size: usize,
    ) -> &'a mut Value {
        let binary = glb.binary.as_mut().unwrap();
        let offset = binary.len();
        binary.extend_from_slice(bytes);
        glb.document["buffers"][0]["byteLength"] = json!(binary.len());
        let views = glb.document["bufferViews"].as_array_mut().unwrap();
        views.push(json!({
            "buffer": 0, "byteOffset": offset, "byteLength": bytes.len(),
            "byteStride": element_size, "target": 34962
        }));
        let view = views.len() - 1;
        let accessors = glb.document["accessors"].as_array_mut().unwrap();
        accessors.push(json!({ "bufferView": view, "count": bytes.len() / element_size }));
        accessors.last_mut().unwrap()
    }

    #[test]
    fn simplification_keeps_vertex_color_boundaries() {
        let side = 33;
        let is_red = |x: usize| x < 16;
        let original = colored_grid_glb(side, |x, _| {
            if is_red(x) {
                [255, 0, 0, 255]
            } else {
                [255; 4]
            }
        });
        let (output, report) = simplify_glb(&original.write().unwrap(), 200, 0.02).unwrap();
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);

        // Only the column of cells between the two colors may blend them.
        let output = GlbFile::parse(&output).unwrap();
        let primitive = &output.document["meshes"][0]["primitives"][0];
        let binary = output.binary.as_ref().unwrap();
        let blended_area: f32 = read_primitive_indices(&output.document, binary, primitive)
            .unwrap()
            .chunks_exact(3)
            .map(|face| [face[0], face[1], face[2]].map(|index| index as usize))
            .filter(|face| {
                let red = face.map(|index| is_red(index % side));
                red.contains(&true) && red.contains(&false)
            })
            .map(|face| {
                let [a, b, c] = face.map(|index| ((index % side) as f32, (index / side) as f32));
                ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() / 2.0
            })
            .sum();
        assert_eq!(blended_area, (side - 1) as f32);
    }

    #[test]
    fn simplification_reports_attributes_that_did_not_guide_it() {
        // Colors with no coherent regions cannot stay within the tolerance.
        // They must not make a reachable triangle limit fail.
        let noise = colored_grid_glb(33, |x, y| {
            [(x * 97 + y * 57) as u8, (x * 31 + y * 211) as u8, 0, 255]
        });
        let (_, report) = simplify_glb(&noise.write().unwrap(), 140, 0.001).unwrap();
        assert!(report.triangles_after <= 140);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains(": COLOR_0."));

        let mut glb = colored_grid_glb(12, |_, _| [255; 4]);
        let accessor = append_vertex_stream(&mut glb, &[0; 12 * 12 * 8], 8);
        accessor["componentType"] = json!(5126);
        accessor["type"] = json!("VEC2");
        // Integer colors have no defined scale, so they cannot be weighed.
        glb.document["accessors"][2]["normalized"] = json!(false);
        glb.document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(3);
        let (_, report) = simplify_glb(&glb.write().unwrap(), 80, 1.0).unwrap();
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains(": COLOR_0, TEXCOORD_1."));
    }

    #[test]
    fn oversized_accessor_count_is_rejected_before_allocation() {
        let mut glb = GlbFile::parse(&grid_glb(4)).unwrap();
        for count in [17u64, 1 << 52, u64::MAX] {
            glb.document["accessors"][0]["count"] = json!(count);
            let bytes = glb.write().unwrap();
            for result in [
                cleanup_glb(&bytes).map(|_| ()),
                optimize_render_glb(&bytes, 1.05).map(|_| ()),
                simplify_glb(&bytes, 4, 1.0).map(|_| ()),
            ] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("exceeds the GLB binary chunk"), "{error}");
            }
        }
    }

    #[test]
    fn unsupported_untextured_retopology_input_explains_both_checks() {
        let mut glb = GlbFile::parse(&tetrahedron_glb()).unwrap();
        glb.document["nodes"][0]["scale"] = json!([2.0, 2.0, 2.0]);
        let error = crate::quadriflow_preflight_glb(&glb.write().unwrap(), Default::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("TEXCOORD_0"), "{error}");
        assert!(
            error.contains("bake transforms into vertex positions"),
            "{error}"
        );
    }

    #[test]
    fn gltf_export_tolerates_missing_buffer_and_extension_lists() {
        let glb = GlbFile {
            document: json!([]),
            binary: Some(vec![0; 4]),
            other_chunks: Vec::new(),
        };
        let error = export_embedded_gltf(glb.write().unwrap()).unwrap_err();
        assert!(matches!(error, CoreError::InvalidInput(_)));

        // Meshopt data with an uncompressed fallback is used but not required.
        let (compressed, _) = compress_mesh_glb(&grid_glb(12)).unwrap();
        let mut glb = GlbFile::parse(&compressed).unwrap();
        glb.document
            .as_object_mut()
            .unwrap()
            .remove("extensionsRequired");
        let restored = prepare_blender_glb(glb.write().unwrap()).unwrap();
        let restored = GlbFile::parse(&restored).unwrap();
        assert!(restored.document.get("extensionsRequired").is_none());
    }

    #[test]
    fn consecutive_mesh_edits_reuse_dedicated_index_views() {
        let original = grid_glb(16);
        let (first, _) = simplify_glb(&original, 250, 0.1).unwrap();
        let (optimized, _) = optimize_render_glb(&first, 1.05).unwrap();
        let (second, _) = simplify_glb(&optimized, 130, 0.1).unwrap();
        assert!(first.len() < original.len());
        assert_eq!(optimized.len(), first.len());
        assert!(second.len() < optimized.len());
        for bytes in [first, optimized, second] {
            let glb = GlbFile::parse(&bytes).unwrap();
            assert_eq!(array(&glb.document, "accessors").len(), 2);
            assert_eq!(array(&glb.document, "bufferViews").len(), 2);
            assert_eq!(glb.document["accessors"][1]["componentType"], 5123);
        }
    }

    #[test]
    fn index_rewrite_preserves_shared_and_opaque_references() {
        for alias in ["primitive", "view", "overlap", "image", "extension"] {
            let mut glb = GlbFile::parse(&grid_glb(4)).unwrap();
            let original = glb.binary.clone().unwrap();
            let doc = &mut glb.document;
            match alias {
                "primitive" => {
                    let other = doc["meshes"][0]["primitives"][0].clone();
                    doc["meshes"][0]["primitives"]
                        .as_array_mut()
                        .unwrap()
                        .push(other);
                }
                "view" => {
                    let other = doc["accessors"][1].clone();
                    doc["accessors"].as_array_mut().unwrap().push(other);
                }
                "overlap" => {
                    let other = doc["bufferViews"][1].clone();
                    doc["bufferViews"].as_array_mut().unwrap().push(other);
                }
                "image" => doc["images"] = json!([{"bufferView":1}]),
                _ => doc["extensions"] = json!({"CUSTOM_index":{"accessor":1}}),
            }
            glb.rewrite_indices(vec![(0, 0, vec![2, 1, 0])]).unwrap();
            assert_eq!(
                glb.document["meshes"][0]["primitives"][0]["indices"],
                if alias == "view" { 3 } else { 2 }
            );
            assert_eq!(&glb.binary.unwrap()[..original.len()], original);
        }
    }

    #[test]
    fn simplify_rejects_zero_limit() {
        let original = grid_glb(4);
        let error = simplify_glb(&original, 0, 0.1).unwrap_err();
        assert!(error.to_string().contains("greater than zero"));
    }

    #[test]
    fn simplify_returns_no_output_when_locked_borders_prevent_meeting_the_limit() {
        let error = simplify_glb(&grid_glb(2), 1, 1.0).unwrap_err();
        assert!(matches!(error, CoreError::OperationUnavailable(_)));
        assert!(error.to_string().contains("1-triangle limit"));
        assert!(error.to_string().contains("reached 2"));
    }

    #[test]
    fn simplify_redistributes_the_budget_to_keep_a_constrained_primitive() {
        let mut glb = GlbFile::parse(&grid_glb(12)).unwrap();
        let mut rigid_indices = Vec::new();
        for row in (0..12).step_by(2) {
            for column in (0..12).step_by(2) {
                let first = row * 12 + column;
                rigid_indices.extend([first, first + 12, first + 1]);
            }
        }
        let binary = glb.binary.as_mut().unwrap();
        let accessor = append_index_accessor(&mut glb.document, binary, &rigid_indices).unwrap();
        glb.document["meshes"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .push(json!({"attributes": {"POSITION": 0}, "indices": accessor, "material": 0}));
        glb.document["buffers"][0]["byteLength"] = json!(binary.len());
        let original = glb.write().unwrap();

        let (output, report) = simplify_glb(&original, 90, 0.001).unwrap();
        assert_eq!(report.triangles_before, 278);
        assert!(report.triangles_after <= 90);
        assert_eq!(report.optimized_primitives, 1);
        let parsed = GlbFile::parse(&output).unwrap();
        assert_eq!(
            parsed.document["meshes"][0]["primitives"][1]["indices"],
            accessor
        );
        assert_eq!(
            inspect_asset("output.glb", &output).unwrap().metadata["triangles"],
            report.triangles_after
        );
        assert!(
            simplify_glb(&original, 1, 1.0)
                .unwrap_err()
                .to_string()
                .contains("minimum of 2")
        );
    }

    #[test]
    fn rejects_bad_lengths_json_and_animation() {
        let mut bytes = grid_glb(2);
        bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert!(inspect_asset("bad.glb", &bytes).is_err());
        assert!(GlbFile::parse(b"glTF").is_err());
        let mut animated = GlbFile::parse(&grid_glb(2)).unwrap();
        animated.document["animations"] = json!([{}]);
        let animated_bytes = animated.write().unwrap();
        assert!(
            simplify_glb(&animated_bytes, 1, 0.1)
                .unwrap_err()
                .to_string()
                .contains("Animated")
        );
    }
    #[test]
    fn cleanup_removes_degenerate_and_same_winding_duplicate_faces_only() {
        let original = triangle_list_glb(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0],
            ],
            &[
                0, 2, 1, // valid
                0, 2, 1, // duplicate same winding
                1, 2, 0, // opposite winding retained
                0, 1, 3, // exact zero-area
                0, 0, 2, // repeated index
            ],
            None,
        );
        let (cleaned, report) = cleanup_glb(&original).unwrap();
        assert_eq!(report.triangles_before, 5);
        assert_eq!(report.triangles_after, 2);
        assert_eq!(report.duplicate_triangles_removed, 1);
        assert_eq!(report.zero_area_triangles_removed, 1);
        assert_eq!(report.repeated_index_triangles_removed, 1);
        assert_eq!(report.simplified_triangles_removed, 0);
        let glb = GlbFile::parse(&cleaned).unwrap();
        let indices = read_primitive_indices(
            &glb.document,
            glb.binary.as_ref().unwrap(),
            &glb.document["meshes"][0]["primitives"][0],
        )
        .unwrap();
        assert_eq!(indices.len(), 6);
    }

    #[test]
    fn retopology_cleanup_keeps_the_face_that_matches_its_neighbors() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let closed = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        for indices in [
            [&[0, 1, 2][..], &closed].concat(),
            [&closed[..], &[0, 1, 2]].concat(),
        ] {
            let source = triangle_list_glb(&positions, &indices, None);
            let options = crate::QuadRetopologyOptions::default();
            assert!(crate::quadriflow_preflight_glb(&source, options).is_err());
            let (cleaned, report) = cleanup_glb_with_options(
                &source,
                MeshCleanupOptions {
                    for_retopology: true,
                },
            )
            .unwrap();
            assert_eq!(report.duplicate_triangles_removed, 1);
            assert_eq!(report.simplified_triangles_removed, 0);
            let (_, cleaned_indices) = extract_retopology_geometry(&cleaned).unwrap();
            assert_eq!(cleaned_indices, closed.map(u32::from));
            assert!(crate::quadriflow_preflight_glb(&cleaned, options).is_ok());
        }
    }

    #[test]
    fn retopology_cleanup_preserves_duplicates_without_winding_evidence() {
        let source = triangle_list_glb(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[0, 1, 2, 0, 2, 1],
            None,
        );
        let (cleaned, report) = cleanup_glb_with_options(
            &source,
            MeshCleanupOptions {
                for_retopology: true,
            },
        )
        .unwrap();
        assert_eq!(report.duplicate_triangles_removed, 0);
        assert_eq!(cleaned, source);
    }

    #[test]
    fn cleanup_simplifies_redundant_faces_without_a_triangle_target() {
        let original = grid_glb(12);
        let (output, report) = cleanup_glb(&original).unwrap();
        assert!(report.simplified_triangles_removed > 0);
        assert_eq!(
            report.triangles_after + report.simplified_triangles_removed,
            242
        );
        assert_eq!(report.modified_primitives, 1);
        let parsed = GlbFile::parse(&output).unwrap();
        let source = GlbFile::parse(&original).unwrap();
        assert_eq!(parsed.document["materials"], source.document["materials"]);
        assert_eq!(
            parsed.document["accessors"][0],
            source.document["accessors"][0]
        );
        assert_eq!(
            inspect_asset("output.glb", &output).unwrap().metadata["triangles"],
            report.triangles_after
        );
    }

    #[test]
    fn cleanup_preserves_detail_and_skips_order_dependent_or_unmeasured_appearance() {
        let curved = tetrahedron_glb();
        let mut blended = GlbFile::parse(&grid_glb(12)).unwrap();
        blended.document["materials"][0]["alphaMode"] = json!("BLEND");
        let mut custom = GlbFile::parse(&grid_glb(12)).unwrap();
        custom.document["meshes"][0]["primitives"][0]["attributes"]["_CUSTOM"] = json!(0);
        for original in [curved, blended.write().unwrap(), custom.write().unwrap()] {
            let (output, report) = cleanup_glb(&original).unwrap();
            assert_eq!(output, original);
            assert_eq!(report.simplified_triangles_removed, 0);
            assert_eq!(report.modified_primitives, 0);
        }
    }

    #[test]
    fn render_optimization_preserves_triangle_count_and_translucent_order() {
        let opaque = grid_glb(12);
        let (optimized, report) = optimize_render_glb(&opaque, 1.05).unwrap();
        assert_eq!(report.triangles, 242);
        assert_eq!(report.processed_primitives, 1);
        assert_eq!(report.skipped_translucent_primitives, 0);
        assert_eq!(
            inspect_asset("optimized.glb", &optimized).unwrap().metadata["triangles"],
            242
        );

        let blended = triangle_list_glb(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            &[0, 1, 2],
            Some("BLEND"),
        );
        let (unchanged, blended_report) = optimize_render_glb(&blended, 1.05).unwrap();
        assert_eq!(unchanged, blended);
        assert_eq!(blended_report.processed_primitives, 0);
        assert_eq!(blended_report.skipped_translucent_primitives, 1);
    }

    #[test]
    fn meshopt_compression_is_required_and_reduces_a_static_glb() {
        let original = grid_glb(12);
        let (compressed, report) = compress_mesh_glb(&original).unwrap();
        assert!(compressed.len() < original.len());
        assert_eq!(
            inspect_glb(&compressed).unwrap().metadata["compressed"],
            true
        );
        assert!(
            cleanup_glb(&compressed)
                .unwrap_err()
                .to_string()
                .contains(COMPRESSED_GUIDANCE)
        );
        assert_eq!(report.extension, "KHR_meshopt_compression");
        assert!(report.extension_required);
        assert!(report.compressed_buffer_views > 0);
        let glb = GlbFile::parse(&compressed).unwrap();
        assert_eq!(glb.document["buffers"].as_array().unwrap().len(), 2);
        let buffers = array(&glb.document, "buffers");
        let fallback_buffer = &buffers[1];
        assert!(fallback_buffer.get("uri").is_none());
        assert_eq!(
            fallback_buffer["extensions"]["KHR_meshopt_compression"]["fallback"].as_bool(),
            Some(true)
        );
        let compressed_views = array(&glb.document, "bufferViews");
        let mut fallback_view_end = 0u64;
        for view in compressed_views {
            if view.get("buffer").and_then(Value::as_u64) == Some(1) {
                assert!(
                    view.get("extensions")
                        .and_then(|extensions| extensions.get("KHR_meshopt_compression"))
                        .is_some(),
                    "every fallback bufferView must have a compressed representation"
                );
                let end =
                    view["byteOffset"].as_u64().unwrap_or(0) + view["byteLength"].as_u64().unwrap();
                fallback_view_end = fallback_view_end.max(end);
            }
        }
        assert!(fallback_buffer["byteLength"].as_u64().unwrap() >= fallback_view_end);
        assert!(
            array(&glb.document, "extensionsRequired")
                .iter()
                .any(|extension| extension.as_str() == Some("KHR_meshopt_compression"))
        );
        let original_glb = GlbFile::parse(&original).unwrap();
        let original_binary = original_glb.binary.as_ref().unwrap();
        let original_indices = read_primitive_indices(
            &original_glb.document,
            original_binary,
            &original_glb.document["meshes"][0]["primitives"][0],
        )
        .unwrap();
        let compressed_views = array(&glb.document, "bufferViews")
            .iter()
            .enumerate()
            .filter_map(|(view_index, view)| {
                Some((
                    view_index,
                    view.get("extensions")?.get("KHR_meshopt_compression")?,
                ))
            })
            .collect::<Vec<_>>();
        assert!(!compressed_views.is_empty());
        for (view_index, extension) in compressed_views {
            let start = extension["byteOffset"].as_u64().unwrap() as usize;
            let length = extension["byteLength"].as_u64().unwrap() as usize;
            let compressed_data = &glb.binary.as_ref().unwrap()[start..start + length];
            let count = extension["count"].as_u64().unwrap() as usize;
            match extension["mode"].as_str().unwrap() {
                "ATTRIBUTES" => {
                    assert_eq!(extension["byteStride"].as_u64(), Some(12));
                    let decoded =
                        meshopt::decode_vertex_buffer::<[u8; 12]>(compressed_data, count).unwrap();
                    let (source_offset, source_length) = buffer_view_range(
                        &original_glb.document,
                        view_index,
                        original_binary.len(),
                    )
                    .unwrap();
                    let decoded_bytes = decoded
                        .iter()
                        .flat_map(|record| record.iter().copied())
                        .collect::<Vec<_>>();
                    assert_eq!(
                        decoded_bytes,
                        original_binary[source_offset..source_offset + source_length]
                    );
                }
                "TRIANGLES" => {
                    let decoded = match extension["byteStride"].as_u64().unwrap() {
                        2 => meshopt::decode_index_buffer::<u16>(compressed_data, count)
                            .unwrap()
                            .into_iter()
                            .map(u32::from)
                            .collect::<Vec<_>>(),
                        4 => meshopt::decode_index_buffer::<u32>(compressed_data, count).unwrap(),
                        stride => panic!("unexpected meshopt index stride {stride}"),
                    };
                    assert_eq!(decoded, original_indices);
                }
                mode => panic!("unexpected meshopt compression mode {mode}"),
            }
        }
    }

    #[test]
    fn compression_rejects_a_payload_too_small_to_save_space() {
        let original = grid_glb(2);
        assert!(compress_mesh_glb(&original).is_err());
    }

    #[test]
    fn blender_export_reconstructs_meshopt_views_without_changing_accessors() {
        let original = grid_glb(12);
        assert_eq!(prepare_blender_glb(original.clone()).unwrap(), original);
        let (compressed, _) = compress_mesh_glb(&original).unwrap();
        let restored = prepare_blender_glb(compressed).unwrap();
        let original = GlbFile::parse(&original).unwrap();
        let restored = GlbFile::parse(&restored).unwrap();
        assert!(restored.document.get("extensionsRequired").is_none());
        assert_eq!(array(&restored.document, "buffers").len(), 1);
        assert_eq!(
            original.document["accessors"],
            restored.document["accessors"]
        );
        assert_eq!(original.document["meshes"], restored.document["meshes"]);
        let original_bytes = original.binary.unwrap();
        let restored_bytes = restored.binary.unwrap();
        for index in 0..array(&original.document, "bufferViews").len() {
            let (original_offset, original_size) =
                buffer_view_range(&original.document, index, original_bytes.len()).unwrap();
            let (restored_offset, restored_size) =
                buffer_view_range(&restored.document, index, restored_bytes.len()).unwrap();
            assert_eq!(original_size, restored_size);
            assert_eq!(
                original_bytes[original_offset..original_offset + original_size],
                restored_bytes[restored_offset..restored_offset + restored_size],
            );
        }
    }

    #[test]
    fn blender_export_rejects_external_references_and_invalid_meshopt_sizes() {
        let original = grid_glb(12);
        let mut glb = GlbFile::parse(&original).unwrap();
        glb.document["images"] = json!([{"uri": "../outside.png"}]);
        assert!(matches!(
            prepare_blender_glb(glb.write().unwrap()),
            Err(CoreError::OperationUnavailable(_)),
        ));
        let (compressed, _) = compress_mesh_glb(&original).unwrap();
        let mut glb = GlbFile::parse(&compressed).unwrap();
        let view = glb.document["bufferViews"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|view| view["extensions"].get("KHR_meshopt_compression").is_some())
            .unwrap();
        view["extensions"]["KHR_meshopt_compression"]["count"] = json!(u64::MAX);
        assert!(matches!(
            prepare_blender_glb(glb.write().unwrap()),
            Err(CoreError::InvalidInput(_)),
        ));
        let mut glb = GlbFile::parse(&compressed).unwrap();
        glb.document["bufferViews"][0]["byteLength"] = json!(MAX_ASSET_BYTES + 1);
        assert!(matches!(
            prepare_blender_glb(glb.write().unwrap()),
            Err(CoreError::OperationUnavailable(_)),
        ));
    }
}
