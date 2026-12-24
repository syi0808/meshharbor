//! Selective xatlas integration for safe, static GLB UV atlas rebaking.
//!
//! This operation does not simplify geometry or transfer appearance between
//! different meshes. It unwraps one supported, already textured primitive,
//! duplicates its vertex streams through xatlas' source-vertex map, and
//! rebakes its embedded base-color and metallic/roughness maps from the same
//! mesh's existing `TEXCOORD_0`.

pub mod glb;

pub use meshharbor_xatlas_sys::SurfaceIndex;

use glb::{
    ARRAY_BUFFER, Accessor, AccessorError, GlbError, GlbFile, MissingArray, UNSIGNED_INT,
    UNSIGNED_SHORT, append_indices, append_positions, append_vectors, append_view, bounds,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, error::Error, fmt};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MAX_VERTICES: usize = 5_000_000;
const MAX_INDICES: usize = 15_000_000;
const MAX_PNG_BYTES: usize = 128 * 1024 * 1024;
const CHART_COORDINATE_EXTENT: f64 = 1024.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AtlasBakeError {
    InvalidInput(String),
    Unsupported(String),
    Native(String),
    Output(String),
}

impl fmt::Display for AtlasBakeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "Invalid GLB: {message}"),
            Self::Unsupported(message) => write!(
                formatter,
                "Atlas baking is not supported for this asset: {message}"
            ),
            Self::Native(message) => write!(formatter, "Atlas generation failed: {message}"),
            Self::Output(message) => write!(formatter, "Could not encode atlas GLB: {message}"),
        }
    }
}

impl Error for AtlasBakeError {}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct AtlasBakeOptions {
    /// xatlas packing resolution hint. Actual atlas dimensions may differ.
    pub resolution: u32,
    /// Number of atlas texels reserved for each chart's filtering gutter.
    pub padding: u32,
}

impl Default for AtlasBakeOptions {
    fn default() -> Self {
        Self {
            resolution: 1024,
            padding: 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AtlasBakeReport {
    pub source_triangles: u64,
    pub output_triangles: u64,
    #[serde(default)]
    pub zero_area_triangles_removed: u64,
    pub source_vertices: u64,
    pub output_vertices: u64,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub chart_count: u32,
    pub covered_texels: u64,
    pub gutter_texels: u64,
    pub preserved_attributes: Vec<String>,
    pub rebaked_maps: Vec<String>,
    pub warnings: Vec<String>,
}

/// Geometry and UV streams from the narrow texture-projection source format.
/// The caller may pass these positions and indices to a geometry-only remesher.
#[derive(Debug, Clone)]
pub struct ProjectionSourceMesh {
    pub positions: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectedMeshBakeReport {
    pub source_triangles: u64,
    pub target_triangles: u64,
    pub output_triangles: u64,
    pub output_vertices: u64,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub chart_count: u32,
    pub covered_texels: u64,
    pub gutter_texels: u64,
    pub projection_attempted_texels: u64,
    pub projection_covered_texels: u64,
    pub projection_coverage: f32,
    pub ambiguous_texels: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection_infilled_texels: Option<u64>,
    pub maximum_projection_distance: f32,
    pub projection_distance_limit: f32,
    pub rebaked_maps: Vec<String>,
    pub warnings: Vec<String>,
}

/// Target geometry with a new atlas and projected base-color/metallic-roughness
/// maps. The result is not a texture-quality certification.
#[derive(Debug, Clone)]
pub struct ProjectedMeshBake {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub base_color_png: Vec<u8>,
    pub metallic_roughness_png: Vec<u8>,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub double_sided: bool,
    pub report: ProjectedMeshBakeReport,
}

/// Generate atlas UVs and rebake the supported embedded PBR textures.
///
/// Static attributes other than `TEXCOORD_0` are duplicated byte-for-byte via
/// xatlas' xref map. Zero-area triangles are omitted, but atlas charting does
/// not otherwise change the surface. Meshoptimizer simplification is separate.
pub fn bake_glb(
    bytes: &[u8],
    options: AtlasBakeOptions,
) -> Result<(Vec<u8>, AtlasBakeReport), AtlasBakeError> {
    validate_options(options)?;
    let mut glb = Glb::parse(bytes)?;
    let snapshot = validate_supported(&glb.document)?;
    let (mr_texture, mr_image) = snapshot.required_mr()?;

    let vertices = snapshot.source_vertices;
    let positions = glb.floats::<3>(snapshot.position_accessor, "POSITION", vertices)?;
    let source_uv = glb.floats::<2>(snapshot.uv_accessor, "TEXCOORD_0", vertices)?;
    let normals = snapshot
        .normal_accessor
        .map(|accessor| glb.floats::<3>(accessor, "NORMAL", vertices))
        .transpose()?;

    let mut indices = if let Some(index_accessor) = snapshot.index_accessor {
        glb.indices(index_accessor)?
    } else {
        (0..u32::try_from(snapshot.source_vertices).map_err(|_| invalid("too many vertices"))?)
            .collect()
    };
    if indices.is_empty() || !indices.len().is_multiple_of(3) || indices.len() > MAX_INDICES {
        return Err(AtlasBakeError::InvalidInput(
            "the primitive must contain a bounded, non-empty triangle index stream".into(),
        ));
    }
    if indices
        .iter()
        .any(|index| *index as usize >= snapshot.source_vertices)
    {
        return Err(invalid("an index points outside the POSITION accessor"));
    }

    let source_triangles = indices.len() / 3;
    let chart_positions = prepare_chart_mesh(&positions, &mut indices)?;
    let zero_area_triangles_removed = source_triangles - indices.len() / 3;
    let base_png = glb.png(snapshot.base_image)?;
    let mr_png = glb.png(mr_image)?;
    let native = meshharbor_xatlas_sys::unwrap_and_bake(
        meshharbor_xatlas_sys::AtlasInput {
            positions: &chart_positions,
            normals: normals.as_deref(),
            original_uv: &source_uv,
            indices: &indices,
            base_png,
            mr_png,
        },
        meshharbor_xatlas_sys::AtlasSettings {
            resolution: options.resolution,
            padding: options.padding,
        },
    )
    .map_err(AtlasBakeError::Native)?;

    if native.xref.len() > MAX_INDICES
        || native.xref.len() != native.uv.len()
        || !native.indices.len().is_multiple_of(3)
        || native.indices.len() != indices.len()
        || native
            .xref
            .iter()
            .any(|index| *index as usize >= snapshot.source_vertices)
        || native
            .indices
            .iter()
            .any(|index| *index as usize >= native.xref.len())
    {
        return Err(AtlasBakeError::Native(
            "xatlas returned inconsistent vertex or index arrays".into(),
        ));
    }
    if native
        .uv
        .iter()
        .flatten()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(AtlasBakeError::Native(
            "xatlas returned non-finite or out-of-range atlas coordinates".into(),
        ));
    }

    let attributes = glb.document["meshes"][0]["primitives"][0]["attributes"]
        .as_object()
        .ok_or_else(|| invalid("primitive attributes are missing"))?
        .clone();
    let mut preserved_attributes: Vec<String> = attributes.keys().cloned().collect();
    preserved_attributes.sort();

    // Rewrite every vertex stream, not just POSITION/NORMAL/UV, so custom,
    // color, joint, weight, and secondary UV data remain aligned after seams split.
    let source_accessors = array(&glb.document, "accessors")?.len();
    let mut replaced_attributes = Map::new();
    for (semantic, accessor_value) in &attributes {
        let accessor_index = as_index(accessor_value, "attribute accessor")?;
        // Streams appended below must not satisfy a dangling source reference.
        if accessor_index >= source_accessors {
            return Err(invalid("accessor index is out of range"));
        }
        let new_accessor = if semantic == "TEXCOORD_0" {
            append_vectors(&mut glb.document, &mut glb.binary, &native.uv)?
        } else {
            let elements = glb.accessor(accessor_index)?.elements;
            if elements.count() != snapshot.source_vertices {
                return Err(AtlasBakeError::Unsupported(format!(
                    "attribute {semantic} has {} entries but POSITION has {}",
                    elements.count(),
                    snapshot.source_vertices
                )));
            }
            // glTF requires every vertex attribute element to start on 4 bytes.
            let stride = elements.width().next_multiple_of(4);
            let mut remapped = Vec::with_capacity(native.xref.len() * stride);
            for source in &native.xref {
                let element = elements
                    .get(*source as usize)
                    .ok_or_else(|| invalid(format!("attribute {semantic} is truncated")))?;
                remapped.extend_from_slice(element);
                remapped.resize(remapped.len().next_multiple_of(4), 0);
            }
            let is_padded = stride != elements.width();
            let view = append_view(
                &mut glb.document,
                &mut glb.binary,
                &remapped,
                Some(ARRAY_BUFFER),
            )?;
            if is_padded {
                glb.document["bufferViews"][view]["byteStride"] = json!(stride);
            }
            let accessor =
                append_accessor_like(&mut glb.document, accessor_index, view, native.xref.len())?;
            if semantic == "POSITION" {
                let (minimum, maximum) =
                    bounds(native.xref.iter().map(|index| positions[*index as usize]));
                glb.document["accessors"][accessor]["min"] = json!(minimum);
                glb.document["accessors"][accessor]["max"] = json!(maximum);
            }
            accessor
        };
        replaced_attributes.insert(semantic.clone(), json!(new_accessor));
    }
    glb.document["meshes"][0]["primitives"][0]["attributes"] = Value::Object(replaced_attributes);

    // Index 65535 is reserved for primitive restart in a glTF u16 stream.
    let index_type = if native.xref.len() <= usize::from(u16::MAX) {
        UNSIGNED_SHORT
    } else {
        UNSIGNED_INT
    };
    let new_indices = append_indices(
        &mut glb.document,
        &mut glb.binary,
        &native.indices,
        index_type,
    )?;
    glb.document["meshes"][0]["primitives"][0]["indices"] = json!(new_indices);

    // Append new image and texture records. Unrelated textures may share the
    // source records, so only those left without a user are removed below.
    let base_view = append_view(
        &mut glb.document,
        &mut glb.binary,
        &native.base_color_png,
        None,
    )?;
    let mr_view = append_view(
        &mut glb.document,
        &mut glb.binary,
        &native.metallic_roughness_png,
        None,
    )?;
    let base_texture_index = append_atlas_texture(
        &mut glb.document,
        snapshot.base_texture,
        snapshot.base_image,
        base_view,
    )?;
    let mr_texture_index = append_atlas_texture(&mut glb.document, mr_texture, mr_image, mr_view)?;
    glb.document["materials"][snapshot.material]["pbrMetallicRoughness"]["baseColorTexture"]["index"] =
        json!(base_texture_index);
    glb.document["materials"][snapshot.material]["pbrMetallicRoughness"]["metallicRoughnessTexture"]
        ["index"] = json!(mr_texture_index);

    let mut replaced_accessors = BTreeSet::new();
    for value in attributes.values() {
        replaced_accessors.insert(as_index(value, "attribute accessor")?);
    }
    replaced_accessors.extend(snapshot.index_accessor);
    remove_replaced_resources(
        &mut glb,
        &replaced_accessors,
        &BTreeSet::from([snapshot.base_texture, mr_texture]),
    )?;

    if let Some(buffer) = glb
        .document
        .get_mut("buffers")
        .and_then(Value::as_array_mut)
        .and_then(|buffers| buffers.get_mut(0))
    {
        buffer["byteLength"] = json!(glb.binary.len());
    } else {
        return Err(invalid("the GLB embedded buffer entry is missing"));
    }

    let mut warnings = vec![
        "Texture transfer samples the original UV-mapped surface; this operation does not simplify or transfer onto different geometry.".into(),
        "Normal, occlusion, and emissive texture baking is not implemented; assets using those maps are rejected.".into(),
    ];
    if zero_area_triangles_removed > 0 {
        warnings.push(format!(
            "Omitted {zero_area_triangles_removed} zero-area triangles that cannot be unwrapped. The source asset is unchanged."
        ));
    }
    let report = AtlasBakeReport {
        source_triangles: source_triangles as u64,
        output_triangles: (native.indices.len() / 3) as u64,
        zero_area_triangles_removed: zero_area_triangles_removed as u64,
        source_vertices: snapshot.source_vertices as u64,
        output_vertices: native.xref.len() as u64,
        atlas_width: native.width,
        atlas_height: native.height,
        chart_count: native.chart_count,
        covered_texels: native.covered_texels,
        gutter_texels: native.gutter_texels,
        preserved_attributes,
        rebaked_maps: vec!["baseColorTexture".into(), "metallicRoughnessTexture".into()],
        warnings,
    };
    Ok((glb.write()?, report))
}

/// Remove the accessors and textures that the bake replaced, and the images,
/// buffer views and bytes that only they used. The validated profile has one
/// primitive and one material, so nothing else can refer to an accessor or a
/// texture. Resources that were already unused stay in the file.
fn remove_replaced_resources(
    glb: &mut Glb,
    accessors: &BTreeSet<usize>,
    textures: &BTreeSet<usize>,
) -> Result<(), AtlasBakeError> {
    let list = |document: &Value, name: &str| array(document, name).map(<[Value]>::to_vec);
    let index_of = |value: &Value, key: &str| value.get(key).and_then(Value::as_u64);
    let document = &glb.document;
    let (old_accessors, kept_accessors) = partition(list(document, "accessors")?, accessors);
    let (old_textures, mut kept_textures) = partition(list(document, "textures")?, textures);

    let images_in_use: BTreeSet<_> = kept_textures
        .iter()
        .filter_map(|texture| index_of(texture, "source"))
        .collect();
    let images: BTreeSet<_> = old_textures
        .iter()
        .filter_map(|texture| index_of(texture, "source"))
        .filter(|image| !images_in_use.contains(image))
        .map(|image| image as usize)
        .collect();
    let (old_images, kept_images) = partition(list(document, "images")?, &images);

    let views_of = |accessors: &[Value], images: &[Value]| -> BTreeSet<u64> {
        let sparse = |accessor: &Value, part: &str| {
            index_of(accessor.get("sparse")?.get(part)?, "bufferView")
        };
        let accessor_views = accessors.iter().flat_map(|accessor| {
            [
                index_of(accessor, "bufferView"),
                sparse(accessor, "indices"),
                sparse(accessor, "values"),
            ]
        });
        let image_views = images.iter().map(|image| index_of(image, "bufferView"));
        accessor_views.chain(image_views).flatten().collect()
    };
    let views: BTreeSet<_> = views_of(&old_accessors, &old_images)
        .difference(&views_of(&kept_accessors, &kept_images))
        .map(|view| *view as usize)
        .collect();
    let (_, mut kept_views) = partition(list(document, "bufferViews")?, &views);

    if let Some((views, binary)) = compact_views(&kept_views, &glb.binary) {
        kept_views = views;
        glb.binary = binary;
    }

    for texture in &mut kept_textures {
        shift_index(texture.get_mut("source"), &images);
    }
    let primitive = &mut glb.document["meshes"][0]["primitives"][0];
    if let Some(attributes) = primitive["attributes"].as_object_mut() {
        for accessor in attributes.values_mut() {
            shift_index(Some(accessor), accessors);
        }
    }
    shift_index(primitive.get_mut("indices"), accessors);
    let pbr = &mut glb.document["materials"][0]["pbrMetallicRoughness"];
    for slot in ["baseColorTexture", "metallicRoughnessTexture"] {
        shift_index(pbr[slot].get_mut("index"), textures);
    }
    let shift_view = |value: &mut Value| shift_index(value.get_mut("bufferView"), &views);
    let (mut kept_accessors, mut kept_images) = (kept_accessors, kept_images);
    for accessor in &mut kept_accessors {
        shift_view(accessor);
        if let Some(sparse) = accessor.get_mut("sparse").and_then(Value::as_object_mut) {
            sparse.values_mut().for_each(shift_view);
        }
    }
    kept_images.iter_mut().for_each(shift_view);

    glb.document["accessors"] = json!(kept_accessors);
    glb.document["textures"] = json!(kept_textures);
    glb.document["images"] = json!(kept_images);
    glb.document["bufferViews"] = json!(kept_views);
    Ok(())
}

/// Copy the bytes that `views` cover into a new buffer. Returns `None` if a view
/// is out of range, or if overlapping views would make the buffer grow.
fn compact_views(views: &[Value], binary: &[u8]) -> Option<(Vec<Value>, Vec<u8>)> {
    let mut output = Vec::new();
    let views = views
        .iter()
        .map(|view| {
            let offset = view.get("byteOffset").map_or(Some(0), Value::as_u64)? as usize;
            let length = view.get("byteLength")?.as_u64()? as usize;
            let bytes = binary.get(offset..offset.checked_add(length)?)?;
            // Keep the alignment that accessors in the view rely on.
            while output.len() % 4 != offset % 4 {
                output.push(0);
            }
            if output.len() + length > binary.len() {
                return None;
            }
            let mut view = view.clone();
            view["byteOffset"] = json!(output.len());
            output.extend_from_slice(bytes);
            Some(view)
        })
        .collect::<Option<_>>()?;
    Some((views, output))
}

/// Split a glTF array into the entries to remove and the entries to keep.
fn partition(values: Vec<Value>, removed: &BTreeSet<usize>) -> (Vec<Value>, Vec<Value>) {
    let (old, kept): (Vec<_>, Vec<_>) = values
        .into_iter()
        .enumerate()
        .partition(|(index, _)| removed.contains(index));
    let values = |entries: Vec<(usize, Value)>| entries.into_iter().map(|(_, value)| value);
    (values(old).collect(), values(kept).collect())
}

/// Point a glTF index at the same entry after `removed` entries are gone.
fn shift_index(value: Option<&mut Value>, removed: &BTreeSet<usize>) {
    if let Some(value) = value
        && let Some(index) = value.as_u64()
    {
        *value = json!(index - removed.range(..index as usize).count() as u64);
    }
}

fn prepare_chart_mesh(
    positions: &[[f32; 3]],
    indices: &mut Vec<u32>,
) -> Result<Vec<[f32; 3]>, AtlasBakeError> {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut retained = 0;
    for offset in (0..indices.len()).step_by(3) {
        let triangle = [indices[offset], indices[offset + 1], indices[offset + 2]];
        let [first, second, third] = triangle.map(|index| positions[index as usize].map(f64::from));
        let edge = std::array::from_fn::<_, 3, _>(|axis| second[axis] - first[axis]);
        let other = std::array::from_fn::<_, 3, _>(|axis| third[axis] - first[axis]);
        if (0..3).all(|axis| {
            edge[(axis + 1) % 3] * other[(axis + 2) % 3]
                == edge[(axis + 2) % 3] * other[(axis + 1) % 3]
        }) {
            continue;
        }
        indices[retained..retained + 3].copy_from_slice(&triangle);
        retained += 3;
        for position in [first, second, third] {
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
    }
    if retained == 0 {
        return Err(invalid(
            "UV unwrap requires at least one non-zero-area triangle",
        ));
    }
    indices.truncate(retained);
    let span = (0..3).map(|axis| max[axis] - min[axis]).fold(0.0, f64::max);
    let scale = (CHART_COORDINATE_EXTENT / span).log2().floor().exp2();
    let mut normalized = vec![[0.0; 3]; positions.len()];
    for &index in indices.iter() {
        let vertex = index as usize;
        normalized[vertex] = std::array::from_fn(|axis| {
            if min[axis] == max[axis] {
                0.0
            } else {
                (f64::from(positions[vertex][axis]) * scale) as f32
            }
        });
    }
    Ok(normalized)
}

/// Read the narrow source subset accepted for retopology appearance projection.
/// Extra vertex streams and scene transforms are rejected. A bounded chain
/// of transform-free parents may wrap the sole mesh without changing its
/// local coordinates or the attributes used for projection.
pub fn extract_projection_source_mesh(
    bytes: &[u8],
) -> Result<ProjectionSourceMesh, AtlasBakeError> {
    extract_projection_source(bytes, false).map(|(mesh, _)| mesh)
}

/// Validate the GLB profile used by the experimental normal-ray rebaker.
/// The second result indicates whether the source has a metallic/roughness map.
pub fn extract_texture_rebake_source(
    bytes: &[u8],
) -> Result<(ProjectionSourceMesh, bool), AtlasBakeError> {
    extract_projection_source(bytes, true)
}

fn extract_projection_source(
    bytes: &[u8],
    allow_base_only: bool,
) -> Result<(ProjectionSourceMesh, bool), AtlasBakeError> {
    if bytes.len() > 64 * 1024 * 1024 {
        return Err(unsupported(
            "projection source GLB exceeds the 64 MiB limit",
        ));
    }
    let glb = Glb::parse(bytes)?;
    if !glb.other_chunks.is_empty() {
        return Err(unsupported(
            "unknown GLB chunks are not supported for projection",
        ));
    }
    let snapshot = validate_supported_profile(&glb.document, allow_base_only)?;
    validate_projection_scene(&glb.document)?;
    let attributes = glb.document["meshes"][0]["primitives"][0]["attributes"]
        .as_object()
        .ok_or_else(|| invalid("primitive attributes are missing"))?;
    if attributes
        .keys()
        .any(|name| !matches!(name.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0"))
        || !attributes.contains_key("POSITION")
        || !attributes.contains_key("TEXCOORD_0")
    {
        return Err(unsupported(
            "texture projection accepts only POSITION, optional NORMAL, and TEXCOORD_0; other vertex attributes are not transferred",
        ));
    }
    validate_projection_material(&glb.document, snapshot.material)?;
    if allow_base_only {
        let pbr = &glb.document["materials"][snapshot.material]["pbrMetallicRoughness"];
        factor_scalar(pbr.get("metallicFactor"), 1.0, "metallicFactor")?;
        factor_scalar(pbr.get("roughnessFactor"), 1.0, "roughnessFactor")?;
        if array(&glb.document, "images")?
            .iter()
            .enumerate()
            .any(|(index, _)| {
                index != snapshot.base_image && snapshot.mr.is_none_or(|(_, image)| index != image)
            })
        {
            return Err(unsupported(
                "only images used by the supported PBR maps are allowed",
            ));
        }
        for image in std::iter::once(snapshot.base_image).chain(snapshot.mr.map(|(_, image)| image))
        {
            let png = glb.png(image)?;
            if png.get(8..16) != Some(&b"\0\0\0\rIHDR"[..])
                || png.get(16..24).is_none_or(|size| {
                    let (axes, _) = size.as_chunks::<4>();
                    axes.iter()
                        .any(|axis| !(1..=4096).contains(&u32::from_be_bytes(*axis)))
                })
            {
                return Err(unsupported(
                    "embedded PNGs must have dimensions within 1–4096 pixels",
                ));
            }
        }
        if let Some(normal) = snapshot.normal_accessor {
            glb.floats::<3>(normal, "NORMAL", snapshot.source_vertices)?;
        }
    }
    let vertices = snapshot.source_vertices;
    let positions = glb.floats(snapshot.position_accessor, "POSITION", vertices)?;
    let uv = glb.floats(snapshot.uv_accessor, "TEXCOORD_0", vertices)?;
    let index_accessor = snapshot.index_accessor.ok_or_else(|| {
        unsupported("texture projection requires an indexed triangle source mesh")
    })?;
    let indices = glb.indices(index_accessor)?;
    if positions.is_empty()
        || positions.len() > 100_000
        || indices.is_empty()
        || indices.len() > 1_500_000
        || !indices.len().is_multiple_of(3)
        || indices
            .iter()
            .any(|index| *index as usize >= positions.len())
    {
        return Err(unsupported(
            "projection source requires 1..100,000 vertices and 1..500,000 valid indexed triangles",
        ));
    }
    Ok((
        ProjectionSourceMesh {
            positions,
            uv,
            indices,
        },
        snapshot.mr.is_some(),
    ))
}

/// Generate a new atlas for remeshed target geometry and project only supported
/// embedded appearance maps from a validated source GLB.
pub fn bake_projected_mesh(
    source_glb: &[u8],
    target_positions: &[[f32; 3]],
    target_normals: &[[f32; 3]],
    target_indices: &[u32],
    options: AtlasBakeOptions,
    max_distance_ratio: f32,
) -> Result<ProjectedMeshBake, AtlasBakeError> {
    bake_with_projection(
        source_glb,
        target_positions,
        target_normals,
        target_indices,
        options,
        max_distance_ratio,
        false,
    )
}

/// Rebake along target normals, with local same-chart infill for rejected texels.
pub fn bake_normal_ray_projected_mesh(
    source_glb: &[u8],
    target_positions: &[[f32; 3]],
    target_normals: &[[f32; 3]],
    target_indices: &[u32],
    options: AtlasBakeOptions,
    max_distance_ratio: f32,
) -> Result<ProjectedMeshBake, AtlasBakeError> {
    bake_with_projection(
        source_glb,
        target_positions,
        target_normals,
        target_indices,
        options,
        max_distance_ratio,
        true,
    )
}

fn bake_with_projection(
    source_glb: &[u8],
    target_positions: &[[f32; 3]],
    target_normals: &[[f32; 3]],
    target_indices: &[u32],
    options: AtlasBakeOptions,
    max_distance_ratio: f32,
    normal_rays: bool,
) -> Result<ProjectedMeshBake, AtlasBakeError> {
    validate_options(options)?;
    if target_positions.is_empty()
        || target_positions.len() > MAX_VERTICES
        || target_positions.len() != target_normals.len()
        || target_indices.is_empty()
        || target_indices.len() > MAX_INDICES
        || !target_indices.len().is_multiple_of(3)
        || target_positions.iter().flatten().any(|v| !v.is_finite())
        || target_normals.iter().flatten().any(|v| !v.is_finite())
        || target_indices
            .iter()
            .any(|index| *index as usize >= target_positions.len())
    {
        return Err(invalid(
            "target mesh must have bounded finite position/normal streams and valid indexed triangles",
        ));
    }
    if !max_distance_ratio.is_finite() || !(0.0001..=0.05).contains(&max_distance_ratio) {
        return Err(invalid(
            "projection distance ratio must be between 0.0001 and 0.05",
        ));
    }
    let (source, _) = extract_projection_source(source_glb, normal_rays)?;
    let glb = Glb::parse(source_glb)?;
    let snapshot = validate_supported_profile(&glb.document, normal_rays)?;
    let base_png = glb.png(snapshot.base_image)?;
    let mr_png = snapshot.mr.map(|(_, image)| glb.png(image)).transpose()?;
    let material = &glb.document["materials"][snapshot.material];
    let pbr = &material["pbrMetallicRoughness"];
    let base_color_factor = factor_vec4(pbr.get("baseColorFactor"), [1.0; 4], "baseColorFactor")?;
    if (base_color_factor[3] - 1.0).abs() > f32::EPSILON {
        return Err(unsupported(
            "transparent baseColorFactor is not supported by projected rebaking",
        ));
    }
    let metallic_factor = factor_scalar(pbr.get("metallicFactor"), 1.0, "metallicFactor")?;
    let roughness_factor = factor_scalar(pbr.get("roughnessFactor"), 1.0, "roughnessFactor")?;
    let double_sided = material
        .get("doubleSided")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // xatlas derives its texel density from the absolute surface area and drops
    // faces near machine epsilon, so the asset's own units must not reach it.
    let frame_extent = if normal_rays {
        1.0
    } else {
        CHART_COORDINATE_EXTENT
    };
    let (source_positions, projection_target, distance_scale) =
        normalize_projection_frame(&source, target_positions, frame_extent)?;
    let min_coverage = if normal_rays { 0.95 } else { 0.995 };
    let bake = if normal_rays {
        meshharbor_xatlas_sys::unwrap_and_bake_normal_rays
    } else {
        meshharbor_xatlas_sys::unwrap_and_bake_projected
    };
    let native = bake(
        meshharbor_xatlas_sys::AtlasInput {
            positions: &projection_target,
            normals: Some(target_normals),
            original_uv: &[],
            indices: target_indices,
            base_png,
            mr_png: mr_png.unwrap_or_default(),
        },
        meshharbor_xatlas_sys::AtlasSettings {
            resolution: options.resolution,
            padding: options.padding,
        },
        meshharbor_xatlas_sys::ProjectionSource {
            positions: &source_positions,
            uv: &source.uv,
            indices: &source.indices,
        },
        max_distance_ratio,
        min_coverage,
    )
    .map_err(AtlasBakeError::Native)?;
    if native.xref.is_empty()
        || native.xref.len() != native.uv.len()
        || native.xref.len() > MAX_INDICES
        || native.indices.is_empty()
        || !native.indices.len().is_multiple_of(3)
        || native
            .indices
            .iter()
            .any(|index| *index as usize >= native.xref.len())
        || native
            .xref
            .iter()
            .any(|index| *index as usize >= target_positions.len())
        || native
            .uv
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(AtlasBakeError::Native(
            "xatlas returned inconsistent projected target geometry".into(),
        ));
    }
    let projection = native.projection.ok_or_else(|| {
        AtlasBakeError::Native("projection worker did not return coverage statistics".into())
    })?;
    let coverage = if projection.attempted_texels == 0 {
        0.0
    } else {
        projection.projected_texels as f32 / projection.attempted_texels as f32
    };
    if coverage < min_coverage || (!normal_rays && projection.ambiguous_texels > 0) {
        return Err(AtlasBakeError::Unsupported(
            "projected atlas failed its coverage or thin-shell ambiguity gate".into(),
        ));
    }
    let positions = native
        .xref
        .iter()
        .map(|index| target_positions[*index as usize])
        .collect();
    let normals = native
        .xref
        .iter()
        .map(|index| target_normals[*index as usize])
        .collect();
    let mut rebaked_maps = vec!["baseColorTexture".into()];
    if mr_png.is_some() {
        rebaked_maps.push("metallicRoughnessTexture".into());
    }
    let report = ProjectedMeshBakeReport {
        source_triangles: (source.indices.len() / 3) as u64,
        target_triangles: (target_indices.len() / 3) as u64,
        output_triangles: (native.indices.len() / 3) as u64,
        output_vertices: native.xref.len() as u64,
        atlas_width: native.width,
        atlas_height: native.height,
        chart_count: native.chart_count,
        covered_texels: native.covered_texels,
        gutter_texels: native.gutter_texels,
        projection_attempted_texels: projection.attempted_texels,
        projection_covered_texels: projection.projected_texels,
        projection_coverage: coverage,
        ambiguous_texels: projection.ambiguous_texels,
        projection_infilled_texels: normal_rays.then_some(projection.infilled_texels),
        maximum_projection_distance: projection.maximum_distance * distance_scale,
        projection_distance_limit: projection.distance_limit * distance_scale,
        rebaked_maps,
        warnings: vec![
            if normal_rays {
                "Coverage counts accepted normal-ray hits before local infill. It does not certify correct-side projection or visual fidelity."
            } else {
                "Appearance was projected from the nearest similarly-facing source surface; projection coverage is not a visual-quality certification."
            }.into(),
            "Normal, occlusion, emissive, alpha, and other non-PBR texture maps are not transferred.".into(),
        ],
    };
    Ok(ProjectedMeshBake {
        positions,
        normals,
        uv: native.uv,
        indices: native.indices,
        base_color_png: native.base_color_png,
        metallic_roughness_png: native.metallic_roughness_png,
        base_color_factor,
        metallic_factor,
        roughness_factor,
        double_sided,
        report,
    })
}

type ProjectionFrame = (Vec<[f32; 3]>, Vec<[f32; 3]>, f32);

fn normalize_projection_frame(
    source: &ProjectionSourceMesh,
    target: &[[f32; 3]],
    frame_extent: f64,
) -> Result<ProjectionFrame, AtlasBakeError> {
    let mut lower = [f64::INFINITY; 3];
    let mut upper = [f64::NEG_INFINITY; 3];
    let mut referenced = vec![false; source.positions.len()];
    for &index in &source.indices {
        referenced[index as usize] = true;
    }
    for (position, used) in source.positions.iter().zip(&referenced) {
        if *used {
            for axis in 0..3 {
                let value = f64::from(position[axis]);
                lower[axis] = lower[axis].min(value);
                upper[axis] = upper[axis].max(value);
            }
        }
    }
    let extent = (0..3)
        .map(|axis| upper[axis] - lower[axis])
        .fold(0.0_f64, f64::max);
    if !extent.is_finite() || extent <= 0.0 || extent > f32::MAX as f64 {
        return Err(invalid(
            "source projection bounds are degenerate or out of range",
        ));
    }
    let normalize = |position: &[f32; 3]| {
        std::array::from_fn(|axis| {
            ((f64::from(position[axis]) - (upper[axis] + lower[axis]) * 0.5) / extent
                * frame_extent) as f32
        })
    };
    Ok((
        source
            .positions
            .iter()
            .zip(referenced)
            .map(
                |(position, used)| {
                    if used { normalize(position) } else { [0.0; 3] }
                },
            )
            .collect(),
        target.iter().map(normalize).collect(),
        (extent / frame_extent) as f32,
    ))
}

/// Encode a projected mesh bake as a standalone, textured triangle-preview GLB.
pub fn encode_projected_mesh_glb(bake: &ProjectedMeshBake) -> Result<Vec<u8>, AtlasBakeError> {
    let vertex_count = bake.positions.len();
    if vertex_count == 0
        || vertex_count != bake.normals.len()
        || vertex_count != bake.uv.len()
        || bake.indices.is_empty()
        || !bake.indices.len().is_multiple_of(3)
        || bake
            .indices
            .iter()
            .any(|index| *index as usize >= vertex_count)
        || bake
            .positions
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        || bake
            .normals
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        || bake
            .uv
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(invalid(
            "projected mesh streams are inconsistent or out of range",
        ));
    }
    let has_mr = !bake.metallic_roughness_png.is_empty();
    if !bake.base_color_png.starts_with(PNG_MAGIC)
        || has_mr && !bake.metallic_roughness_png.starts_with(PNG_MAGIC)
        || bake.base_color_png.len() > MAX_PNG_BYTES
        || bake.metallic_roughness_png.len() > MAX_PNG_BYTES
    {
        return Err(invalid(
            "projected output textures must be bounded embedded PNGs",
        ));
    }
    let mut document = json!({
        "asset": { "version": "2.0", "generator": "MeshHarbor projected retopology preview" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3, "material": 0, "mode": 4 }] }],
        "buffers": [{ "byteLength": 0 }],
        "bufferViews": [],
        "accessors": [],
        "images": [],
        "textures": [{ "source": 0 }, { "source": 1 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": bake.base_color_factor,
                "baseColorTexture": { "index": 0, "texCoord": 0 },
                "metallicFactor": bake.metallic_factor,
                "roughnessFactor": bake.roughness_factor,
                "metallicRoughnessTexture": { "index": 1, "texCoord": 0 }
            },
            "doubleSided": bake.double_sided
        }]
    });
    let mut binary = Vec::new();
    append_positions(&mut document, &mut binary, &bake.positions)?;
    append_vectors(&mut document, &mut binary, &bake.normals)?;
    append_vectors(&mut document, &mut binary, &bake.uv)?;
    append_indices(&mut document, &mut binary, &bake.indices, UNSIGNED_INT)?;
    let base_view = append_view(&mut document, &mut binary, &bake.base_color_png, None)?;
    if has_mr {
        let mr_view = append_view(
            &mut document,
            &mut binary,
            &bake.metallic_roughness_png,
            None,
        )?;
        document["images"] = json!([
            { "bufferView": base_view, "mimeType": "image/png" },
            { "bufferView": mr_view, "mimeType": "image/png" }
        ]);
    } else {
        document["images"] = json!([{ "bufferView": base_view, "mimeType": "image/png" }]);
        document["textures"] = json!([{ "source": 0 }]);
        document["materials"][0]["pbrMetallicRoughness"]
            .as_object_mut()
            .unwrap()
            .remove("metallicRoughnessTexture");
    }
    document["buffers"][0]["byteLength"] = json!(binary.len());
    if binary.len() > 128 * 1024 * 1024 {
        return Err(AtlasBakeError::Output(
            "projected preview exceeds the 128 MiB binary limit".into(),
        ));
    }
    let output = Glb {
        document,
        binary,
        other_chunks: Vec::new(),
    }
    .write()?;
    if output.len() > 128 * 1024 * 1024 {
        return Err(AtlasBakeError::Output(
            "projected preview exceeds the 128 MiB output limit".into(),
        ));
    }
    Ok(output)
}

fn validate_projection_scene(document: &Value) -> Result<(), AtlasBakeError> {
    if glb::is_untransformed_mesh_chain(document) {
        return Ok(());
    }
    Err(unsupported(
        "projection requires one static mesh leaf in one scene; any parent nodes must form a single untransformed chain",
    ))
}

fn validate_projection_material(
    document: &Value,
    material_index: usize,
) -> Result<(), AtlasBakeError> {
    let material = array(document, "materials")?
        .get(material_index)
        .ok_or_else(|| invalid("material index is out of range"))?;
    if material
        .get("alphaMode")
        .and_then(Value::as_str)
        .unwrap_or("OPAQUE")
        != "OPAQUE"
    {
        return Err(unsupported(
            "MASK and BLEND alpha modes are not supported by projected rebaking",
        ));
    }
    let pbr = material
        .get("pbrMetallicRoughness")
        .ok_or_else(|| unsupported("PBR metallic-roughness material is required"))?;
    let base = factor_vec4(pbr.get("baseColorFactor"), [1.0; 4], "baseColorFactor")?;
    if (base[3] - 1.0).abs() > f32::EPSILON {
        return Err(unsupported(
            "transparent baseColorFactor is not supported by projected rebaking",
        ));
    }
    let emission = factor_vec3(material.get("emissiveFactor"), [0.0; 3], "emissiveFactor")?;
    if emission.iter().any(|value| value.abs() > f32::EPSILON) {
        return Err(unsupported(
            "non-zero emissiveFactor is not transferred by projected rebaking",
        ));
    }
    if pbr
        .get("extensions")
        .and_then(Value::as_object)
        .is_some_and(|extensions| !extensions.is_empty())
    {
        return Err(unsupported(
            "PBR material extensions are not supported by projected rebaking",
        ));
    }
    Ok(())
}

fn factor_scalar(value: Option<&Value>, default: f32, name: &str) -> Result<f32, AtlasBakeError> {
    let Some(value) = value else {
        return Ok(default);
    };
    let value = value
        .as_f64()
        .ok_or_else(|| invalid(format!("{name} must be numeric")))? as f32;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(invalid(format!(
            "{name} must be a finite value from 0 to 1"
        )));
    }
    Ok(value)
}

fn factor_vec4(
    value: Option<&Value>,
    default: [f32; 4],
    name: &str,
) -> Result<[f32; 4], AtlasBakeError> {
    let Some(value) = value else {
        return Ok(default);
    };
    let values = value
        .as_array()
        .ok_or_else(|| invalid(format!("{name} must be an array")))?;
    if values.len() != 4 {
        return Err(invalid(format!("{name} must have four components")));
    }
    let mut output = [0.0; 4];
    for (index, component) in values.iter().enumerate() {
        let number = component
            .as_f64()
            .ok_or_else(|| invalid(format!("{name} must contain numbers")))?
            as f32;
        if !number.is_finite() || !(0.0..=1.0).contains(&number) {
            return Err(invalid(format!(
                "{name} components must be finite values from 0 to 1"
            )));
        }
        output[index] = number;
    }
    Ok(output)
}

fn factor_vec3(
    value: Option<&Value>,
    default: [f32; 3],
    name: &str,
) -> Result<[f32; 3], AtlasBakeError> {
    let Some(value) = value else {
        return Ok(default);
    };
    let values = value
        .as_array()
        .ok_or_else(|| invalid(format!("{name} must be an array")))?;
    if values.len() != 3 {
        return Err(invalid(format!("{name} must have three components")));
    }
    let mut output = [0.0; 3];
    for (index, component) in values.iter().enumerate() {
        let number = component
            .as_f64()
            .ok_or_else(|| invalid(format!("{name} must contain numbers")))?
            as f32;
        if !number.is_finite() || number < 0.0 {
            return Err(invalid(format!(
                "{name} components must be finite and non-negative"
            )));
        }
        output[index] = number;
    }
    Ok(output)
}

pub fn validate_options(options: AtlasBakeOptions) -> Result<(), AtlasBakeError> {
    if !(64..=4096).contains(&options.resolution) || options.padding > 64 {
        return Err(AtlasBakeError::InvalidInput(
            "resolution must be 64..4096 and padding must be 0..64".into(),
        ));
    }
    if u64::from(options.resolution) * u64::from(options.resolution) > 16_777_216 {
        return Err(AtlasBakeError::InvalidInput(
            "atlas exceeds the 16M-texel processing limit".into(),
        ));
    }
    Ok(())
}

#[derive(Debug)]
struct SupportedInput {
    position_accessor: usize,
    uv_accessor: usize,
    normal_accessor: Option<usize>,
    index_accessor: Option<usize>,
    source_vertices: usize,
    material: usize,
    base_texture: usize,
    base_image: usize,
    mr: Option<(usize, usize)>,
}

impl SupportedInput {
    fn required_mr(&self) -> Result<(usize, usize), AtlasBakeError> {
        self.mr
            .ok_or_else(|| unsupported("metallicRoughnessTexture is required"))
    }
}

fn validate_supported(document: &Value) -> Result<SupportedInput, AtlasBakeError> {
    validate_supported_profile(document, false)
}

fn validate_supported_profile(
    document: &Value,
    allow_base_only: bool,
) -> Result<SupportedInput, AtlasBakeError> {
    if document
        .get("asset")
        .and_then(|asset| asset.get("version"))
        .and_then(Value::as_str)
        != Some("2.0")
    {
        return Err(unsupported("the asset must use glTF 2.0"));
    }
    if document
        .get("extensionsUsed")
        .and_then(Value::as_array)
        .is_some_and(|extensions| !extensions.is_empty())
        || document
            .get("extensionsRequired")
            .and_then(Value::as_array)
            .is_some_and(|extensions| !extensions.is_empty())
    {
        return Err(AtlasBakeError::Unsupported(
            "GLB extensions are not handled by this initial implementation".into(),
        ));
    }
    if document
        .get("skins")
        .and_then(Value::as_array)
        .is_some_and(|values| !values.is_empty())
        || document
            .get("animations")
            .and_then(Value::as_array)
            .is_some_and(|values| !values.is_empty())
    {
        return Err(AtlasBakeError::Unsupported(
            "animated and skinned assets are not supported".into(),
        ));
    }
    let meshes = array(document, "meshes")?;
    if meshes.len() != 1 {
        return Err(unsupported("exactly one mesh is supported"));
    }
    let primitives = meshes[0]
        .get("primitives")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("mesh primitives are missing"))?;
    if primitives.len() != 1 {
        return Err(unsupported("exactly one primitive is supported"));
    }
    let primitive = &primitives[0];
    if primitive.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
        return Err(unsupported("only TRIANGLES primitives are supported"));
    }
    if primitive.get("targets").is_some()
        || primitive
            .get("extensions")
            .and_then(Value::as_object)
            .is_some_and(|values| !values.is_empty())
    {
        return Err(unsupported(
            "morph targets and primitive extensions are not supported",
        ));
    }
    let attributes = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("primitive attributes are missing"))?;
    let position_accessor = as_index(
        attributes
            .get("POSITION")
            .ok_or_else(|| invalid("POSITION is missing"))?,
        "POSITION accessor",
    )?;
    let uv_accessor = as_index(
        attributes
            .get("TEXCOORD_0")
            .ok_or_else(|| unsupported("an existing TEXCOORD_0 is required for rebaking"))?,
        "TEXCOORD_0 accessor",
    )?;
    if attributes.contains_key("TANGENT") {
        return Err(unsupported(
            "TANGENT must be recomputed after UV changes and is not yet supported",
        ));
    }
    let normal_accessor = attributes
        .get("NORMAL")
        .map(|value| as_index(value, "NORMAL accessor"))
        .transpose()?;
    let position = array(document, "accessors")?
        .get(position_accessor)
        .ok_or_else(|| invalid("POSITION accessor is out of range"))?;
    let source_vertices = as_usize(position.get("count"), "POSITION count")?;
    if source_vertices == 0 || source_vertices > MAX_VERTICES {
        return Err(unsupported(format!(
            "the mesh is empty or exceeds the {}M-vertex safety limit",
            MAX_VERTICES / 1_000_000
        )));
    }
    if array(document, "materials")?.len() != 1 {
        return Err(unsupported("exactly one material is supported"));
    }
    let material = as_index(
        primitive
            .get("material")
            .ok_or_else(|| unsupported("the primitive must reference a PBR material"))?,
        "material index",
    )?;
    if material != 0 {
        return Err(unsupported("the primitive must use material 0"));
    }
    if primitive.get("extensions").is_some() {
        return Err(unsupported("primitive extensions are not supported"));
    }
    let material_value = array(document, "materials")?
        .get(material)
        .ok_or_else(|| invalid("material index is out of range"))?;
    if material_value
        .get("extensions")
        .and_then(Value::as_object)
        .is_some_and(|values| !values.is_empty())
    {
        return Err(unsupported("material extensions are not supported"));
    }
    if material_value.get("normalTexture").is_some()
        || material_value.get("occlusionTexture").is_some()
        || material_value.get("emissiveTexture").is_some()
    {
        return Err(unsupported(
            "normal, occlusion, and emissive maps are not baked; refusing to leave stale UV references",
        ));
    }
    let pbr = material_value
        .get("pbrMetallicRoughness")
        .ok_or_else(|| unsupported("a PBR metallic-roughness material is required"))?;
    let base_info = pbr
        .get("baseColorTexture")
        .ok_or_else(|| unsupported("baseColorTexture is required"))?;
    let mr_info = pbr.get("metallicRoughnessTexture");
    if !allow_base_only && mr_info.is_none() {
        return Err(unsupported("metallicRoughnessTexture is required"));
    }
    let (base_texture, base_image) = texture_source(document, base_info)?;
    let mr = mr_info
        .map(|info| texture_source(document, info))
        .transpose()?;
    if mr.is_some_and(|(texture, _)| base_texture == texture) {
        return Err(unsupported(
            "base-color and metallic-roughness slots must use separate texture objects",
        ));
    }

    let buffers = array(document, "buffers")?;
    if buffers.len() != 1 || buffers[0].get("uri").is_some() {
        return Err(unsupported("one embedded GLB buffer is required"));
    }
    let index_accessor = primitive
        .get("indices")
        .map(|value| as_index(value, "index accessor"))
        .transpose()?;
    Ok(SupportedInput {
        position_accessor,
        uv_accessor,
        normal_accessor,
        index_accessor,
        source_vertices,
        material,
        base_texture,
        base_image,
        mr,
    })
}

fn texture_source(document: &Value, info: &Value) -> Result<(usize, usize), AtlasBakeError> {
    if info
        .get("extensions")
        .and_then(Value::as_object)
        .is_some_and(|values| !values.is_empty())
    {
        return Err(unsupported(
            "texture transforms and texture source extensions are not supported",
        ));
    }
    if info.get("texCoord").and_then(Value::as_u64).unwrap_or(0) != 0 {
        return Err(unsupported(
            "only TEXCOORD_0 texture coordinates are supported",
        ));
    }
    let texture_index = as_index(
        info.get("index")
            .ok_or_else(|| invalid("texture info index is missing"))?,
        "texture index",
    )?;
    let texture = array(document, "textures")?
        .get(texture_index)
        .ok_or_else(|| invalid("texture index is out of range"))?;
    if texture
        .get("extensions")
        .and_then(Value::as_object)
        .is_some_and(|values| !values.is_empty())
    {
        return Err(unsupported("texture extensions are not supported"));
    }
    check_sampler(document, texture)?;
    let image_index = as_index(
        texture
            .get("source")
            .ok_or_else(|| unsupported("extension-only texture sources are not supported"))?,
        "image source",
    )?;
    let image = array(document, "images")?
        .get(image_index)
        .ok_or_else(|| invalid("image source is out of range"))?;
    if image.get("uri").is_some()
        || image.get("bufferView").is_none()
        || image.get("mimeType").and_then(Value::as_str) != Some("image/png")
    {
        return Err(unsupported("only embedded PNG images are supported"));
    }
    Ok((texture_index, image_index))
}

fn check_sampler(document: &Value, texture: &Value) -> Result<(), AtlasBakeError> {
    let Some(sampler_index) = texture.get("sampler") else {
        return Ok(());
    };
    let sampler_index = as_index(sampler_index, "sampler index")?;
    let sampler = array(document, "samplers")?
        .get(sampler_index)
        .ok_or_else(|| invalid("sampler index is out of range"))?;
    let wrap_s = sampler
        .get("wrapS")
        .and_then(Value::as_u64)
        .unwrap_or(10497);
    let wrap_t = sampler
        .get("wrapT")
        .and_then(Value::as_u64)
        .unwrap_or(10497);
    let mag = sampler
        .get("magFilter")
        .and_then(Value::as_u64)
        .unwrap_or(9729);
    let min = sampler
        .get("minFilter")
        .and_then(Value::as_u64)
        .unwrap_or(9987);
    if wrap_s != 10497 || wrap_t != 10497 {
        return Err(unsupported("only REPEAT texture wrapping is supported"));
    }
    if mag != 9729 || !matches!(min, 9729 | 9985 | 9987) {
        return Err(unsupported(
            "only linearly filtered texture samplers are supported",
        ));
    }
    Ok(())
}

fn append_accessor_like(
    document: &mut Value,
    original: usize,
    view: usize,
    count: usize,
) -> Result<usize, AtlasBakeError> {
    let mut accessor = array(document, "accessors")?
        .get(original)
        .ok_or_else(|| invalid("source accessor index is out of range"))?
        .clone();
    accessor["bufferView"] = json!(view);
    accessor["byteOffset"] = json!(0);
    accessor["count"] = json!(count);
    if let Some(fields) = accessor.as_object_mut() {
        fields.remove("min");
        fields.remove("max");
    }
    Ok(glb::push(document, "accessors", accessor)?)
}

fn append_atlas_texture(
    document: &mut Value,
    texture_index: usize,
    image_index: usize,
    view_index: usize,
) -> Result<usize, AtlasBakeError> {
    let image = array(document, "images")?
        .get(image_index)
        .ok_or_else(|| invalid("source image index is out of range"))?
        .as_object()
        .ok_or_else(|| invalid("image must be an object"))?
        .clone();
    let mut new_image = image;
    new_image.remove("uri");
    new_image.insert("bufferView".into(), json!(view_index));
    new_image.insert("mimeType".into(), json!("image/png"));
    let new_image_index = glb::push(document, "images", Value::Object(new_image))?;

    let texture = array(document, "textures")?
        .get(texture_index)
        .ok_or_else(|| invalid("source texture index is out of range"))?
        .as_object()
        .ok_or_else(|| invalid("texture must be an object"))?
        .clone();
    let mut new_texture = texture;
    new_texture.insert("source".into(), json!(new_image_index));
    Ok(glb::push(document, "textures", Value::Object(new_texture))?)
}

fn array<'a>(document: &'a Value, name: &str) -> Result<&'a [Value], AtlasBakeError> {
    document
        .get(name)
        .and_then(Value::as_array)
        .map(|values| values.as_slice())
        .ok_or_else(|| invalid(format!("{name} must be an array")))
}
fn as_index(value: &Value, name: &str) -> Result<usize, AtlasBakeError> {
    let number = value
        .as_u64()
        .ok_or_else(|| invalid(format!("{name} must be an unsigned integer")))?;
    usize::try_from(number).map_err(|_| invalid(format!("{name} is too large")))
}
fn as_usize(value: Option<&Value>, name: &str) -> Result<usize, AtlasBakeError> {
    let number = value
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid(format!("{name} must be an unsigned integer")))?;
    usize::try_from(number).map_err(|_| invalid(format!("{name} is too large")))
}
fn invalid(message: impl Into<String>) -> AtlasBakeError {
    AtlasBakeError::InvalidInput(message.into())
}
fn unsupported(message: impl Into<String>) -> AtlasBakeError {
    AtlasBakeError::Unsupported(message.into())
}

impl From<MissingArray> for AtlasBakeError {
    fn from(MissingArray(list): MissingArray) -> Self {
        invalid(format!("{list} must be an array"))
    }
}

impl From<AccessorError> for AtlasBakeError {
    fn from(error: AccessorError) -> Self {
        match error {
            AccessorError::Sparse => {
                unsupported("sparse accessors are not supported by atlas baking")
            }
            AccessorError::Type => unsupported("only scalar and vector accessors are supported"),
            AccessorError::ComponentType => invalid("accessor componentType is invalid"),
            AccessorError::UnsupportedComponent(_) => {
                unsupported("accessor component type is unsupported")
            }
            AccessorError::NoBufferView => {
                unsupported("accessors without a bufferView are not supported")
            }
            AccessorError::MissingBufferView => invalid("bufferView index is out of range"),
            AccessorError::ForeignBuffer => {
                unsupported("all mesh data must use the first GLB buffer")
            }
            AccessorError::Count => invalid("accessor count must be an unsigned integer"),
            AccessorError::Offset => invalid("byteOffset must be an unsigned integer"),
            AccessorError::Stride => invalid("accessor stride is invalid"),
            AccessorError::ByteLength => {
                invalid("bufferView byteLength must be an unsigned integer")
            }
            AccessorError::ViewRange => invalid("bufferView exceeds its declared GLB buffer"),
            AccessorError::Range => invalid("accessor exceeds its bufferView"),
        }
    }
}

/// A GLB whose single buffer is embedded and has its declared length.
#[derive(Debug)]
struct Glb {
    document: Value,
    binary: Vec<u8>,
    other_chunks: Vec<(u32, Vec<u8>)>,
}

impl Glb {
    fn parse(bytes: &[u8]) -> Result<Self, AtlasBakeError> {
        let GlbFile {
            document,
            binary,
            other_chunks,
        } = GlbFile::parse(bytes).map_err(|error| match error {
            GlbError::Malformed(message) => invalid(message),
            GlbError::Version => {
                unsupported("only complete glTF binary version 2 files are supported")
            }
            GlbError::Json(_) => invalid("GLB JSON chunk is invalid"),
            GlbError::TooLarge => invalid("GLB exceeds the 4 GiB format limit"),
        })?;
        let mut binary = binary.ok_or_else(|| unsupported("GLB has no embedded BIN chunk"))?;
        let [buffer] = array(&document, "buffers")? else {
            return Err(unsupported("exactly one embedded buffer is required"));
        };
        let declared = as_usize(buffer.get("byteLength"), "buffer byteLength")?;
        if declared > binary.len() || binary.len() - declared > 3 {
            return Err(invalid(
                "GLB BIN chunk length does not match its buffer declaration",
            ));
        }
        binary.truncate(declared);
        Ok(Self {
            document,
            binary,
            other_chunks,
        })
    }

    fn write(&self) -> Result<Vec<u8>, AtlasBakeError> {
        glb::write_glb(&self.document, Some(&self.binary), &self.other_chunks).map_err(|error| {
            AtlasBakeError::Output(match error {
                GlbError::Json(error) => error.to_string(),
                _ => "GLB exceeds the 4 GiB format limit".into(),
            })
        })
    }

    fn accessor(&self, index: usize) -> Result<Accessor<'_>, AtlasBakeError> {
        let accessor = array(&self.document, "accessors")?
            .get(index)
            .ok_or_else(|| invalid("accessor index is out of range"))?;
        let accessor = Accessor::read(&self.document, &self.binary, accessor)?;
        if accessor.elements.count() > MAX_INDICES {
            return Err(unsupported("accessor exceeds the 15M-element safety limit"));
        }
        Ok(accessor)
    }

    fn floats<const N: usize>(
        &self,
        index: usize,
        semantic: &str,
        count: usize,
    ) -> Result<Vec<[f32; N]>, AtlasBakeError> {
        let accessor = self.accessor(index)?;
        if accessor.component_type != glb::FLOAT
            || accessor.components != N
            || accessor.elements.count() != count
            || accessor.normalized
        {
            return Err(unsupported(format!(
                "{semantic} must be a VEC{N} float accessor with {count} entries"
            )));
        }
        let values = accessor.floats().unwrap_or_default();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(invalid(format!("{semantic} contains a non-finite number")));
        }
        Ok(values.as_chunks().0.to_vec())
    }

    fn indices(&self, index: usize) -> Result<Vec<u32>, AtlasBakeError> {
        let accessor = self.accessor(index)?;
        accessor
            .indices()
            .filter(|_| !accessor.normalized)
            .ok_or_else(|| unsupported("indices must be unsigned 8-, 16-, or 32-bit scalars"))
    }

    fn png(&self, image: usize) -> Result<&[u8], AtlasBakeError> {
        let image = array(&self.document, "images")?
            .get(image)
            .ok_or_else(|| invalid("image index is out of range"))?;
        let view = as_index(
            image
                .get("bufferView")
                .ok_or_else(|| invalid("embedded PNG bufferView is missing"))?,
            "image bufferView",
        )?;
        let data = &self.binary[glb::view_range(&self.document, view, self.binary.len())?];
        if !data.starts_with(PNG_MAGIC) {
            return Err(invalid("image claims to be PNG but has no PNG signature"));
        }
        if data.len() > MAX_PNG_BYTES {
            return Err(unsupported("embedded PNG exceeds the 128 MiB safety limit"));
        }
        Ok(data)
    }
}

#[cfg(test)]
mod tests;
