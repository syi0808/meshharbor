//! Workers only hand us one file. Unlike a user's import, an incomplete model
//! cannot be fixed by supplying sibling files after the work directory is gone.
use std::borrow::Cow;

use base64::{Engine, engine::general_purpose::STANDARD};
use meshharbor_atlas_baker::glb::{self, Elements, component_size, unsigned};
use serde_json::Value;

use super::{
    AssetDescriptor, GlbFile,
    access::has_external_resources,
    array, blender,
    images::{validate_jpeg, validate_png},
    inspect::describe_glb,
    triangle_has_zero_area, validate_asset_size,
};
use crate::{CoreError, CoreResult};

fn invalid(what: &str) -> CoreError {
    CoreError::InvalidInput(format!("Generated GLB has an invalid or missing {what}."))
}

fn number(value: &Value) -> CoreResult<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("index or size"))
}

fn offset(value: &Value) -> CoreResult<usize> {
    value.get("byteOffset").map_or(Ok(0), number)
}

fn lookup<'a, T>(items: &'a [T], index: &Value, label: &str) -> CoreResult<&'a T> {
    items.get(number(index)?).ok_or_else(|| invalid(label))
}

pub(super) fn embedded_data(uri: &Value) -> CoreResult<Vec<u8>> {
    let (_, data) = uri
        .as_str()
        .and_then(|s| s.strip_prefix("data:"))
        .and_then(|s| s.split_once(','))
        .filter(|(header, data)| header.ends_with(";base64") && !data.is_empty())
        .ok_or_else(|| invalid("embedded resource"))?;
    STANDARD
        .decode(data)
        .map_err(|_| invalid("base64 resource"))
}

fn buffers(glb: &GlbFile) -> CoreResult<Vec<Cow<'_, [u8]>>> {
    array(&glb.document, "buffers")
        .iter()
        .enumerate()
        .map(|(i, buffer)| {
            let size = number(&buffer["byteLength"])?;
            match buffer.get("uri") {
                Some(uri) => {
                    let bytes = embedded_data(uri)?;
                    if bytes.len() != size {
                        return Err(invalid("data URI buffer length"));
                    }
                    Ok(Cow::Owned(bytes))
                }
                None if i == 0 => {
                    let bytes = glb.binary.as_deref().ok_or_else(|| invalid("BIN chunk"))?;
                    if size > bytes.len() || bytes.len() - size > 3 {
                        return Err(invalid("BIN length"));
                    }
                    Ok(Cow::Borrowed(&bytes[..size]))
                }
                None => Err(invalid("buffer data")),
            }
        })
        .collect()
}

struct View<'a> {
    data: &'a [u8],
    stride: Option<usize>,
}

impl View<'_> {
    fn elements(&self, start: usize, count: usize, width: usize) -> CoreResult<Elements<'_>> {
        let stride = self.stride.unwrap_or(width);
        Elements::new(self.data, start, count, stride, width)
            .filter(|_| count != 0)
            .ok_or_else(|| invalid("accessor range"))
    }
}

fn index_size(value: &Value) -> CoreResult<usize> {
    value
        .as_u64()
        .and_then(glb::index_size)
        .ok_or_else(|| invalid("index component type"))
}

struct Accessor {
    count: usize,
    max_index: Option<usize>,
}

fn accessor(a: &Value, views: &[View<'_>]) -> CoreResult<Accessor> {
    let count = number(&a["count"])?;
    if count == 0 || count > u32::MAX as usize {
        return Err(invalid("accessor count"));
    }
    let component = a["componentType"]
        .as_u64()
        .ok_or_else(|| invalid("accessor component"))?;
    let unit = component_size(component).ok_or_else(|| invalid("accessor component"))?;
    let width = match a["type"].as_str() {
        Some("SCALAR") => unit,
        Some("VEC2") => unit * 2,
        Some("VEC3") => unit * 3,
        Some("VEC4") => unit * 4,
        Some("MAT2") => (unit * 2).next_multiple_of(4) * 2,
        Some("MAT3") => (unit * 3).next_multiple_of(4) * 3,
        Some("MAT4") => unit * 16,
        _ => return Err(invalid("accessor type")),
    };
    let index = width == unit && matches!(component, 5121 | 5123 | 5125);
    let mut max_index = index.then_some(0);
    let mut validate = |reference: &Value, n: usize| -> CoreResult<()> {
        let view = lookup(views, &reference["bufferView"], "accessor bufferView")?;
        let start = offset(reference)?;
        if !start.is_multiple_of(unit) {
            return Err(invalid("accessor alignment"));
        }
        let values = view.elements(start, n, width)?;
        if let Some(max) = &mut max_index {
            for value in values.iter() {
                *max = (*max).max(unsigned(value) as usize);
            }
        } else if component == 5126 {
            let mut values = values.iter().flat_map(|value| value.as_chunks::<4>().0);
            if values.any(|value| !glb::component(value, glb::FLOAT).is_finite()) {
                return Err(invalid("floating-point attribute"));
            }
        }
        Ok(())
    };
    if a.get("bufferView").is_some() {
        validate(a, count)?;
    } else if a.get("sparse").is_none() {
        return Err(invalid("accessor bufferView"));
    }
    if let Some(sparse) = a.get("sparse") {
        let n = number(&sparse["count"])?;
        let indices = &sparse["indices"];
        let view = lookup(views, &indices["bufferView"], "sparse index view")?;
        let unit = index_size(&indices["componentType"])?;
        let mut last = None;
        for index in view.elements(offset(indices)?, n, unit)?.iter() {
            let index = unsigned(index) as usize;
            if index >= count || last.is_some_and(|prev| prev >= index) {
                return Err(invalid("sparse index"));
            }
            last = Some(index);
        }
        validate(&sparse["values"], n)?;
    }
    Ok(Accessor { count, max_index })
}

// Embedded textures share the GLB byte budget, not the smaller reference
// upload budget. Hosted providers can return 4K and 8K textures.
fn check_texture(mime: &str, data: &[u8]) -> CoreResult<()> {
    const MAX_TEXELS: u64 = 8192 * 8192;
    // Trimesh includes up to three alignment bytes in image bufferView
    // lengths. Neither PNG IEND nor JPEG EOI ends with a space or zero.
    let padding = data
        .iter()
        .rev()
        .take(3)
        .take_while(|&&b| matches!(b, 0 | b' '))
        .count();
    let data = &data[..data.len() - padding];
    match mime {
        "image/png" => validate_png(data, MAX_TEXELS),
        "image/jpeg" => validate_jpeg(data, MAX_TEXELS),
        // Preserve extension formats such as WebP, KTX2 and DDS.
        _ => Ok(()),
    }
}

fn check_materials(doc: &Value, views: &[View<'_>]) -> CoreResult<()> {
    let images = array(doc, "images");
    for image in images {
        match (image.get("uri"), image.get("bufferView")) {
            (Some(uri), None) => {
                let data = embedded_data(uri)?;
                let mime = uri
                    .as_str()
                    .and_then(|s| s.strip_prefix("data:"))
                    .and_then(|s| s.split_once(';'))
                    .map(|(mime, _)| mime)
                    .ok_or_else(|| invalid("image MIME type"))?;
                check_texture(mime, &data)?;
                if let Some(declared) = image.get("mimeType").and_then(Value::as_str)
                    && declared != mime
                {
                    check_texture(declared, &data)?;
                }
            }
            (None, Some(id))
                if image["mimeType"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("image/")) =>
            {
                let view = lookup(views, id, "image bufferView")?;
                check_texture(image["mimeType"].as_str().unwrap(), view.data)?;
            }
            _ => return Err(invalid("image resource")),
        }
    }
    let textures = array(doc, "textures");
    for texture in textures {
        if let Some(sampler) = texture.get("sampler") {
            lookup(array(doc, "samplers"), sampler, "texture sampler")?;
        }
        let mut found = false;
        for source in std::iter::once(texture.get("source"))
            .chain(
                ["EXT_texture_webp", "KHR_texture_basisu", "MSFT_texture_dds"]
                    .map(|name| texture["extensions"][name].get("source")),
            )
            .flatten()
        {
            lookup(images, source, "texture source")?;
            found = true;
        }
        if !found {
            return Err(invalid("texture source"));
        }
    }
    for material in array(doc, "materials") {
        let pbr = &material["pbrMetallicRoughness"];
        for map in [
            pbr.get("baseColorTexture"),
            pbr.get("metallicRoughnessTexture"),
            material.get("normalTexture"),
            material.get("emissiveTexture"),
            material.get("occlusionTexture"),
        ]
        .into_iter()
        .flatten()
        {
            lookup(textures, &map["index"], "material texture")?;
        }
    }
    Ok(())
}

// All dense ranges, strides, counts and vertex indices have already been
// checked. Read directly from the views, without allocating per-vertex arrays.
fn has_surface(
    position: &Value,
    indices: Option<&Value>,
    count: usize,
    views: &[View<'_>],
) -> CoreResult<bool> {
    // Sparse accessors can override the base geometry. Do not interpret the
    // base alone as a degenerate mesh, or expand an untrusted sparse count.
    if position.get("sparse").is_some() || indices.is_some_and(|a| a.get("sparse").is_some()) {
        return Ok(true);
    }
    let component = number(&position["componentType"])? as u32;
    let width = component_size(component.into()).ok_or_else(|| invalid("accessor component"))?;
    let view = lookup(views, &position["bufferView"], "POSITION view")?;
    let vertices = view.elements(offset(position)?, number(&position["count"])?, width * 3)?;
    let vertex = |index: usize| -> CoreResult<[f32; 3]> {
        let bytes = vertices.get(index).ok_or_else(|| invalid("vertex index"))?;
        Ok(std::array::from_fn(|axis| {
            glb::component(&bytes[axis * width..][..width], component)
        }))
    };
    let indices = indices
        .map(|a| {
            let view = lookup(views, &a["bufferView"], "index view")?;
            view.elements(offset(a)?, count, index_size(&a["componentType"])?)
        })
        .transpose()?;
    for face in 0..count / 3 {
        let corner = |axis| {
            let corner = face * 3 + axis;
            let Some(indices) = &indices else {
                return vertex(corner);
            };
            let index = indices.get(corner).ok_or_else(|| invalid("vertex index"))?;
            vertex(unsigned(index) as usize)
        };
        let (a, b, c) = (corner(0)?, corner(1)?, corner(2)?);
        if !triangle_has_zero_area(a, b, c) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn check_scene(doc: &Value, surfaces: &[bool]) -> CoreResult<()> {
    let nodes = array(doc, "nodes");
    let scenes = array(doc, "scenes");
    for node in nodes {
        if let Some(mesh) = node.get("mesh") {
            lookup(surfaces, mesh, "node mesh")?;
        }
        for child in array(node, "children") {
            lookup(nodes, child, "child node")?;
        }
    }
    for scene in scenes {
        for node in array(scene, "nodes") {
            lookup(nodes, node, "scene node")?;
        }
    }
    let missing = || invalid("reachable nondegenerate triangle");
    if doc.get("scenes").is_none() && doc.get("scene").is_none() {
        // Some local mesh writers omit the scene graph entirely.
        return surfaces.contains(&true).then_some(()).ok_or_else(missing);
    }
    let scene = doc.get("scene").map_or(Ok(0), number)?;
    let scene = scenes.get(scene).ok_or_else(|| invalid("default scene"))?;
    let mut stack: Vec<_> = array(scene, "nodes").iter().collect();
    let mut seen = vec![false; nodes.len()];
    let mut visible = false;
    while let Some(id) = stack.pop() {
        let index = number(id)?;
        if std::mem::replace(&mut seen[index], true) {
            return Err(invalid("cyclic or repeated node"));
        }
        let node = &nodes[index];
        if let Some(mesh) = node.get("mesh") {
            visible |= surfaces[number(mesh)?];
        }
        stack.extend(array(node, "children"));
    }
    visible.then_some(()).ok_or_else(missing)
}

pub(crate) fn validate_generated_glb(bytes: &[u8]) -> CoreResult<AssetDescriptor> {
    validate_asset_size(bytes.len())?;
    let mut glb = GlbFile::parse(bytes)?;
    let descriptor = describe_glb(&glb)?;
    if glb.document["asset"]["version"] != "2.0" || descriptor.metadata["triangles"] == 0 {
        return Err(invalid("triangle mesh"));
    }
    if has_external_resources(&glb.document) {
        return Err(CoreError::InvalidInput(
            "Generated GLB must embed all buffers and images; external resources cannot be saved."
                .into(),
        ));
    }
    // Validate decompressed ranges, but keep the original bytes and metadata.
    if blender::has_meshopt(&glb) {
        blender::decode_meshopt(&mut glb)?;
    }
    let doc = &glb.document;
    let buffers = buffers(&glb)?;
    let views = array(doc, "bufferViews")
        .iter()
        .map(|view| {
            let bytes = lookup(&buffers, &view["buffer"], "buffer")?;
            let start = offset(view)?;
            let size = number(&view["byteLength"])?;
            let data = start
                .checked_add(size)
                .and_then(|end| bytes.get(start..end))
                .filter(|slice| !slice.is_empty())
                .ok_or_else(|| invalid("bufferView range"))?;
            let stride = view.get("byteStride").map(number).transpose()?;
            if stride.is_some_and(|n| !(4..=252).contains(&n) || !n.is_multiple_of(4)) {
                return Err(invalid("bufferView stride"));
            }
            Ok(View { data, stride })
        })
        .collect::<CoreResult<Vec<_>>>()?;
    check_materials(doc, &views)?;
    let raw = array(doc, "accessors");
    let accessors = raw
        .iter()
        .map(|a| accessor(a, &views))
        .collect::<CoreResult<Vec<_>>>()?;
    let mut surfaces = Vec::new();
    for mesh in array(doc, "meshes") {
        let mut surface = false;
        for primitive in array(mesh, "primitives") {
            let attributes = primitive["attributes"]
                .as_object()
                .ok_or_else(|| invalid("attributes"))?;
            let position = attributes
                .get("POSITION")
                .ok_or_else(|| invalid("POSITION"))?;
            let vertices = lookup(&accessors, position, "POSITION")?.count;
            let format = lookup(raw, position, "POSITION")?;
            if format["type"] != "VEC3"
                || !matches!(format["componentType"].as_u64(), Some(5120..=5123 | 5126))
            {
                return Err(invalid("POSITION type"));
            }
            for id in attributes.values() {
                if lookup(&accessors, id, "vertex attribute")?.count != vertices {
                    return Err(invalid("vertex attribute count"));
                }
            }
            let count = if let Some(id) = primitive.get("indices") {
                let indices = lookup(&accessors, id, "indices")?;
                let component = &lookup(raw, id, "indices")?["componentType"];
                let reserved = unsigned(&[255; 4][..index_size(component)?]) as usize;
                if indices
                    .max_index
                    .is_none_or(|i| i >= vertices || i == reserved)
                {
                    return Err(invalid("vertex index"));
                }
                indices.count
            } else {
                vertices
            };
            if primitive.get("mode").map_or(Ok(4), number)? == 4 {
                if count % 3 != 0 {
                    return Err(invalid("triangle count"));
                }
                let indices = primitive
                    .get("indices")
                    .map(|id| lookup(raw, id, "indices"))
                    .transpose()?;
                surface = surface || has_surface(format, indices, count, &views)?;
            }
            if let Some(id) = primitive.get("material") {
                lookup(array(doc, "materials"), id, "primitive material")?;
            }
        }
        surfaces.push(surface);
    }
    check_scene(doc, &surfaces)?;
    Ok(descriptor)
}

#[test]
fn embedded_images_accept_alignment_padding_but_not_trailing_payloads() {
    let mut data = super::test_png_with_dimensions(512, 512);
    data.extend_from_slice(b"   ");
    check_texture("image/png", &data).unwrap();
    data.push(0);
    assert!(check_texture("image/png", &data).is_err());
}
