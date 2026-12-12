//! Workers only hand us one file. Unlike a user's import, an incomplete model
//! cannot be fixed by supplying sibling files after the work directory is gone.
use std::borrow::Cow;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::Value;

use super::{
    AssetDescriptor, GlbFile, array, blender, component_size, describe_glb, validate_asset_size,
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

fn embedded_data(uri: &Value) -> CoreResult<Vec<u8>> {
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
    // Verify the last element before walking any accessor. Never allocate a
    // vector based on an accessor's declared count.
    fn elements(
        &self,
        start: usize,
        count: usize,
        width: usize,
    ) -> CoreResult<impl Iterator<Item = &[u8]>> {
        let stride = self.stride.unwrap_or(width);
        let end = count
            .checked_sub(1)
            .and_then(|n| n.checked_mul(stride))
            .and_then(|n| n.checked_add(width))
            .and_then(|n| start.checked_add(n));
        if stride < width || end.is_none_or(|end| end > self.data.len()) {
            return Err(invalid("accessor range"));
        }
        Ok(self.data[start..]
            .chunks(stride)
            .take(count)
            .map(move |row| &row[..width]))
    }
}

fn unsigned(bytes: &[u8]) -> usize {
    let mut value = [0; 4];
    value[..bytes.len()].copy_from_slice(bytes);
    u32::from_le_bytes(value) as usize
}

fn index_size(value: &Value) -> CoreResult<usize> {
    match value.as_u64() {
        Some(5121) => Ok(1),
        Some(5123) => Ok(2),
        Some(5125) => Ok(4),
        _ => Err(invalid("index component type")),
    }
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
    let unit = component_size(component).map_err(|_| invalid("accessor component"))?;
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
            for value in values {
                *max = (*max).max(unsigned(value));
            }
        } else if component == 5126 {
            for value in values {
                if value
                    .chunks_exact(4)
                    .any(|b| !f32::from_le_bytes(b.try_into().unwrap()).is_finite())
                {
                    return Err(invalid("floating-point attribute"));
                }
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
        for index in view.elements(offset(indices)?, n, unit)?.map(unsigned) {
            if index >= count || last.is_some_and(|prev| prev >= index) {
                return Err(invalid("sparse index"));
            }
            last = Some(index);
        }
        validate(&sparse["values"], n)?;
    }
    Ok(Accessor { count, max_index })
}

fn check_materials(doc: &Value, views: &[View<'_>]) -> CoreResult<()> {
    let images = array(doc, "images");
    for image in images {
        match (image.get("uri"), image.get("bufferView")) {
            (Some(uri), None) => {
                embedded_data(uri)?;
            }
            (None, Some(id))
                if image["mimeType"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("image/")) =>
            {
                lookup(views, id, "image bufferView")?;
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

pub(crate) fn validate_generated_glb(bytes: &[u8]) -> CoreResult<AssetDescriptor> {
    validate_asset_size(bytes.len())?;
    let mut glb = GlbFile::parse(bytes)?;
    let descriptor = describe_glb(&glb)?;
    if glb.document["asset"]["version"] != "2.0" || descriptor.metadata["triangles"] == 0 {
        return Err(invalid("triangle mesh"));
    }
    if glb.has_external_resources() {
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
    for primitive in array(doc, "meshes")
        .iter()
        .flat_map(|mesh| array(mesh, "primitives"))
    {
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
            let reserved = unsigned(&[255; 4][..index_size(component)?]);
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
        if primitive.get("mode").map_or(Ok(4), number)? == 4 && count % 3 != 0 {
            return Err(invalid("triangle count"));
        }
        if let Some(id) = primitive.get("material") {
            lookup(array(doc, "materials"), id, "primitive material")?;
        }
    }
    Ok(descriptor)
}
