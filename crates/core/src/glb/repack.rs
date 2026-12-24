//! Lay the binary chunk out again after an edit replaced some of its data.

use super::{GlbFile, access::buffer_view_range};
use crate::CoreError;
use serde_json::{Value, json};
use std::collections::HashMap;

/// Every buffer view the document refers to, whatever refers to it. Extensions
/// follow the core property name, so theirs are found and renumbered too.
fn visit_view_references(value: &mut Value, visit: &mut impl FnMut(&mut Value)) {
    match value {
        Value::Object(fields) => {
            for (key, field) in fields {
                if key == "bufferView" {
                    visit(field);
                } else {
                    visit_view_references(field, visit);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                visit_view_references(item, visit);
            }
        }
        _ => {}
    }
}

/// Rebuild the binary from the views still in use. `replacements` holds new
/// contents by view index; every other view keeps its bytes.
pub(super) fn repack(
    glb: &mut GlbFile,
    mut replacements: HashMap<usize, Vec<u8>>,
) -> Result<(), CoreError> {
    let binary = glb.binary.take().unwrap_or_default();
    let mut used = Vec::new();
    visit_view_references(&mut glb.document, &mut |view| {
        used.extend(view.as_u64().map(|view| view as usize));
    });
    used.sort_unstable();
    used.dedup();

    let mut packed = Vec::with_capacity(binary.len());
    let mut views = Vec::with_capacity(used.len());
    for index in &used {
        packed.resize(packed.len().next_multiple_of(4), 0);
        let offset = packed.len();
        if let Some(bytes) = replacements.remove(index) {
            packed.extend_from_slice(&bytes);
        } else {
            packed.extend_from_slice(
                &binary[buffer_view_range(&glb.document, *index, binary.len())?],
            );
        }
        let mut view = glb.document["bufferViews"][*index].clone();
        view["buffer"] = json!(0);
        view["byteOffset"] = json!(offset);
        view["byteLength"] = json!(packed.len() - offset);
        views.push(view);
    }
    visit_view_references(&mut glb.document, &mut |view| {
        if let Some(index) = view.as_u64().map(|view| view as usize) {
            *view = json!(used.binary_search(&index).expect("collected above"));
        }
    });
    glb.document["bufferViews"] = json!(views);
    glb.document["buffers"][0]["byteLength"] = json!(packed.len());
    glb.binary = Some(packed);
    Ok(())
}
