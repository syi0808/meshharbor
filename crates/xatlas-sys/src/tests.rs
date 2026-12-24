use std::ffi::{CStr, c_char};

use super::{
    AtlasInput, AtlasResult, AtlasSettings, MAX_ATLAS_TEXELS, SurfaceIndex,
    unwrap_and_bake_internal,
};

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

fn png_chunk(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend((data.len() as u32).to_be_bytes());
    output.extend(kind);
    output.extend(data);
    // stb_image does not verify chunk checksums.
    output.extend([0; 4]);
}

/// An 8-bit RGBA PNG whose compressed payload is supplied by the caller.
fn rgba_png(width: u32, height: u32, idat: &[u8]) -> Vec<u8> {
    let mut png = PNG_SIGNATURE.to_vec();
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 6, 0, 0, 0]);
    png_chunk(&mut png, b"IHDR", &header);
    png_chunk(&mut png, b"IDAT", idat);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

fn solid_png(color: [u8; 4]) -> Vec<u8> {
    let mut idat = vec![0x78, 0x01, 0x01, 5, 0, !5, 0xff, 0];
    idat.extend(color);
    idat.extend([0; 4]);
    rgba_png(1, 1, &idat)
}

/// A zlib stream that expands to at least `length` zero bytes.
fn zeros(length: usize) -> Vec<u8> {
    let mut stream = vec![0x78, 0x01];
    let (mut bits, mut used) = (0u32, 0);
    let mut push = |value: u32, count: u32| {
        bits |= value << used;
        used += count;
        while used >= 8 {
            stream.push(bits as u8);
            bits >>= 8;
            used -= 8;
        }
    };
    push(0b011, 3); // final block, fixed Huffman codes
    push(0b0000_1100, 8); // literal 0
    for _ in 0..length.div_ceil(258) {
        push(0b1010_0011, 8); // length 258
        push(0, 5); // distance 1
    }
    push(0, 7); // end of block
    push(0, 7);
    stream.extend([0; 4]);
    stream
}

fn bake(
    positions: &[[f32; 3]],
    indices: &[u32],
    base_png: &[u8],
    settings: AtlasSettings,
) -> Result<AtlasResult, String> {
    bake_within(positions, indices, base_png, settings, MAX_ATLAS_TEXELS)
}

fn bake_within(
    positions: &[[f32; 3]],
    indices: &[u32],
    base_png: &[u8],
    settings: AtlasSettings,
    max_texels: u32,
) -> Result<AtlasResult, String> {
    unwrap_and_bake_internal(
        AtlasInput {
            positions,
            normals: None,
            original_uv: &vec![[0.5, 0.5]; positions.len()],
            indices,
            base_png,
            mr_png: &solid_png([255; 4]),
        },
        settings,
        None,
        max_texels,
    )
}

#[test]
fn disconnected_charts_get_separate_islands_and_same_chart_gutters() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
    ];
    let result = bake(
        &positions,
        &[0, 1, 2, 3, 4, 5],
        &solid_png([10, 20, 30, 255]),
        AtlasSettings {
            resolution: 128,
            padding: 8,
        },
    )
    .unwrap();
    assert_eq!(result.indices.len(), 6);
    assert_eq!(result.uv.len(), result.xref.len());
    assert!(result.chart_count >= 2);
    assert!(result.covered_texels > 0);
    assert!(result.gutter_texels > 0);
    assert!(result.base_color_png.starts_with(PNG_SIGNATURE));
    assert!(result.metallic_roughness_png.starts_with(PNG_SIGNATURE));
}

const TRIANGLE: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

#[test]
fn rejects_png_data_that_expands_past_its_declared_size() {
    let settings = AtlasSettings {
        resolution: 64,
        padding: 2,
    };
    // Extra scanlines are tolerated; a megabyte for one pixel is not.
    let padded = rgba_png(1, 1, &zeros(1000));
    bake(&TRIANGLE, &[0, 1, 2], &padded, settings).unwrap();
    let bomb = rgba_png(1, 1, &zeros(1 << 20));
    assert!(bomb.len() < 8 * 1024);
    let error = bake(&TRIANGLE, &[0, 1, 2], &bomb, settings).unwrap_err();
    assert!(error.contains("expands beyond"), "{error}");
}

#[test]
fn repacks_an_atlas_that_overshoots_the_texel_limit() {
    // An equilateral triangle fills half its bounds, less than the utilization
    // xatlas assumes, so its first packing overshoots the requested size. The
    // smaller limit stands in for 4096, where the images take long to encode.
    let triangle = [[0.0; 3], [1.0, 0.0, 0.0], [0.5, 0.866, 0.0]];
    let settings = AtlasSettings {
        resolution: 256,
        padding: 8,
    };
    let png = solid_png([10, 20, 30, 255]);
    let first = bake(&triangle, &[0, 1, 2], &png, settings).unwrap();
    assert!(first.width * first.height > 256 * 256);
    let square = bake_within(&triangle, &[0, 1, 2], &png, settings, 256 * 256).unwrap();
    let largest = square.width.max(square.height);
    assert!((230..=256).contains(&largest), "{largest}");

    // A long strip keeps its density instead of shrinking to one short side.
    let strip = [
        [0.0; 3],
        [40.0, 0.0, 0.0],
        [40.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let result = bake_within(&strip, &[0, 1, 2, 0, 2, 3], &png, settings, 256 * 256).unwrap();
    assert!(result.width * result.height <= 256 * 256);
    assert!(result.width.max(result.height) > 512);
}

/// Decode with the stb_image build linked into this crate.
fn decode_rgba(png: &[u8]) -> (usize, Vec<[u8; 4]>) {
    let (mut width, mut height, mut channels) = (0, 0, 0);
    // SAFETY: the slice covers `png.len()` bytes, and stb returns four bytes
    // for each pixel of the reported size or null.
    unsafe {
        let pixels = stbi_load_from_memory(
            png.as_ptr(),
            png.len() as i32,
            &mut width,
            &mut height,
            &mut channels,
            4,
        );
        assert!(!pixels.is_null());
        let size = (width * height) as usize;
        let copy = std::slice::from_raw_parts(pixels.cast::<[u8; 4]>(), size).to_vec();
        stbi_image_free(pixels.cast());
        (width as usize, copy)
    }
}

#[test]
fn charts_smaller_than_a_texel_are_still_textured() {
    // Two large faces set the scale. The rest are far smaller than a texel.
    let mut positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
    positions.extend([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]);
    let mut state = 43u32;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    for _ in 0..600 {
        let corner = [random(), random(), random()];
        let mut near = || corner.map(|axis| axis + 1e-4 * random());
        positions.extend([near(), near(), near()]);
    }
    // The caller scales meshes so that xatlas does not drop small faces.
    for position in positions.iter_mut().flatten() {
        *position *= 1024.0;
    }
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    let settings = AtlasSettings {
        resolution: 256,
        padding: 4,
    };
    let result = bake(&positions, &indices, &solid_png([255; 4]), settings).unwrap();
    for png in [&result.base_color_png, &result.metallic_roughness_png] {
        let (width, pixels) = decode_rgba(png);
        // Filter the texture at each face centre, as a renderer does.
        let darkened = result
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|face| {
                let [(x, fx), (y, fy)] =
                    [(0, result.width), (1, result.height)].map(|(axis, size)| {
                        let sum: f32 = face.iter().map(|&i| result.uv[i as usize][axis]).sum();
                        let texel = sum / 3.0 * size as f32 - 0.5;
                        (texel.floor() as usize, texel.fract())
                    });
                let at = |x: usize, y: usize| f32::from(pixels[y * width + x][0]);
                let top = at(x, y) * (1.0 - fx) + at(x + 1, y) * fx;
                let bottom = at(x, y + 1) * (1.0 - fx) + at(x + 1, y + 1) * fx;
                top * (1.0 - fy) + bottom * fy < 254.0
            })
            .count();
        assert_eq!(darkened, 0);
    }
}

unsafe extern "C" {
    fn stbi_load_from_memory(
        bytes: *const u8,
        length: i32,
        width: *mut i32,
        height: *mut i32,
        channels: *mut i32,
        desired_channels: i32,
    ) -> *mut u8;
    fn stbi_image_free(pixels: *mut std::ffi::c_void);
    fn meshharbor_atlas_project_point(
        point: *const f32,
        normal: *const f32,
        positions: *const f32,
        vertex_count: u32,
        indices: *const u32,
        index_count: u32,
        max_distance: f32,
        outcome: *mut u32,
        triangle: *mut u32,
        barycentric: *mut f32,
        distance: *mut f32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
}

const NO_NORMAL: u32 = 1;
const NO_HIT: u32 = 2;
const BACKFACE: u32 = 3;
const AMBIGUOUS: u32 = 4;

#[derive(Debug, PartialEq)]
struct Hit {
    triangle: u32,
    barycentric: [f32; 3],
    distance: f32,
}

/// Query the shipped C++ projection. An error carries its rejection code.
fn project(
    point: [f32; 3],
    normal: [f32; 3],
    positions: &[[f32; 3]],
    indices: &[u32],
    max_distance: f32,
) -> Result<Hit, u32> {
    assert!(indices.iter().all(|&i| (i as usize) < positions.len()));
    let (mut outcome, mut hit) = (
        u32::MAX,
        Hit {
            triangle: u32::MAX,
            barycentric: [f32::NAN; 3],
            distance: f32::NAN,
        },
    );
    let mut error = [0 as c_char; 256];
    // SAFETY: every pointer covers the length passed with it, and the indices
    // were checked against the position count.
    let status = unsafe {
        meshharbor_atlas_project_point(
            point.as_ptr(),
            normal.as_ptr(),
            positions.as_ptr().cast(),
            positions.len() as u32,
            indices.as_ptr(),
            indices.len() as u32,
            max_distance,
            &mut outcome,
            &mut hit.triangle,
            hit.barycentric.as_mut_ptr(),
            &mut hit.distance,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    let message = unsafe { CStr::from_ptr(error.as_ptr()) };
    assert_eq!(status, 0, "{}", message.to_string_lossy());
    if outcome == 0 { Ok(hit) } else { Err(outcome) }
}

#[test]
fn surface_projection_reports_barycentrics_and_distance() {
    let up = [0.0, 0.0, 1.0];
    let query = |point, normal| project(point, normal, &TRIANGLE, &[0, 1, 2], 0.2);
    let hit = query([0.25, 0.25, 0.1], up).unwrap();
    assert_eq!(hit.triangle, 0);
    assert!((hit.distance - 0.1).abs() < 1e-5);
    for (actual, expected) in hit.barycentric.iter().zip([0.5, 0.25, 0.25]) {
        assert!((actual - expected).abs() < 1e-5);
    }
    // Outside the face, the closest point lies on an edge or a corner.
    let edge = query([0.5, -0.1, 0.0], up).unwrap();
    assert!((edge.barycentric[0] - 0.5).abs() < 1e-5 && edge.barycentric[2] == 0.0);
    assert_eq!(
        query([-0.1, -0.1, 0.0], up).unwrap().barycentric,
        [1.0, 0.0, 0.0]
    );
    assert_eq!(query([0.25, 0.25, 0.3], up), Err(NO_HIT));
    assert_eq!(query([0.25, 0.25, 0.1], [0.0, 0.0, -1.0]), Err(BACKFACE));
    assert_eq!(query([0.25, 0.25, 0.1], [0.0; 3]), Err(NO_NORMAL));
}

#[test]
fn surface_projection_marks_close_opposing_shells_ambiguous() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.01],
        [0.0, 1.0, 0.01],
        [1.0, 0.0, 0.01],
    ];
    let query = |z| {
        project(
            [0.25, 0.25, z],
            [0.0, 0.0, 1.0],
            &positions,
            &[0, 1, 2, 3, 4, 5],
            0.1,
        )
    };
    assert_eq!(query(0.005), Err(AMBIGUOUS));
    assert_eq!(query(-0.05).unwrap().triangle, 0);
}

#[test]
fn surface_projection_searches_every_bvh_node() {
    // A 20x20 height field is large enough to build a multi-level tree.
    const SIDE: u32 = 20;
    let height = |x: u32, y: u32| ((x * 7 + y * 3) % 5) as f32 * 0.02;
    let positions: Vec<[f32; 3]> = (0..=SIDE)
        .flat_map(|y| (0..=SIDE).map(move |x| [x as f32, y as f32, height(x, y)]))
        .collect();
    let indices: Vec<u32> = (0..SIDE)
        .flat_map(|y| (0..SIDE).map(move |x| y * (SIDE + 1) + x))
        .flat_map(|a| [a, a + 1, a + SIDE + 2, a, a + SIDE + 2, a + SIDE + 1])
        .collect();
    for (face, corners) in indices.as_chunks::<3>().0.iter().enumerate() {
        let [a, b, c] = [corners[0], corners[1], corners[2]].map(|i| positions[i as usize]);
        let center = std::array::from_fn(|axis| (a[axis] + b[axis] + c[axis]) / 3.0);
        let hit = project(center, [0.0, 0.0, 1.0], &positions, &indices, 0.5).unwrap();
        assert_eq!(hit.triangle, face as u32);
        assert!(hit.distance < 1e-5);
    }
}

#[test]
fn a_surface_index_finds_the_nearest_face_and_leaves_out_empty_ones() {
    // A flat face at z = 0, one facing down at z = 1, and one without an area.
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.2, 0.2, 0.4],
    ];
    let indices = [0, 1, 2, 3, 5, 4, 6, 6, 6];
    let surface = SurfaceIndex::new(&positions, &indices).unwrap();
    let up = [0.0, 0.0, 1.0];
    let (distance, cosine) = surface.nearest([0.2, 0.2, 0.4], up);
    assert!((distance - 0.4).abs() < 1e-6 && cosine == 1.0);
    let (distance, cosine) = surface.nearest([0.2, 0.2, 0.9], up);
    assert!((distance - 0.1).abs() < 1e-6 && cosine == -1.0);
    // Nothing limits the distance, and an edge or a corner may be nearest.
    let (distance, _) = surface.nearest([1003.0, 4.0, 0.0], up);
    assert!((distance - 1002.008).abs() < 1e-3);

    assert!(SurfaceIndex::new(&positions, &[6, 6, 6]).is_err());
    assert!(SurfaceIndex::new(&positions, &[]).is_err());
    assert!(SurfaceIndex::new(&positions, &[0, 1]).is_err());
    assert!(SurfaceIndex::new(&positions, &[0, 1, 7]).is_err());
    assert!(SurfaceIndex::new(&[[f32::NAN; 3]; 3], &[0, 1, 2]).is_err());
}
