//! Measure how far the surface of one model is from the surface of another.
//!
//! Both surfaces are sampled evenly by area, and every sample looks for the
//! nearest point of the other surface, wherever on a triangle that is. Nothing
//! is aligned first: models that differ in place or scale are far apart.

use std::time::{Duration, Instant};

use meshharbor_atlas_baker::SurfaceIndex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    CoreError, CoreResult, OperationCore,
    glb::{SceneTriangles, read_scene_triangles},
    operation::mesh_source_artifact,
    parallel,
};

pub const MESH_COMPARE_OPERATION: &str = "mesh.compare";
pub const DEFAULT_COMPARE_SAMPLES: u32 = 100_000;
pub const MIN_COMPARE_SAMPLES: u32 = 1_000;
pub const MAX_COMPARE_SAMPLES: u32 = 1_000_000;
/// Two models of this size need up to about 1 GiB.
const MAX_TRIANGLES: usize = 2_000_000;
/// Usually a second is enough. But the center of a sphere is equally far from
/// all of it, and no tree helps to find the nearest triangle there.
const TIME_LIMIT: Duration = Duration::from_secs(60);
/// Share of the reference's diagonal within which a sample counts as matched.
const MATCH_DISTANCE: f64 = 0.01;
const SEED: u64 = 0x4d65_7368_5269_6731;
/// Samples that one thread takes at a time.
const BATCH: usize = 1024;

/// How far a model is from a reference model.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MeshComparison {
    pub asset_id: String,
    pub reference_asset_id: String,
    /// Sampled points on each surface.
    pub samples: u32,
    pub model: SurfaceSize,
    pub reference: SurfaceSize,
    /// Symmetric Chamfer distance: the average of the two mean distances.
    pub chamfer: Distance,
    /// Symmetric Hausdorff distance: the larger of the two directions.
    pub hausdorff: Hausdorff,
    /// From the model to the nearest point of the reference. Large where the model
    /// has something extra.
    pub model_to_reference: DirectedDistance,
    /// From the reference to the nearest point of the model. Large where the model
    /// lacks something.
    pub reference_to_model: DirectedDistance,
    pub f_score: FScore,
    /// How parallel the surfaces are at matching points, from 0 to 1, whichever
    /// side they face.
    pub normal_agreement: f64,
    /// Share of matching points where the surfaces face opposite sides.
    pub flipped_normals: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SurfaceSize {
    /// Triangles in the scene. A mesh shown by several nodes counts each time.
    pub triangles: u64,
    /// In square model units.
    pub area: f64,
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Of the bounding box, in model units.
    pub diagonal: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
pub struct Distance {
    /// In model units.
    pub value: f64,
    /// As a share of the diagonal of the reference's bounding box.
    pub relative: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Hausdorff {
    pub max: Distance,
    /// 95% of the samples are closer. Unlike the maximum, a few stray triangles do
    /// not decide it.
    pub p95: Distance,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DirectedDistance {
    pub mean: Distance,
    pub p95: Distance,
    pub max: Distance,
}

/// Share of the surfaces that match within a distance.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FScore {
    /// Harmonic mean of precision and recall, from 0 to 1.
    pub score: f64,
    /// Share of the model that is near the reference.
    pub precision: f64,
    /// Share of the reference that is near the model.
    pub recall: f64,
    pub threshold: Distance,
}

impl OperationCore {
    /// Compare two stored models or versions. Reads both and changes nothing.
    pub fn compare_meshes(
        &self,
        asset_id: &str,
        reference_asset_id: &str,
        samples: Option<u32>,
    ) -> CoreResult<MeshComparison> {
        let samples = samples.unwrap_or(DEFAULT_COMPARE_SAMPLES);
        if !(MIN_COMPARE_SAMPLES..=MAX_COMPARE_SAMPLES).contains(&samples) {
            return Err(CoreError::InvalidInput(format!(
                "samples must be from {MIN_COMPARE_SAMPLES} to {MAX_COMPARE_SAMPLES}."
            )));
        }
        let assets = [
            self.mesh_asset(asset_id)?,
            self.mesh_asset(reference_asset_id)?,
        ];
        let scenes = parallel::map(
            &assets,
            2,
            |asset, _| {
                let model = self
                    .store()
                    .read_artifact(&mesh_source_artifact(asset)?.id)?;
                read_scene_triangles(&model.bytes, MAX_TRIANGLES)
            },
            || Ok(()),
        )?;
        compare(
            &scenes[0],
            &scenes[1],
            samples,
            assets.map(|asset| asset.id),
            TIME_LIMIT,
        )
    }
}

fn compare(
    model: &SceneTriangles,
    reference: &SceneTriangles,
    samples: u32,
    [asset_id, reference_asset_id]: [String; 2],
    time_limit: Duration,
) -> CoreResult<MeshComparison> {
    let started = Instant::now();
    let in_time = || {
        if started.elapsed() < time_limit {
            return Ok(());
        }
        Err(CoreError::OperationUnavailable(format!(
            "The comparison was stopped after {} seconds. Use fewer samples or simplify the models first.",
            time_limit.as_secs()
        )))
    };
    let sizes = [measure(model, "model")?, measure(reference, "reference")?];
    let frame = Frame::around(&sizes[1]);
    let surfaces = parallel::map(
        &[(model, &sizes[0]), (reference, &sizes[1])],
        2,
        |(scene, size), _| {
            Ok((
                scene
                    .positions
                    .iter()
                    .map(|position| frame.place(*position))
                    .collect::<Vec<_>>(),
                sample(scene, size.area, samples as usize, &frame),
            ))
        },
        || Ok(()),
    )?;
    let trees = parallel::map(
        &[
            (&surfaces[0].0, &model.indices),
            (&surfaces[1].0, &reference.indices),
        ],
        2,
        |(positions, indices), _| {
            SurfaceIndex::new(positions, indices).map_err(|error| {
                CoreError::InvalidInput(format!("The surface cannot be searched: {error}."))
            })
        },
        || Ok(()),
    )?;
    let forward = Matches::find(&surfaces[0].1, &trees[1], in_time)?;
    let backward = Matches::find(&surfaces[1].1, &trees[0], in_time)?;

    let distance = |relative: f64| Distance {
        value: relative * sizes[1].diagonal,
        relative,
    };
    let directed = |matches: &Matches| DirectedDistance {
        mean: distance(matches.mean),
        p95: distance(matches.p95),
        max: distance(matches.max),
    };
    let (precision, recall) = (forward.matched, backward.matched);
    let score = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let [model, reference] = sizes.clone();
    Ok(MeshComparison {
        asset_id,
        reference_asset_id,
        samples,
        model,
        reference,
        chamfer: distance((forward.mean + backward.mean) / 2.0),
        hausdorff: Hausdorff {
            max: distance(forward.max.max(backward.max)),
            p95: distance(forward.p95.max(backward.p95)),
        },
        model_to_reference: directed(&forward),
        reference_to_model: directed(&backward),
        f_score: FScore {
            score,
            precision,
            recall,
            threshold: distance(MATCH_DISTANCE),
        },
        normal_agreement: (forward.parallel + backward.parallel) / 2.0,
        flipped_normals: (forward.flipped + backward.flipped) / 2.0,
    })
}

fn corners(scene: &SceneTriangles) -> impl Iterator<Item = [[f64; 3]; 3]> {
    scene
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|triangle| triangle.map(|index| scene.positions[index as usize]))
}

/// A vector along the normal, twice as long as the area.
fn area_vector([a, b, c]: [[f64; 3]; 3]) -> [f64; 3] {
    let u: [f64; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
    let v: [f64; 3] = std::array::from_fn(|axis| c[axis] - a[axis]);
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn length(vector: [f64; 3]) -> f64 {
    vector.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn measure(scene: &SceneTriangles, name: &str) -> CoreResult<SurfaceSize> {
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut area = 0.0;
    for triangle in corners(scene) {
        area += length(area_vector(triangle)) / 2.0;
        for corner in triangle {
            for axis in 0..3 {
                min[axis] = min[axis].min(corner[axis]);
                max[axis] = max[axis].max(corner[axis]);
            }
        }
    }
    if !(area > 0.0 && area.is_finite()) {
        return Err(CoreError::InvalidInput(format!(
            "The {name} has no surface to compare."
        )));
    }
    Ok(SurfaceSize {
        triangles: (scene.indices.len() / 3) as u64,
        area,
        min,
        max,
        diagonal: length(std::array::from_fn(|axis| max[axis] - min[axis])),
    })
}

/// Coordinates in which the reference is one unit large and centered, so that
/// single precision is enough for the search.
struct Frame {
    center: [f64; 3],
    scale: f64,
}

impl Frame {
    fn around(size: &SurfaceSize) -> Self {
        Self {
            center: std::array::from_fn(|axis| (size.min[axis] + size.max[axis]) / 2.0),
            scale: 1.0 / size.diagonal,
        }
    }

    fn place(&self, position: [f64; 3]) -> [f32; 3] {
        std::array::from_fn(|axis| ((position[axis] - self.center[axis]) * self.scale) as f32)
    }
}

struct Sample {
    point: [f32; 3],
    normal: [f32; 3],
}

/// Points spread evenly over the area, the same ones every time. Each of the
/// equal parts of the area gets one, at a random place in it.
fn sample(scene: &SceneTriangles, area: f64, count: usize, frame: &Frame) -> Vec<Sample> {
    let mut random = Random(SEED);
    let step = area / count as f64;
    let mut samples = Vec::with_capacity(count);
    let mut covered = 0.0;
    let mut next = random.unit() * step;
    let mut last = None;
    for triangle in corners(scene) {
        let vector = area_vector(triangle);
        let twice = length(vector);
        if twice == 0.0 {
            continue;
        }
        let normal = vector.map(|value| (value / twice) as f32);
        last = Some((triangle, normal));
        covered += twice / 2.0;
        while next < covered && samples.len() < count {
            samples.push(random.sample(triangle, normal, frame));
            next = (samples.len() as f64 + random.unit()) * step;
        }
    }
    // Rounding can leave the end of the last part just outside the area.
    while let Some((triangle, normal)) = last
        && samples.len() < count
    {
        samples.push(random.sample(triangle, normal, frame));
    }
    samples
}

/// SplitMix64. Enough for spreading points, and the same on every machine.
struct Random(u64);

impl Random {
    /// From 0 up to but not including 1.
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ value >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ value >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((value ^ value >> 31) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn sample(&mut self, [a, b, c]: [[f64; 3]; 3], normal: [f32; 3], frame: &Frame) -> Sample {
        let across = self.unit().sqrt();
        let along = self.unit() * across;
        let position = std::array::from_fn(|axis| {
            a[axis] * (1.0 - across) + b[axis] * (across - along) + c[axis] * along
        });
        Sample {
            point: frame.place(position),
            normal,
        }
    }
}

/// What the samples of one surface found on the other, relative to the frame.
struct Matches {
    mean: f64,
    p95: f64,
    max: f64,
    /// Share of samples within [`MATCH_DISTANCE`].
    matched: f64,
    /// Mean cosine between the surfaces, whichever side they face.
    parallel: f64,
    /// Share of samples whose match faces the other side.
    flipped: f64,
}

impl Matches {
    fn find(
        samples: &[Sample],
        other: &SurfaceIndex<'_>,
        in_time: impl Fn() -> CoreResult<()>,
    ) -> CoreResult<Self> {
        let batches: Vec<_> = samples.chunks(BATCH).collect();
        let found = parallel::map(
            &batches,
            parallel::available_threads(),
            |batch, stop| {
                batch
                    .iter()
                    .map(|sample| {
                        stop.check()?;
                        Ok(other.nearest(sample.point, sample.normal))
                    })
                    .collect::<CoreResult<Vec<_>>>()
            },
            in_time,
        )?
        .concat();
        if found.iter().any(|(distance, _)| !distance.is_finite()) {
            return Err(CoreError::InvalidInput(
                "The models are too far apart in size or place to be compared.".into(),
            ));
        }
        let count = found.len() as f64;
        let share = |matches: &dyn Fn(&(f32, f32)) -> bool| {
            found.iter().filter(|found| matches(found)).count() as f64 / count
        };
        let matched = share(&|(distance, _)| f64::from(*distance) <= MATCH_DISTANCE);
        let flipped = share(&|(_, cosine)| *cosine < 0.0);
        let parallel = found
            .iter()
            .map(|(_, cosine)| f64::from(cosine.abs().min(1.0)))
            .sum::<f64>()
            / count;
        let mut distances: Vec<f32> = found.into_iter().map(|(distance, _)| distance).collect();
        distances.sort_unstable_by(f32::total_cmp);
        let rank = (distances.len() * 95).div_ceil(100) - 1;
        Ok(Self {
            mean: distances.iter().map(|value| f64::from(*value)).sum::<f64>() / count,
            p95: distances[rank].into(),
            max: distances[distances.len() - 1].into(),
            matched,
            parallel,
            flipped,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MeshOperation, glb::encode_triangle_geometry_glb};
    use meshharbor_atlas_baker::glb::GlbFile;
    use serde_json::{Value, json};

    type Mesh = (Vec<[f32; 3]>, Vec<u32>);

    /// A square of `side` cells over x and y from 0 to `width` and 0 to 1.
    fn plane(width: f32, z: f32) -> Mesh {
        const SIDE: u32 = 8;
        let step = |value: u32| value as f32 / SIDE as f32;
        let positions = (0..=SIDE)
            .flat_map(|y| (0..=SIDE).map(move |x| [step(x) * width, step(y), z]))
            .collect();
        let indices = (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| y * (SIDE + 1) + x))
            .flat_map(|a| [a, a + 1, a + SIDE + 2, a, a + SIDE + 2, a + SIDE + 1])
            .collect();
        (positions, indices)
    }

    fn sphere(radius: f32) -> Mesh {
        const RINGS: u32 = 96;
        const SECTORS: u32 = 2 * RINGS;
        let positions = (0..=RINGS)
            .flat_map(|ring| (0..=SECTORS).map(move |sector| (ring, sector)))
            .map(|(ring, sector)| {
                let (polar, around) = (
                    f64::from(ring) / f64::from(RINGS) * std::f64::consts::PI,
                    f64::from(sector) / f64::from(SECTORS) * std::f64::consts::TAU,
                );
                [
                    polar.sin() * around.cos(),
                    polar.sin() * around.sin(),
                    polar.cos(),
                ]
                .map(|value| (value * f64::from(radius)) as f32)
            })
            .collect();
        let indices = (0..RINGS)
            .flat_map(|ring| (0..SECTORS).map(move |sector| ring * (SECTORS + 1) + sector))
            .flat_map(|a| {
                let below = a + SECTORS + 1;
                [a, below, a + 1, a + 1, below, below + 1]
            })
            .collect();
        (positions, indices)
    }

    fn glb((positions, indices): &Mesh) -> Vec<u8> {
        encode_triangle_geometry_glb(positions, indices, "test").unwrap()
    }

    /// The same geometry under other nodes.
    fn with_nodes(mesh: &Mesh, nodes: Value) -> Vec<u8> {
        let mut file = GlbFile::parse(&glb(mesh)).unwrap();
        file.document["nodes"] = nodes;
        file.write().unwrap()
    }

    fn compare_glbs(model: &[u8], reference: &[u8], samples: u32) -> CoreResult<MeshComparison> {
        compare(
            &read_scene_triangles(model, MAX_TRIANGLES)?,
            &read_scene_triangles(reference, MAX_TRIANGLES)?,
            samples,
            ["model".into(), "reference".into()],
            TIME_LIMIT,
        )
    }

    fn near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} is not {expected}"
        );
    }

    #[test]
    fn a_model_does_not_differ_from_itself() {
        for mesh in [plane(1.0, 0.0), sphere(250.0)] {
            let glb = glb(&mesh);
            let result = compare_glbs(&glb, &glb, 20_000).unwrap();
            near(result.hausdorff.max.relative, 0.0, 1e-6);
            near(result.chamfer.relative, 0.0, 1e-7);
            assert_eq!(result.f_score.score, 1.0);
            near(result.normal_agreement, 1.0, 1e-6);
            assert_eq!(result.flipped_normals, 0.0);
            // The same points are used every time.
            let again = compare_glbs(&glb, &glb, 20_000).unwrap();
            assert_eq!(json!(result), json!(again));
        }
    }

    #[test]
    fn parallel_planes_are_their_offset_apart() {
        let reference = glb(&plane(1.0, 0.0));
        for (offset, score) in [(0.01, 1.0), (0.25, 0.0)] {
            let result = compare_glbs(&glb(&plane(1.0, offset)), &reference, 5_000).unwrap();
            let offset = f64::from(offset);
            for distance in [
                result.chamfer,
                result.hausdorff.max,
                result.hausdorff.p95,
                result.model_to_reference.mean,
                result.reference_to_model.max,
            ] {
                near(distance.value, offset, 1e-6);
                near(distance.relative, offset / 2f64.sqrt(), 1e-6);
            }
            assert_eq!(result.f_score.score, score);
            near(result.f_score.threshold.value, 0.01 * 2f64.sqrt(), 1e-9);
            near(result.reference.area, 1.0, 1e-6);
            assert_eq!(result.reference.triangles, 128);
            assert_eq!(result.model.max, [1.0, 1.0, f64::from(offset as f32)]);
        }
    }

    #[test]
    fn a_missing_part_shows_only_from_the_reference() {
        let result = compare_glbs(&glb(&plane(0.5, 0.0)), &glb(&plane(1.0, 0.0)), 50_000).unwrap();
        near(result.model_to_reference.max.value, 0.0, 1e-6);
        assert_eq!(result.f_score.precision, 1.0);
        // The other half is between 0 and 0.5 away, evenly spread.
        let missing = &result.reference_to_model;
        near(missing.mean.value, 0.125, 1e-3);
        near(missing.p95.value, 0.45, 2e-3);
        near(missing.max.value, 0.5, 2e-3);
        near(result.f_score.recall, 0.5 + 0.01 * 2f64.sqrt(), 2e-3);
        near(result.hausdorff.max.value, missing.max.value, 0.0);
        near(result.chamfer.value, 0.0625, 1e-3);
    }

    #[test]
    fn scaled_spheres_are_their_radii_apart() {
        let result = compare_glbs(&glb(&sphere(1.1)), &glb(&sphere(1.0)), 20_000).unwrap();
        // The facets lie at most this far inside of the sphere.
        near(result.chamfer.value, 0.1, 1e-3);
        near(result.hausdorff.max.value, 0.1, 1e-3);
        near(result.model.area, 4.0 * std::f64::consts::PI * 1.21, 0.01);
        near(result.reference.diagonal, 12f64.sqrt(), 1e-3);
        assert!(result.normal_agreement > 0.999);
        assert_eq!(result.flipped_normals, 0.0);
    }

    #[test]
    fn an_inside_out_model_is_reported_apart_from_its_shape() {
        let (positions, mut indices) = sphere(1.0);
        let reference = glb(&(positions.clone(), indices.clone()));
        indices
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .for_each(|t| t.swap(0, 1));
        let result = compare_glbs(&glb(&(positions, indices)), &reference, 5_000).unwrap();
        near(result.hausdorff.max.relative, 0.0, 1e-6);
        near(result.normal_agreement, 1.0, 1e-6);
        assert_eq!(result.flipped_normals, 1.0);
    }

    /// Written differently from the search on purpose: the distance to the plane if
    /// the point is above the face, or else to the nearest edge.
    fn brute_force(point: [f64; 3], scene: &SceneTriangles) -> f64 {
        let sub = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| a[i] - b[i]) };
        let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        corners(scene)
            .map(|triangle| {
                let normal = area_vector(triangle);
                let edges = [0, 1, 2].map(|i| (triangle[i], triangle[(i + 1) % 3]));
                let above = edges
                    .iter()
                    .all(|(from, to)| dot(area_vector([*from, *to, point]), normal) >= 0.0);
                if above {
                    return dot(sub(point, triangle[0]), normal).abs() / length(normal);
                }
                edges
                    .iter()
                    .map(|(from, to)| {
                        let edge = sub(*to, *from);
                        let along = dot(sub(point, *from), edge) / dot(edge, edge);
                        let along = along.clamp(0.0, 1.0);
                        length(std::array::from_fn(|i| {
                            point[i] - from[i] - edge[i] * along
                        }))
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn distances_match_a_search_of_every_triangle() {
        let mut random = Random(7);
        let mut soup = |triangles: u32, center: f64| -> SceneTriangles {
            let mut positions = Vec::new();
            for _ in 0..triangles {
                let place = [0, 1, 2].map(|_| random.unit() * 10.0 + center);
                for _ in 0..3 {
                    positions.push(place.map(|value| value + random.unit() * 2.0));
                }
            }
            SceneTriangles {
                positions,
                indices: (0..triangles * 3).collect(),
            }
        };
        for center in [0.0, 5000.0] {
            let (model, reference) = (soup(150, center), soup(400, center + 1.0));
            let result =
                compare(&model, &reference, 1_000, Default::default(), TIME_LIMIT).unwrap();
            let size = measure(&reference, "reference").unwrap();
            let frame = Frame::around(&size);
            for (from, to, reported) in [
                (&model, &reference, &result.model_to_reference),
                (&reference, &model, &result.reference_to_model),
            ] {
                let area = measure(from, "surface").unwrap().area;
                let mut distances: Vec<f64> = sample(from, area, 1_000, &frame)
                    .iter()
                    .map(|sample| {
                        let point = std::array::from_fn(|axis| {
                            f64::from(sample.point[axis]) / frame.scale + frame.center[axis]
                        });
                        brute_force(point, to)
                    })
                    .collect();
                distances.sort_by(f64::total_cmp);
                let tolerance = size.diagonal * 1e-6;
                near(reported.max.value, distances[999], tolerance);
                near(reported.p95.value, distances[949], tolerance);
                near(
                    reported.mean.value,
                    distances.iter().sum::<f64>() / 1000.0,
                    tolerance,
                );
            }
        }
    }

    #[test]
    fn a_comparison_without_end_is_stopped() {
        let scene = |mesh| read_scene_triangles(&glb(&mesh), MAX_TRIANGLES).unwrap();
        let result = compare(
            &scene(sphere(0.001)),
            &scene(sphere(1.0)),
            MAX_COMPARE_SAMPLES,
            Default::default(),
            Duration::from_millis(200),
        );
        assert!(matches!(result, Err(CoreError::OperationUnavailable(_))));
    }

    #[test]
    fn samples_are_spread_by_area() {
        // One triangle has three quarters of the area.
        let scene = SceneTriangles {
            positions: vec![
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            indices: vec![0, 1, 2, 3, 4, 5],
        };
        let size = measure(&scene, "surface").unwrap();
        let samples = sample(&scene, size.area, 4_000, &Frame::around(&size));
        assert_eq!(samples.len(), 4_000);
        let first = samples
            .iter()
            .filter(|sample| sample.point[2] < 0.0)
            .count();
        assert_eq!(first, 3_000);
    }

    #[test]
    fn nodes_place_mirror_and_repeat_meshes() {
        let mesh = sphere(1.0);
        let reference = glb(&mesh);
        // Half a turn about x, then twice the size, then moved, spread over a
        // parent and a child. The mirrored copy must not be inside out.
        let placed = with_nodes(
            &mesh,
            json!([
                {"children": [1, 2], "translation": [5.0, 0.0, 0.0]},
                {"mesh": 0, "scale": [2.0, 2.0, 2.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
                {"mesh": 0, "matrix": [-2, 0, 0, 0,  0, 2, 0, 0,  0, 0, 2, 0,  10, 0, 0, 1]}
            ]),
        );
        let scene = read_scene_triangles(&placed, MAX_TRIANGLES).unwrap();
        let size = measure(&scene, "model").unwrap();
        for (actual, expected) in size.min.iter().zip([3.0, -2.0, -2.0]) {
            near(*actual, expected, 1e-3);
        }
        for (actual, expected) in size.max.iter().zip([17.0, 2.0, 2.0]) {
            near(*actual, expected, 1e-3);
        }
        assert_eq!(size.triangles as usize, mesh.1.len() / 3 * 2);
        // Every normal points away from the center of its own sphere.
        for triangle in corners(&scene) {
            let center = if triangle[0][0] < 10.0 { 5.0 } else { 15.0 };
            let out = [triangle[0][0] - center, triangle[0][1], triangle[0][2]];
            let normal = area_vector(triangle);
            let facing: f64 = normal.iter().zip(out).map(|(a, b)| a * b).sum();
            assert!(facing >= -1e-9);
        }
        // An unused node adds nothing, and undoing the transform matches again.
        let undone = with_nodes(
            &(mesh.0.iter().map(|p| p.map(|v| v * 2.0)).collect(), mesh.1),
            json!([{"mesh": 0, "scale": [0.5, 0.5, 0.5]}, {"mesh": 0}]),
        );
        let result = compare_glbs(&undone, &reference, 5_000).unwrap();
        near(result.hausdorff.max.relative, 0.0, 1e-6);
        assert_eq!(result.model.triangles, result.reference.triangles);

        for nodes in [
            json!([{"children": [0], "mesh": 0}]),
            json!([{"mesh": 3}]),
            json!([{"children": [9]}]),
            json!([{"mesh": 0, "scale": [1.0]}]),
            json!([{"mesh": 0, "rotation": [0, 0, 0, 0]}]),
        ] {
            assert!(matches!(
                read_scene_triangles(&with_nodes(&sphere(1.0), nodes), MAX_TRIANGLES),
                Err(CoreError::InvalidInput(_))
            ));
        }
        // Repeating a mesh cannot get around the limit.
        assert!(matches!(
            read_scene_triangles(&placed, sphere(1.0).1.len() / 3 + 1),
            Err(CoreError::OperationUnavailable(_))
        ));
    }

    #[test]
    fn stored_versions_are_compared_without_a_new_asset_or_job() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-compare-{}", uuid::Uuid::new_v4()));
        let core = OperationCore::open(&root).unwrap();
        let source = core.import_asset("sphere.glb", &glb(&sphere(1.0))).unwrap();
        let version = |operation, parameters| {
            core.process_mesh_asset(&source.id, operation, parameters)
                .unwrap()
                .asset
        };
        let simplified = version(MeshOperation::Simplify, json!({"target_triangles": 2000}));
        let compressed = version(MeshOperation::Compress, json!({}));
        let assets = core.store().list_assets(10).unwrap().len();

        let result = core
            .compare_meshes(&simplified.id, &source.id, None)
            .unwrap();
        assert_eq!(result.asset_id, simplified.id);
        assert_eq!(result.reference_asset_id, source.id);
        assert_eq!(result.samples, DEFAULT_COMPARE_SAMPLES);
        assert!(result.model.triangles < result.reference.triangles);
        assert!(result.chamfer.relative > 1e-6 && result.hausdorff.max.relative < 0.02);
        assert!(result.model_to_reference.max.value >= result.model_to_reference.p95.value);
        // Compression is decoded, and it is lossless here.
        let result = core
            .compare_meshes(&compressed.id, &source.id, Some(1000))
            .unwrap();
        near(result.hausdorff.max.relative, 0.0, 1e-6);

        assert_eq!(core.store().list_assets(10).unwrap().len(), assets);
        assert!(core.store().list_jobs(10).unwrap().is_empty());
        let invalid = |samples| core.compare_meshes(&source.id, &source.id, Some(samples));
        assert!(matches!(invalid(10), Err(CoreError::InvalidInput(_))));
        assert!(matches!(
            core.compare_meshes(&source.id, "asset_missing", None),
            Err(CoreError::NotFound(_))
        ));
        let image = core
            .import_asset("a.png", &crate::glb::test_png_with_dimensions(4, 4))
            .unwrap();
        assert!(matches!(
            core.compare_meshes(&image.id, &source.id, None),
            Err(CoreError::InvalidInput(_))
        ));
        drop(core);
        std::fs::remove_dir_all(root).unwrap();
    }
}
