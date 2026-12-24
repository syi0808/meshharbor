use image::{ImageFormat, RgbImage, codecs::jpeg::JpegEncoder};

use super::{map::Map, *};

const SIDE: u32 = 480;

type Color = [f32; 3];

/// A picture with a known subject.
struct Scene {
    picture: RgbImage,
    /// Opacity of the subject, from 0 to 1.
    opacity: Vec<f32>,
    /// Color of the subject alone.
    color: Vec<Color>,
}

/// Draw a shape, given by its signed distance in pixels (negative inside).
fn scene(
    distance: impl Fn(f32, f32) -> f32,
    subject: impl Fn(f32, f32) -> Color,
    mut background: impl FnMut(f32, f32) -> Color,
) -> Scene {
    let mut scene = Scene {
        picture: RgbImage::new(SIDE, SIDE),
        opacity: Vec::new(),
        color: Vec::new(),
    };
    for (x, y, pixel) in scene.picture.enumerate_pixels_mut() {
        let (x, y) = (x as f32, y as f32);
        let opacity = (0.5 - distance(x, y)).clamp(0.0, 1.0);
        let (color, behind) = (subject(x, y), background(x, y));
        pixel.0 = std::array::from_fn(|index| {
            (color[index] * opacity + behind[index] * (1.0 - opacity)).round() as u8
        });
        scene.opacity.push(opacity);
        scene.color.push(color);
    }
    scene
}

fn circle(x: f32, y: f32, center: (f32, f32), radius: f32) -> f32 {
    (x - center.0).hypot(y - center.1) - radius
}

fn rectangle(x: f32, y: f32, center: (f32, f32), half: (f32, f32)) -> f32 {
    ((x - center.0).abs() - half.0).max((y - center.1).abs() - half.1)
}

/// A cup with a handle, through which the background shows.
fn cup(x: f32, y: f32) -> f32 {
    // Not on whole pixels, where half of the edge would be exactly half opaque.
    let body = rectangle(x, y, (210.3, 250.3), (80.0, 95.0));
    let handle = circle(x, y, (300.3, 250.3), 55.0).max(-circle(x, y, (300.3, 250.3), 33.0));
    body.min(handle)
}

fn cup_color(x: f32, _: f32) -> Color {
    let light = 1.0 - ((x - 180.0) / 260.0).powi(2);
    [205.0, 60.0, 45.0].map(|value| value * light)
}

fn gradient(x: f32, y: f32) -> Color {
    [120.0 + x / 6.0, 190.0 - y / 8.0, 215.0 - x / 9.0]
}

/// The same numbers every time, from -1 to 1.
fn noise() -> impl FnMut() -> f32 {
    let mut state = 7u32;
    move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

fn png(picture: &DynamicImage) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    picture.write_to(&mut bytes, ImageFormat::Png).unwrap();
    bytes.into_inner()
}

fn cut_out(picture: &DynamicImage, crop: bool) -> CoreResult<(RgbaImage, MatteReport)> {
    let picture = Picture::decode(&png(picture))?;
    let (bytes, report) =
        remove_background(picture, &MatteOptions { crop }, JobExecution::default())?;
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    Ok((
        image::load_from_memory(&bytes).unwrap().into_rgba8(),
        report,
    ))
}

/// Overlap of the visible areas, and the mean difference of the opacity.
fn agreement(result: &RgbaImage, expected: &[f32]) -> (f64, f64) {
    let (mut both, mut either, mut difference) = (0u32, 0u32, 0.0);
    for (pixel, expected) in result.pixels().zip(expected) {
        let opacity = f32::from(pixel.0[3]) / 255.0;
        both += u32::from(opacity > 0.5 && *expected > 0.5);
        either += u32::from(opacity > 0.5 || *expected > 0.5);
        difference += f64::from((opacity - expected).abs());
    }
    (
        f64::from(both) / f64::from(either),
        difference / expected.len() as f64,
    )
}

#[test]
fn the_embedded_model_is_the_reviewed_file() {
    assert_eq!(
        crate::hash::sha256_hex(network::WEIGHTS),
        "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
    );
}

#[test]
fn subjects_are_separated_from_plain_gradient_and_noisy_backgrounds() {
    let mut random = noise();
    let scenes = [
        ("plain", scene(cup, cup_color, |_, _| [236.0, 236.0, 230.0])),
        ("gradient", scene(cup, cup_color, gradient)),
        (
            "noisy",
            scene(cup, cup_color, |x, y| {
                gradient(x, y).map(|value| (value + 24.0 * random()).clamp(0.0, 255.0))
            }),
        ),
    ];
    for (name, scene) in scenes {
        let (result, report) =
            cut_out(&DynamicImage::ImageRgb8(scene.picture.clone()), false).unwrap();
        let (overlap, difference) = agreement(&result, &scene.opacity);
        println!("{name}: overlap {overlap:.4}, mean difference {difference:.4}");
        assert!(overlap > 0.98, "{name}: overlap {overlap}");
        assert!(difference < 0.01, "{name}: mean difference {difference}");
        assert_eq!(result.dimensions(), (SIDE, SIDE));
        let share = scene.opacity.iter().sum::<f32>() / scene.opacity.len() as f32;
        assert!((report.subject_share - f64::from(share)).abs() < 0.01);
        assert!(!report.already_transparent && !report.reduced && report.cropped_to.is_none());

        // The middle of the subject keeps its exact color, and the hole is open.
        let middle = result.get_pixel(210, 250).0;
        assert_eq!(middle[..3], scene.picture.get_pixel(210, 250).0);
        assert_eq!(middle[3], 255);
        assert_eq!(result.get_pixel(312, 250).0[3], 0, "{name}");
    }
}

#[test]
fn half_transparent_edges_lose_the_color_of_the_background() {
    let scene = scene(
        // A blurred edge.
        |x, y| circle(x, y, (240.0, 240.0), 130.0) / 6.0,
        |_, _| [200.0, 40.0, 30.0],
        |_, _| [30.0, 90.0, 220.0],
    );
    let (result, _) = cut_out(&DynamicImage::ImageRgb8(scene.picture.clone()), false).unwrap();
    let (mut before, mut after, mut count) = (0.0, 0.0, 0.0);
    for ((pixel, original), color) in result
        .pixels()
        .zip(scene.picture.pixels())
        .zip(&scene.color)
    {
        if (64..192).contains(&pixel.0[3]) {
            let error = |value: &[u8]| -> f32 {
                value
                    .iter()
                    .zip(color)
                    .map(|(a, b)| (f32::from(*a) - b).abs())
                    .sum()
            };
            before += error(&original.0);
            after += error(&pixel.0[..3]);
            count += 1.0;
        }
    }
    println!(
        "{count} pixels, color error {} to {}",
        before / count,
        after / count
    );
    assert!(count > 500.0);
    assert!(after < before / 3.0, "{after} of {before}");
}

#[test]
fn pictures_without_a_subject_or_background_are_refused() {
    let mut random = noise();
    let plain = RgbImage::from_pixel(300, 200, image::Rgb([90, 120, 200]));
    let noisy = RgbImage::from_fn(300, 200, |_, _| {
        image::Rgb([(128.0 + 40.0 * random()) as u8; 3])
    });
    for picture in [plain, noisy] {
        let error = cut_out(&DynamicImage::ImageRgb8(picture), false).unwrap_err();
        assert!(
            error.to_string().contains("No subject was found"),
            "{error}"
        );
    }
}

#[test]
fn pictures_of_any_shape_do_not_panic() {
    for (width, height) in [(1, 1), (1, 700), (700, 1), (2, 3), (1500, 7)] {
        let picture = RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x * 37 % 256) as u8, (y * 91 % 256) as u8, 60])
        });
        for crop in [false, true] {
            // Mostly nothing to find, but it must be one or the other.
            if let Ok((result, _)) = cut_out(&DynamicImage::ImageRgb8(picture.clone()), crop) {
                assert!(crop || result.dimensions() == (width, height));
            }
        }
    }
}

#[test]
fn large_pictures_keep_their_size_and_a_crop_is_a_part_of_them() {
    let scene = scene(cup, cup_color, gradient);
    let picture = DynamicImage::ImageRgb8(scene.picture);
    let (whole, _) = cut_out(&picture, false).unwrap();
    let (cropped, report) = cut_out(&picture, true).unwrap();
    let area = report.cropped_to.unwrap();
    assert_eq!(cropped.dimensions(), (area.width, area.height));
    assert_eq!((report.width, report.height), (area.width, area.height));
    // The cup reaches from 130 to 355 and from 155 to 345, plus 5% of its width.
    for (value, expected) in [
        (area.left, 130 - 11),
        (area.top, 155 - 11),
        (area.width, 225 + 22),
        (area.height, 190 + 22),
    ] {
        assert!(value.abs_diff(expected) <= 4, "{area:?}");
    }
    let part = imageops::crop_imm(&whole, area.left, area.top, area.width, area.height).to_image();
    assert!(part == cropped);

    // Wider than the picture in which the edge is solved.
    let large = picture.resize_exact(SIDE * 3, SIDE, imageops::FilterType::Triangle);
    let (result, _) = cut_out(&large, false).unwrap();
    assert_eq!(result.dimensions(), (SIDE * 3, SIDE));
    let small = imageops::resize(&result, SIDE, SIDE, imageops::FilterType::Triangle);
    assert!(agreement(&small, &scene.opacity).0 > 0.98);
}

#[test]
fn rotated_photos_are_turned_upright() {
    let scene = scene(cup, cup_color, gradient);
    let turned = imageops::rotate270(&scene.picture);
    let mut bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut bytes, 95);
    // An EXIF block with nothing but the orientation 6: turn it by 90 degrees.
    let mut exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0".to_vec();
    exif.resize(32, 0);
    encoder.set_exif_metadata(exif).unwrap();
    encoder.encode_image(&turned).unwrap();
    let picture = Picture::decode(&bytes).unwrap();
    let (png, _) =
        remove_background(picture, &MatteOptions::default(), JobExecution::default()).unwrap();
    let result = image::load_from_memory(&png).unwrap().into_rgba8();
    assert!(agreement(&result, &scene.opacity).0 > 0.97);
}

#[test]
fn a_cutout_is_a_new_image_and_an_existing_one_is_kept() {
    let root = std::env::temp_dir().join(format!("meshharbor-matte-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let scene = scene(cup, cup_color, gradient);
    let bytes = png(&DynamicImage::ImageRgb8(scene.picture));
    let source = core.import_asset("Red cup.png", &bytes).unwrap();
    let options = MatteOptions { crop: true };
    let result = core.matte_image(&source.id, &options).unwrap();
    let saved = core.store().get_asset(&result.asset.id).unwrap().unwrap();
    assert_eq!(saved.name, "Red cup-cutout.png");
    assert_eq!(saved.mime_type, "image/png");
    assert_eq!(saved.source_asset_id.as_deref(), Some(source.id.as_str()));
    assert_eq!(saved.metadata["operation"], IMAGE_MATTE_OPERATION);
    assert_eq!(saved.metadata["report"]["width"], result.report.width);
    // Generation accepts it like an imported image.
    let (stored, extension) = read_generation_reference(&core, &saved).unwrap();
    assert_eq!(extension, "png");
    assert!(
        image::load_from_memory(&stored)
            .unwrap()
            .color()
            .has_alpha()
    );
    let original = core.store().get_asset(&source.id).unwrap().unwrap();
    assert_eq!(
        read_generation_reference(&core, &original).unwrap().0,
        bytes
    );

    // Its background is gone already, so there is nothing to do or to save.
    let again = core.matte_image(&saved.id, &options).unwrap();
    assert!(again.report.already_transparent);
    assert_eq!(again.asset.id, saved.id);
    assert_eq!(core.store().list_assets(10).unwrap().len(), 2);

    let empty = png(&DynamicImage::ImageRgba8(RgbaImage::new(20, 20)));
    let empty = core.import_asset("empty.png", &empty).unwrap();
    assert!(core.matte_image(&empty.id, &options).is_err());
    assert!(matches!(
        core.matte_image("asset_missing", &options),
        Err(CoreError::NotFound(_))
    ));
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn spreading_fills_a_picture_from_a_single_pixel() {
    let mut map = Map {
        width: 37,
        height: 21,
        pixels: vec![[0.0; 4]; 37 * 21],
    };
    map.pixels[37 * 4 + 30] = [0.5, 0.25, 1.0, 1.0];
    for pixel in map.spread().pixels {
        for (value, expected) in pixel.iter().zip([0.5, 0.25, 1.0, 1.0]) {
            assert!((value - expected).abs() < 1e-4, "{pixel:?}");
        }
    }
}
