//! Separates the subject of a picture from its background.
//!
//! The network sees 320 by 320 pixels, so it finds the subject but not its exact
//! edge. Colors settle the places where it is not sure, and the edge follows from
//! the assumption that opacity is a linear function of color within every few
//! pixels (Levin, Lischinski and Weiss, "A Closed-Form Solution to Natural Image
//! Matting"). That is solved for a picture of up to 1024 pixels; its linear
//! functions then give the opacity of every pixel of a larger one.

use std::ops::Range;

use image::{DynamicImage, RgbImage, RgbaImage, imageops};

use super::{
    map::{Map, Pixel, all_within, positions},
    network::{INPUT_SIZE, Network},
};
use crate::{CoreError, CoreResult, parallel};

/// The longer side of the picture in which the edge is solved.
const WORKING_SIZE: u32 = 1024;
/// The longer side of the picture in which colors are compared. A bit coarse, so
/// that noise matters less.
const DECISION_SIZE: usize = 512;
/// Below this the network has not found anything.
const LEAST_CERTAINTY: f32 = 0.5;
/// Smallest share of the picture that counts as a subject, and largest one that
/// leaves a background.
const SUBJECT_SHARE: Range<f64> = 0.001..0.99;
/// Rows of the final picture that one thread takes at a time.
const BAND: usize = 64;

/// The subject of a picture, for a version of it in any size.
pub(super) struct Cutout {
    /// Opacity as a linear function of color: three factors and the offset.
    opacity: Map,
    /// Estimated colors of the subject and of the background behind it.
    subject: Map,
    background: Map,
    /// Share of the picture that the subject covers.
    pub(super) share: f64,
}

impl Cutout {
    pub(super) fn find(
        picture: &RgbaImage,
        checkpoint: impl Fn() -> CoreResult<()>,
    ) -> CoreResult<Self> {
        let picture = &shrink(picture);
        let guess = judge_by_color(find_subject(picture, &checkpoint)?);
        let colors = Map::from_picture(picture);
        let lines = ColorLines::new(&colors);
        let guess = guess.resized(colors.width, colors.height);
        let mut opacity = solve_edge(&lines, &guess, &checkpoint)?;
        drop(guess);
        remove_specks(&mut opacity, colors.width);

        let visible = opacity.iter().filter(|value| **value > 0.5).count();
        let share = visible as f64 / opacity.len() as f64;
        if share < SUBJECT_SHARE.start {
            return Err(nothing_found());
        }
        if share >= SUBJECT_SHARE.end {
            return Err(CoreError::InvalidInput(
                "The subject fills the whole picture, so there is no background to remove. Use a picture that shows the object with some space around it.".into(),
            ));
        }

        let mut functions = lines.mean_fit(&opacity);
        drop(lines);
        // Meet the solution exactly at the pixels it was made for.
        for ((function, color), opacity) in functions
            .pixels
            .iter_mut()
            .zip(&colors.pixels)
            .zip(&opacity)
        {
            function[3] = opacity - dot(function, color);
        }
        let estimate = |share: fn(f32) -> f32| {
            colors
                .zip(&opacity, |color, opacity| {
                    // Nearly pure colors must outweigh the mixed ones at the edge.
                    let weight = share(sharpen(*opacity)).powi(4);
                    [color[0], color[1], color[2], 1.0].map(|value| value * weight)
                })
                .spread()
        };
        Ok(Self {
            opacity: functions,
            subject: estimate(|opacity| opacity),
            background: estimate(|opacity| 1.0 - opacity),
            share,
        })
    }

    /// Make the background of a picture transparent and take its color out of the
    /// pixels that show both.
    pub(super) fn apply(
        &self,
        picture: &RgbaImage,
        checkpoint: impl FnMut() -> CoreResult<()>,
    ) -> CoreResult<RgbaImage> {
        let (width, height) = (picture.width() as usize, picture.height() as usize);
        let columns = positions(self.opacity.width, width);
        let rows = positions(self.opacity.height, height);
        let starts: Vec<usize> = (0..height).step_by(BAND).collect();
        let bands = parallel::map(
            &starts,
            parallel::available_threads(),
            |start, stop| {
                stop.check()?;
                let mut band = Vec::with_capacity(BAND * width * 4);
                for (y, row) in rows.iter().enumerate().skip(*start).take(BAND) {
                    let line = &picture.as_raw()[y * width * 4..][..width * 4];
                    let functions = self.opacity.sample_row(*row, &columns);
                    let subject = self.subject.sample_row(*row, &columns);
                    let background = self.background.sample_row(*row, &columns);
                    for (((pixel, function), subject), background) in line
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(functions)
                        .zip(subject)
                        .zip(background)
                    {
                        band.extend(separate(*pixel, &function, &subject, &background));
                    }
                }
                Ok(band)
            },
            checkpoint,
        )?;
        Ok(
            RgbaImage::from_raw(picture.width(), picture.height(), bands.concat())
                .expect("every row was written"),
        )
    }
}

pub(super) fn nothing_found() -> CoreError {
    CoreError::InvalidInput(
        "No subject was found in this picture. Use a picture with one clear object that stands out from its background.".into(),
    )
}

/// Remove the background from one pixel. A pixel that the subject covers keeps
/// its exact color.
fn separate(pixel: [u8; 4], function: &Pixel, subject: &Pixel, background: &Pixel) -> [u8; 4] {
    let [red, green, blue, own_opacity] = pixel;
    let color = [red, green, blue, 0].map(|value| f32::from(value) / 255.0);
    let opacity = sharpen(dot(function, &color) + function[3]);
    let alpha = (opacity * f32::from(own_opacity)).round() as u8;
    if alpha == 0 {
        return [0; 4];
    }
    if opacity >= 1.0 {
        return [red, green, blue, alpha];
    }
    // The most likely pair of colors near the estimates that mixes to this one.
    let rest = 1.0 - opacity;
    let factor = opacity / (opacity * opacity + rest * rest + 1e-3);
    let [red, green, blue] = std::array::from_fn(|index| {
        let mixed = opacity * subject[index] + rest * background[index];
        let value = subject[index] + factor * (color[index] - mixed);
        (value * 255.0).round() as u8
    });
    [red, green, blue, alpha]
}

/// The solution approaches 0 and 1 slowly. Without this, the picture would keep a
/// faint haze, and the subject would shine through.
fn sharpen(opacity: f32) -> f32 {
    ((opacity - 0.05) / 0.9).clamp(0.0, 1.0)
}

fn dot(a: &Pixel, b: &Pixel) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The picture in the size to work with, without transparency.
fn shrink(picture: &RgbaImage) -> RgbImage {
    let (width, height) = picture.dimensions();
    let longest = width.max(height);
    let picture = if longest <= WORKING_SIZE {
        picture.clone()
    } else {
        let side = |length: u32| (length * WORKING_SIZE / longest).max(1);
        imageops::resize(
            picture,
            side(width),
            side(height),
            imageops::FilterType::Triangle,
        )
    };
    DynamicImage::ImageRgba8(picture).into_rgb8()
}

/// The part of a picture that contains something, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Area {
    pub(super) left: usize,
    pub(super) top: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Area {
    /// The smallest area with every pixel that `contains` accepts, by its index.
    pub(super) fn around(
        width: usize,
        height: usize,
        contains: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let (mut left, mut right, mut top, mut bottom) = (width, 0, height, 0);
        for y in 0..height {
            for x in 0..width {
                if contains(y * width + x) {
                    left = left.min(x);
                    right = right.max(x + 1);
                    top = top.min(y);
                    bottom = y + 1;
                }
            }
        }
        (left < right).then(|| Self {
            left,
            top,
            width: right - left,
            height: bottom - top,
        })
    }

    /// Add a share of the longer side on every side, as far as the picture goes.
    pub(super) fn with_margin(self, share: f64, width: usize, height: usize) -> Self {
        let margin = (self.width.max(self.height) as f64 * share).ceil() as usize;
        let left = self.left.saturating_sub(margin);
        let top = self.top.saturating_sub(margin);
        Self {
            left,
            top,
            width: (self.left + self.width + margin).min(width) - left,
            height: (self.top + self.height + margin).min(height) - top,
        }
    }
}

/// Ask the network about the whole picture, and again about the part with the
/// subject, which it sees in more detail then. Returns the picture with the
/// likeliness of the subject in the fourth place.
fn find_subject(picture: &RgbImage, checkpoint: &impl Fn() -> CoreResult<()>) -> CoreResult<Map> {
    let grid = |values: Vec<f32>| Map {
        width: INPUT_SIZE,
        height: INPUT_SIZE,
        pixels: values.into_iter().map(|value| [value; 4]).collect(),
    };
    checkpoint()?;
    let network = Network::load()?;
    let whole = network.find_subject(picture)?;
    if !whole.iter().any(|value| *value > LEAST_CERTAINTY) {
        return Err(nothing_found());
    }
    checkpoint()?;
    let (width, height) = (picture.width() as usize, picture.height() as usize);
    let whole = grid(whole).resized(width, height);
    let area = Area::around(width, height, |index| whole.pixels[index][3] > 0.3)
        .ok_or_else(nothing_found)?
        .with_margin(0.12, width, height);
    let part = imageops::crop_imm(
        picture,
        area.left as u32,
        area.top as u32,
        area.width as u32,
        area.height as u32,
    );
    let part = grid(network.find_subject(&part.to_image())?).resized(area.width, area.height);

    let mut result = Map::from_picture(picture).zip(&whole.pixels, |color, whole| {
        [color[0], color[1], color[2], whole[3] / 3.0]
    });
    for (line, part) in result
        .pixels
        .chunks_exact_mut(width)
        .skip(area.top)
        .zip(part.pixels.chunks_exact(area.width))
    {
        for (pixel, part) in line[area.left..].iter_mut().zip(part) {
            pixel[3] += part[3] * 2.0 / 3.0;
        }
    }
    let longest = width.max(height);
    if longest <= DECISION_SIZE {
        return Ok(result);
    }
    let side = |length: usize| (length * DECISION_SIZE / longest).max(1);
    Ok(result.resized(side(width), side(height)))
}

/// Where the network is not sure, compare the color with the background near it:
/// a plain background shows through holes, and a part that it missed stands out.
fn judge_by_color(mut guess: Map) -> Map {
    /// Least spread of a background color. Even a plain one has some noise.
    const NOISE: f32 = 0.01;
    let certain: Vec<bool> = guess.pixels.iter().map(|pixel| pixel[3] < 0.05).collect();
    let certain = all_within(&certain, guess.width, 2);
    if certain.iter().filter(|certain| **certain).count() < certain.len() / 100 {
        return guess;
    }
    let weighted = |value: Pixel, certain: bool| if certain { value } else { [0.0; 4] };
    let background = guess
        .zip(&certain, |pixel, certain| {
            weighted([pixel[0], pixel[1], pixel[2], 1.0], *certain)
        })
        .spread();
    let distances = guess.zip(&background.pixels, |pixel, background| {
        let distance: f32 = (0..3)
            .map(|index| (pixel[index] - background[index]).powi(2))
            .sum();
        [distance, 0.0, 0.0, 1.0]
    });
    let spread = distances
        .zip(&certain, |distance, certain| weighted(*distance, *certain))
        .spread();
    for ((pixel, distance), spread) in guess
        .pixels
        .iter_mut()
        .zip(&distances.pixels)
        .zip(&spread.pixels)
    {
        let variance = spread[0] / 3.0 + NOISE * NOISE;
        // How much better a normal distribution around the background color
        // explains this color than any color being equally likely, as a logarithm.
        let evidence =
            1.5 * (1.0 / (std::f32::consts::TAU * variance)).ln() - distance[0] / (2.0 * variance);
        // Limited, so that color never overrules a network that is sure. The
        // subject can have the color of the background, so holes need more.
        let guess = pixel[3].clamp(0.001, 0.999);
        let odds = (guess / (1.0 - guess)).ln() - (evidence / 2.0).clamp(-3.0, 1.5);
        pixel[3] = 1.0 / (1.0 + (-odds).exp());
    }
    guess
}

/// The linear relation between color and opacity in the window around every pixel.
struct ColorLines<'a> {
    colors: &'a Map,
    windows: Vec<Window>,
    /// Pixels in every window, which is also the number of windows with a pixel.
    counts: Vec<f32>,
}

struct Window {
    mean: Pixel,
    /// Inverse of the covariance of the colors.
    inverse: [[f32; 3]; 3],
}

impl<'a> ColorLines<'a> {
    fn new(colors: &'a Map) -> Self {
        let sums = colors
            .map(|color| [color[0], color[1], color[2], 1.0])
            .neighbor_sums();
        let mut windows = Vec::with_capacity(colors.pixels.len());
        for y in 0..colors.height {
            for x in 0..colors.width {
                let sum = &sums.pixels[y * colors.width + x];
                let mean = sum.map(|value| value / sum[3]);
                // From the differences to the mean, as single precision could not
                // tell the products of similar colors apart.
                let mut covariance = [[0.0f32; 3]; 3];
                for row in y.saturating_sub(1)..(y + 2).min(colors.height) {
                    for column in x.saturating_sub(1)..(x + 2).min(colors.width) {
                        let color = &colors.pixels[row * colors.width + column];
                        for i in 0..3 {
                            for j in i..3 {
                                covariance[i][j] += (color[i] - mean[i]) * (color[j] - mean[j]);
                            }
                        }
                    }
                }
                windows.push(Window {
                    mean,
                    inverse: invert(covariance, sum[3]),
                });
            }
        }
        Self {
            colors,
            windows,
            counts: sums.pixels.iter().map(|sum| sum[3]).collect(),
        }
    }

    /// The linear function that fits the opacity best in every window.
    fn fit(&self, opacity: &[f32]) -> Map {
        let mut functions = self
            .colors
            .zip(opacity, |color, opacity| {
                [
                    color[0] * opacity,
                    color[1] * opacity,
                    color[2] * opacity,
                    *opacity,
                ]
            })
            .neighbor_sums();
        for ((sum, window), count) in functions
            .pixels
            .iter_mut()
            .zip(&self.windows)
            .zip(&self.counts)
        {
            let opacity = sum[3] / count;
            let relation: [f32; 3] =
                std::array::from_fn(|index| sum[index] / count - window.mean[index] * opacity);
            let [red, green, blue] = window
                .inverse
                .map(|row| row[0] * relation[0] + row[1] * relation[1] + row[2] * relation[2]);
            *sum = [red, green, blue, 0.0];
            sum[3] = opacity - dot(sum, &window.mean);
        }
        functions
    }

    /// The mean of the functions of all windows with a pixel.
    fn mean_fit(&self, opacity: &[f32]) -> Map {
        self.fit(opacity)
            .neighbor_sums()
            .zip(&self.counts, |sum, count| sum.map(|value| value / count))
    }

    /// How far every pixel is from the functions of its windows, in all.
    fn deviation(&self, opacity: &[f32]) -> Vec<f32> {
        self.fit(opacity)
            .neighbor_sums()
            .pixels
            .iter()
            .zip(&self.colors.pixels)
            .zip(opacity.iter().zip(&self.counts))
            .map(|((sum, color), (opacity, count))| count * opacity - dot(sum, color) - sum[3])
            .collect()
    }
}

/// Invert the covariance of `count` colors. The small addition keeps it possible
/// for windows of one color, and lets their opacity follow the neighbors.
fn invert(sums: [[f32; 3]; 3], count: f32) -> [[f32; 3]; 3] {
    let value = |i: usize, j: usize| f64::from(sums[i.min(j)][i.max(j)]) / f64::from(count);
    let addition = 1e-5 / f64::from(count);
    let (a, b, c) = (value(0, 0) + addition, value(0, 1), value(0, 2));
    let (d, e, f) = (value(1, 1) + addition, value(1, 2), value(2, 2) + addition);
    let cofactors = [d * f - e * e, c * e - b * f, b * e - c * d];
    let determinant = a * cofactors[0] + b * cofactors[1] + c * cofactors[2];
    let [xx, xy, xz] = cofactors;
    let (yy, yz, zz) = (a * f - c * c, b * c - a * e, a * d - b * b);
    [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
        .map(|row| row.map(|value| (value / determinant) as f32))
}

/// Find the opacity that fits the color lines, by conjugate gradients. The guess
/// is kept away from the edge and only a hint near it.
fn solve_edge(
    lines: &ColorLines<'_>,
    guess: &Map,
    checkpoint: &impl Fn() -> CoreResult<()>,
) -> CoreResult<Vec<f32>> {
    /// More steps make no visible difference.
    const STEPS: usize = 30;
    const TOLERANCE: f64 = 1e-3;
    let longest = guess.width.max(guess.height);
    // Two pixels of the network.
    let band = (longest * 2).div_ceil(INPUT_SIZE);
    let certain = |accept: fn(f32) -> bool| {
        let accepted: Vec<bool> = guess.pixels.iter().map(|pixel| accept(pixel[3])).collect();
        all_within(&accepted, guess.width, band)
    };
    let (inside, outside) = (certain(|value| value > 0.9), certain(|value| value < 0.1));
    let (weights, targets): (Vec<f32>, Vec<f32>) = guess
        .pixels
        .iter()
        .zip(inside.iter().zip(&outside))
        .map(|(pixel, sides)| match sides {
            (true, _) => (30.0, 1.0),
            (_, true) => (30.0, 0.0),
            _ => (0.02, pixel[3]),
        })
        .unzip();

    let product = |values: &[f32]| {
        let mut result = lines.deviation(values);
        for ((result, value), weight) in result.iter_mut().zip(values).zip(&weights) {
            *result += weight * value;
        }
        result
    };
    // Roughly the diagonal of the system, which evens out the different weights.
    let scales: Vec<f32> = weights
        .iter()
        .zip(&lines.counts)
        .map(|(weight, count)| 1.0 / (weight + count / 2.0))
        .collect();
    let scaled =
        |values: &[f32]| -> Vec<f32> { values.iter().zip(&scales).map(|(a, b)| a * b).collect() };

    let mut solution: Vec<f32> = guess.pixels.iter().map(|pixel| pixel[3]).collect();
    let mut residual: Vec<f32> = product(&solution)
        .iter()
        .zip(weights.iter().zip(&targets))
        .map(|(value, (weight, target))| weight * target - value)
        .collect();
    let goal = TOLERANCE * TOLERANCE * inner(&residual, &residual);
    let mut direction = scaled(&residual);
    let mut energy = inner(&residual, &direction);
    for _ in 0..STEPS {
        checkpoint()?;
        if inner(&residual, &residual) <= goal {
            break;
        }
        let change = product(&direction);
        let step = (energy / inner(&direction, &change)) as f32;
        for (value, direction) in solution.iter_mut().zip(&direction) {
            *value += step * direction;
        }
        for (value, change) in residual.iter_mut().zip(&change) {
            *value -= step * change;
        }
        let next = scaled(&residual);
        let next_energy = inner(&residual, &next);
        let keep = (next_energy / energy) as f32;
        for (direction, next) in direction.iter_mut().zip(&next) {
            *direction = next + keep * *direction;
        }
        energy = next_energy;
    }
    for value in &mut solution {
        *value = value.clamp(0.0, 1.0);
    }
    Ok(solution)
}

fn inner(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

/// Clear separate spots that are tiny next to the subject. They would become loose
/// pieces of a 3D model, and spoil a crop.
fn remove_specks(opacity: &mut [f32], width: usize) {
    let height = opacity.len() / width;
    let mut seen: Vec<bool> = opacity.iter().map(|value| *value < 0.1).collect();
    let mut spots: Vec<Vec<usize>> = Vec::new();
    for start in 0..opacity.len() {
        if std::mem::replace(&mut seen[start], true) {
            continue;
        }
        let mut spot = vec![start];
        let mut next = 0;
        while let Some(index) = spot.get(next).copied() {
            next += 1;
            let (x, y) = (index % width, index / width);
            for y in y.saturating_sub(1)..(y + 2).min(height) {
                for x in x.saturating_sub(1)..(x + 2).min(width) {
                    let index = y * width + x;
                    if !std::mem::replace(&mut seen[index], true) {
                        spot.push(index);
                    }
                }
            }
        }
        spots.push(spot);
    }
    let largest = spots.iter().map(Vec::len).max().unwrap_or(0);
    for index in spots
        .into_iter()
        .filter(|spot| spot.len() * 1000 < largest)
        .flatten()
    {
        opacity[index] = 0.0;
    }
}
