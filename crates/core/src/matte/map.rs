//! A picture of four numbers per pixel, and the few filters that matting needs.

use image::RgbImage;

pub(super) type Pixel = [f32; 4];

#[derive(Clone)]
pub(super) struct Map {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<Pixel>,
}

/// Where to read between two neighbors: the first one and the share of the second.
pub(super) type Position = (usize, f32);

impl Map {
    /// Colors from 0 to 1, and 0 in the fourth place.
    pub(super) fn from_picture(picture: &RgbImage) -> Self {
        Self {
            width: picture.width() as usize,
            height: picture.height() as usize,
            pixels: picture
                .pixels()
                .map(|color| {
                    let [red, green, blue] = color.0.map(|value| f32::from(value) / 255.0);
                    [red, green, blue, 0.0]
                })
                .collect(),
        }
    }

    pub(super) fn map(&self, change: impl Fn(&Pixel) -> Pixel) -> Self {
        Self {
            pixels: self.pixels.iter().map(change).collect(),
            ..*self
        }
    }

    /// Combine two pictures of the same size.
    pub(super) fn zip<T>(&self, other: &[T], change: impl Fn(&Pixel, &T) -> Pixel) -> Self {
        debug_assert_eq!(self.pixels.len(), other.len());
        Self {
            pixels: self
                .pixels
                .iter()
                .zip(other)
                .map(|(pixel, other)| change(pixel, other))
                .collect(),
            ..*self
        }
    }

    /// One row of the picture as it looks when scaled so that `columns` and
    /// `row` are the positions of the new pixels.
    pub(super) fn sample_row<'a>(
        &'a self,
        (row, below): Position,
        columns: &'a [Position],
    ) -> impl Iterator<Item = Pixel> + 'a {
        let line = |row: usize| {
            let row = row.min(self.height - 1);
            &self.pixels[row * self.width..][..self.width]
        };
        let (upper, lower) = (line(row), line(row + 1));
        columns.iter().map(move |(column, right)| {
            let next = (column + 1).min(self.width - 1);
            std::array::from_fn(|index| {
                let mix = |line: &[Pixel]| {
                    line[*column][index] + (line[next][index] - line[*column][index]) * right
                };
                let (upper, lower) = (mix(upper), mix(lower));
                upper + (lower - upper) * below
            })
        })
    }

    pub(super) fn resized(&self, width: usize, height: usize) -> Self {
        let columns = positions(self.width, width);
        Self {
            width,
            height,
            pixels: positions(self.height, height)
                .into_iter()
                .flat_map(|row| self.sample_row(row, &columns))
                .collect(),
        }
    }

    /// The mean of every block of two by two pixels.
    fn halved(&self) -> Self {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mut pixels = Vec::with_capacity(width * height);
        for row in 0..height {
            for column in 0..width {
                let mut sum = Pixel::default();
                let mut count = 0.0;
                for y in row * 2..(row * 2 + 2).min(self.height) {
                    for x in column * 2..(column * 2 + 2).min(self.width) {
                        add(&mut sum, &self.pixels[y * self.width + x]);
                        count += 1.0;
                    }
                }
                pixels.push(sum.map(|value| value / count));
            }
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    /// The sum of every pixel and its direct neighbors, up to nine.
    pub(super) fn neighbor_sums(&self) -> Self {
        let mut across = Vec::with_capacity(self.pixels.len());
        for line in self.pixels.chunks_exact(self.width) {
            for column in 0..self.width {
                let mut sum = line[column];
                if column > 0 {
                    add(&mut sum, &line[column - 1]);
                }
                if let Some(next) = line.get(column + 1) {
                    add(&mut sum, next);
                }
                across.push(sum);
            }
        }
        let mut pixels = across.clone();
        for (line, above) in pixels[self.width..]
            .chunks_exact_mut(self.width)
            .zip(across.chunks_exact(self.width))
        {
            line.iter_mut()
                .zip(above)
                .for_each(|(sum, pixel)| add(sum, pixel));
        }
        for (line, below) in pixels
            .chunks_exact_mut(self.width)
            .zip(across[self.width..].chunks_exact(self.width))
        {
            line.iter_mut()
                .zip(below)
                .for_each(|(sum, pixel)| add(sum, pixel));
        }
        Self { pixels, ..*self }
    }

    /// Spread weighted values over the whole picture: every pixel becomes the
    /// weighted mean of its surroundings, in which near pixels count more.
    /// Expects three values that were multiplied by the weight, and the weight.
    pub(super) fn spread(self) -> Self {
        let mut levels = vec![self];
        while let Some(last) = levels.last()
            && last.pixels.len() > 1
        {
            levels.push(last.halved());
        }
        let mut sum = levels.pop().expect("at least one level");
        while let Some(level) = levels.pop() {
            sum = sum
                .resized(level.width, level.height)
                .zip(&level.pixels, |sum, pixel| {
                    std::array::from_fn(|index| sum[index] + pixel[index])
                });
        }
        sum.map(|sum| sum.map(|value| value / sum[3].max(f32::MIN_POSITIVE)))
    }
}

fn add(sum: &mut Pixel, pixel: &Pixel) {
    for (sum, value) in sum.iter_mut().zip(pixel) {
        *sum += value;
    }
}

/// Where the centers of `to` pixels lie on a line of `from` pixels.
pub(super) fn positions(from: usize, to: usize) -> Vec<Position> {
    (0..to)
        .map(|index| {
            let position = (index as f32 + 0.5) * from as f32 / to as f32 - 0.5;
            let position = position.clamp(0.0, (from - 1) as f32);
            (position as usize, position.fract())
        })
        .collect()
}

/// Whether everything within `radius` pixels, in a square, is true as well.
pub(super) fn all_within(values: &[bool], width: usize, radius: usize) -> Vec<bool> {
    // Count the pixels since the last false one, from both sides.
    fn narrow(line: &mut [bool], radius: usize) {
        let mut distance = radius;
        let mut left: Vec<bool> = Vec::with_capacity(line.len());
        for value in line.iter() {
            distance = if *value { distance + 1 } else { 0 };
            left.push(distance > radius);
        }
        let mut distance = radius;
        for (value, left) in line.iter_mut().zip(left).rev() {
            distance = if *value { distance + 1 } else { 0 };
            *value = left && distance > radius;
        }
    }
    let mut result = values.to_vec();
    result
        .chunks_exact_mut(width)
        .for_each(|line| narrow(line, radius));
    let mut column = Vec::with_capacity(values.len() / width);
    for x in 0..width {
        column.clear();
        column.extend(result.iter().skip(x).step_by(width));
        narrow(&mut column, radius);
        for (value, narrowed) in result.iter_mut().skip(x).step_by(width).zip(&column) {
            *value = *narrowed;
        }
    }
    result
}
