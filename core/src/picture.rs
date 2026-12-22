use crate::fit::Fit;
use crate::geom::{apply_homography, Point};
use crate::input::Pixels;
use crate::keys::{black_slot, BlackShift};
use crate::lift::key_outlines;

const STEP_PX: f64 = 0.5;
/// The least brightness between a board's black and white keys that we read an edge from.
const LEAST_CONTRAST: f64 = 40.0;
/// The widths a black key shows across the board, in white keys; a dark run outside them is a
/// hand, a shadow or two keys run together.
const LEAST_WIDTH_KEYS: f64 = 0.3;
const MOST_WIDTH_KEYS: f64 = 1.0;
const LEAST_KEYS: usize = 3;
const MOST_SHIFT_KEYS: f64 = 0.4;

/// Where the line through `centre` along `along` enters and leaves the outline.
fn crossing(outline: &[Point], centre: Point, along: Point) -> Option<(f64, f64)> {
    let side = |p: Point| (p.x - centre.x) * -along.y + (p.y - centre.y) * along.x;
    let at = |p: Point| (p.x - centre.x) * along.x + (p.y - centre.y) * along.y;
    let ts: Vec<f64> = outline
        .iter()
        .zip(outline.iter().cycle().skip(1))
        .filter(|(a, b)| (side(**a) <= 0.0) != (side(**b) <= 0.0))
        .map(|(a, b)| {
            let k = side(*a) / (side(*a) - side(*b));
            at(*a) + k * (at(*b) - at(*a))
        })
        .collect();
    let low = ts.iter().copied().reduce(f64::min)?;
    let high = ts.iter().copied().reduce(f64::max)?;
    Some((low, high))
}

/// The dark run nearest `centre` on the line along `along`, `reach` pixels each way, edged where
/// the brightness crosses halfway between the line's dark and light.
fn dark_run(picture: &Pixels, centre: Point, along: Point, reach: f64) -> Option<(f64, f64)> {
    let steps = (2.0 * reach / STEP_PX) as usize;
    let ts: Vec<f64> = (0..=steps).map(|i| -reach + i as f64 * STEP_PX).collect();
    let lumas: Vec<f64> = ts
        .iter()
        .map(|t| picture.luma(centre.x + t * along.x, centre.y + t * along.y))
        .collect::<Option<_>>()?;
    let mut sorted = lumas.clone();
    sorted.sort_by(f64::total_cmp);
    let (dark, light) = (sorted[sorted.len() / 10], sorted[sorted.len() * 9 / 10]);
    if light - dark < LEAST_CONTRAST {
        return None;
    }
    let cut = (dark + light) / 2.0;
    let middle = ts.len() / 2;
    let start = (0..ts.len())
        .filter(|i| lumas[*i] < cut)
        .min_by_key(|i| i.abs_diff(middle))?;
    let low = (0..=start).rev().find(|i| lumas[*i] >= cut)?;
    let high = (start..ts.len()).find(|i| lumas[*i] >= cut)?;
    let edge = |light: usize, dark: usize| {
        let k = (lumas[light] - cut) / (lumas[light] - lumas[dark]);
        ts[light] + k * (ts[dark] - ts[light])
    };
    Some((edge(low, low + 1), edge(high, high - 1)))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// A drawn black key and the dark key the picture shows across it, as low and high edges in
/// white keys from the drawn key's middle, + toward the board's high end.
pub struct BlackReading {
    /// The key of the octave, C# to A#.
    pub slot: usize,
    pub drawn: (f64, f64),
    pub seen: (f64, f64),
}

impl BlackReading {
    pub fn offset(&self) -> f64 {
        (self.seen.0 + self.seen.1 - self.drawn.0 - self.drawn.1) / 2.0
    }
}

/// Every drawn black key whose dark key the picture shows plainly.
pub fn read_black_keys(fit: &Fit, picture: &Pixels) -> Vec<BlackReading> {
    let to_pixels = |x: f64, y: f64| {
        let p = fit.lens.bend(apply_homography(&fit.homography, x, y));
        Point {
            x: p.x * picture.width as f64,
            y: p.y * picture.height as f64,
        }
    };
    let mut readings = Vec::new();
    for key in key_outlines(fit).iter().filter(|key| key.black) {
        let Some(slot) = black_slot(key.semitone + fit.phase.pitch_class()) else {
            continue;
        };
        let middle = (key.from + key.to) / 2.0;
        let low = to_pixels(middle - 0.5, fit.black_depth);
        let high = to_pixels(middle + 0.5, fit.black_depth);
        let key_px = (high.x - low.x).hypot(high.y - low.y);
        if !key_px.is_finite() || key_px < 1.0 {
            continue;
        }
        let along = Point {
            x: (high.x - low.x) / key_px,
            y: (high.y - low.y) / key_px,
        };
        let outline: Vec<Point> = key
            .bar
            .iter()
            .map(|p| Point {
                x: p.x * picture.width as f64,
                y: p.y * picture.height as f64,
            })
            .collect();
        let count = outline.len() as f64;
        let centre = Point {
            x: outline.iter().map(|p| p.x).sum::<f64>() / count,
            y: outline.iter().map(|p| p.y).sum::<f64>() / count,
        };
        let (Some(drawn), Some(seen)) = (
            crossing(&outline, centre, along),
            dark_run(picture, centre, along, key_px),
        ) else {
            continue;
        };
        if (LEAST_WIDTH_KEYS..MOST_WIDTH_KEYS).contains(&((seen.1 - seen.0) / key_px)) {
            readings.push(BlackReading {
                slot,
                drawn: (drawn.0 / key_px, drawn.1 / key_px),
                seen: (seen.0 / key_px, seen.1 / key_px),
            });
        }
    }
    readings
}

/// Where the picture shows each black key of the octave against the template, or None for a
/// key of the octave seen too seldom to say.
pub fn read_black_shift(fit: &Fit, picture: &Pixels) -> [Option<f64>; 5] {
    let mut offsets: [Vec<f64>; 5] = Default::default();
    for reading in read_black_keys(fit, picture) {
        offsets[reading.slot].push(reading.offset());
    }
    let shift: BlackShift = fit.black_shift;
    std::array::from_fn(|slot| {
        (offsets[slot].len() >= LEAST_KEYS).then(|| {
            (shift[slot] + median(offsets[slot].clone())).clamp(-MOST_SHIFT_KEYS, MOST_SHIFT_KEYS)
        })
    })
}
