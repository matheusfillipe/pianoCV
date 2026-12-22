mod video;

use std::env;
use std::error::Error;
use std::io::Read;
use std::path::Path;

use keycore::engine::Engine;
use keycore::input::Pixels;
use keycore::picture::read_black_keys;
use video::{decoder, probe};

const OCTAVE_BLACKS: [&str; 5] = ["C#", "D#", "F#", "G#", "A#"];

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// How far each drawn black key lands from the dark key in the picture, along the board, in white
/// keys: per black key of the octave its centre, + toward the board's high end, and over all of
/// them how far each edge is off.
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [model, videos @ ..] = &args[..] else {
        return Err("usage: keyfit <model> <video>...".into());
    };
    let mut centres: [Vec<f64>; 5] = Default::default();
    let mut edges_off = Vec::new();
    for video in videos {
        let (width, height, fps) = match probe(Path::new(video)) {
            Ok(size) => size,
            Err(error) => {
                println!("{video}: {error}");
                continue;
            }
        };
        let mut input = decoder(Path::new(video))?;
        let mut frames = input.stdout.take().ok_or("ffmpeg gave no output")?;
        let mut rgba = vec![0u8; width * height * 4];
        let mut engine = Engine::new(model)?;
        let mut seen = 0;
        while frames.read_exact(&mut rgba).is_ok() {
            engine.process(&rgba, width, height, seen as f64 * 1000.0 / fps)?;
            seen += 1;
            let Some(fit) = engine.fit() else { continue };
            let picture = Pixels {
                rgba: &rgba,
                width,
                height,
            };
            for reading in read_black_keys(fit, &picture) {
                centres[reading.slot].push(reading.offset());
                edges_off.push((reading.seen.0 - reading.drawn.0).abs());
                edges_off.push((reading.seen.1 - reading.drawn.1).abs());
            }
        }
        input.wait()?;
    }
    for (name, centre) in OCTAVE_BLACKS.iter().zip(centres) {
        println!(
            "{name}: {:>6} keys, centre {:+.3} white keys",
            centre.len(),
            median(centre)
        );
    }
    println!("edges off median {:.3} white keys", median(edges_off));
    Ok(())
}
