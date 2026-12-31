//! Infer a two-register transducer using only input sequences and terminal labels.
#[cfg(all(target_os = "macos", feature = "metal"))]
use swph as _; // Link the package native Metal bridge.
type Model = [u32; 7];
struct Data {
    width: usize,
    tokens: Vec<u32>,
    labels: Vec<u32>,
}

/// The generator alone knows which symbol writes each register.
fn generate(mut seed: u64, rows: usize, width: usize) -> Data {
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };
    let mut tokens = Vec::with_capacity(rows * width);
    let mut labels = Vec::with_capacity(rows);
    for _ in 0..rows {
        let (mut a, mut b) = (0, 0);
        // Random writes followed by a longer distraction-only suffix at test time.
        let stop = 3 + (next() as usize % (width.min(12) - 3));
        for i in 0..width {
            let cue = if i < stop { next() % 3 } else { 1 };
            let bit = next() & 1;
            tokens.push(2 * cue + bit);
            match cue {
                0 => b = bit,
                2 => a = bit,
                _ => (),
            }
        }
        labels.push((a ^ b) | ((a & b) << 1) | (a << 2));
    }
    Data {
        width,
        tokens,
        labels,
    }
}

fn state(model: &Model, tokens: &[u32]) -> usize {
    let mut h = 0;
    for &x in tokens {
        let mask = model[(x >> 1) as usize];
        h = (h & !mask) | ((x & 1) * mask);
    }
    h as usize
}

fn predict(model: &Model, d: &Data) -> Vec<u32> {
    d.tokens
        .chunks_exact(d.width)
        .map(|x| model[3 + state(model, x)])
        .collect()
}

fn correct(model: &Model, d: &Data) -> usize {
    predict(model, d)
        .iter()
        .zip(&d.labels)
        .filter(|(x, y)| x == y)
        .count()
}

fn fit(train: &Data, valid: &Data) -> Model {
    // Every cue can hold, update slot 0, or update slot 1.
    (0..27)
        .map(|n| {
            let mut model = [n % 3, (n / 3) % 3, n / 9, 0, 0, 0, 0];
            let mut counts = [[0u32; 8]; 4];
            for (x, &target) in train.tokens.chunks_exact(train.width).zip(&train.labels) {
                counts[state(&model, x)][target as usize] += 1;
            }
            for (i, row) in counts.iter().enumerate() {
                model[3 + i] = (0..8).max_by_key(|&j| (row[j], 7 - j)).unwrap() as u32;
            }
            model
        })
        .max_by_key(|m| correct(m, valid))
        .unwrap()
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn gpu(model: &Model, d: &Data) -> Vec<u32> {
    use std::ffi::{c_char, CString};
    extern "C" {
        fn swph_metal(
            source: *const c_char,
            tokens: *const u32,
            rows: u32,
            width: u32,
            model: *const u32,
            out: *mut u32,
        ) -> i32;
    }
    let source = CString::new(include_str!("../../metal/recall.metal")).unwrap();
    let mut out = vec![0; d.labels.len()];
    assert_eq!(d.tokens.len(), d.width * out.len());
    assert!(u32::try_from(d.tokens.len()).is_ok());
    // SAFETY: the synchronous bridge reads the checked input shape and 7 model
    // entries; its only write is one u32 per row into the exclusive output slice.
    let code = unsafe {
        swph_metal(
            source.as_ptr(),
            d.tokens.as_ptr(),
            out.len() as u32,
            d.width as u32,
            model.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(code, 0, "Metal validation failed");
    out
}

fn main() {
    let model = fit(&generate(1, 256, 8), &generate(2, 128, 8));
    println!("model={model:?}");
    for width in [8, 32, 128] {
        let test = generate(300 + width as u64, 4096, width);
        let hits = correct(&model, &test);
        let mut last = model;
        last[1] = 1;
        println!(
            "width={width} exact={hits}/4096 forced_write={}/4096",
            correct(&last, &test)
        );
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            assert_eq!(gpu(&model, &test), predict(&model, &test));
            println!("Metal matches all CPU predictions");
        }
    }
}

#[test]
fn generalizes_across_delay() {
    let trained = fit(&generate(1, 256, 8), &generate(2, 128, 8));
    assert_eq!(trained[1], 0);
    for width in [8, 32, 128] {
        let d = generate(42, 512, width);
        assert_eq!(correct(&trained, &d), 512);
    }
}
