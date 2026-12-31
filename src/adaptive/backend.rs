use super::*;

pub(super) type Signature = [[[i16; 4]; 4]; BANKS];
pub(super) type Scores = [u32; BANKS];

fn energy(observed: &Signature, reference: &Signature) -> Scores {
    std::array::from_fn(|b| {
        let mut sum = 0;
        for s in 0..4 {
            let [x, y, z, w]: [i32; 4] = std::array::from_fn(|j| {
                i32::from(observed[b][s][j]) - i32::from(reference[b][s][j])
            });
            sum += 4 * ((x + z).pow(2) + (y + w).pow(2)) + 2 * ((x - z).pow(2) + (y - w).pow(2));
        }
        sum as u32
    })
}

type Latent = [f64; 2];
fn cpu(model: &Model, inputs: &[Input]) -> Vec<Latent> {
    let mut values = Vec::with_capacity(inputs.len() * BANKS);
    for row in inputs {
        let s = state(model.gate, row);
        for bank in &model.banks {
            values.push(project(bank.predict(s, row.x)));
        }
    }
    values
}

#[derive(Default)]
pub struct Backend {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal: Option<gpu::Pipeline>,
}

impl Backend {
    pub fn metal() -> Result<Self, String> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        return Ok(Self {
            metal: Some(gpu::Pipeline::open()?),
        });
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        Err("Metal requires macOS and --features metal".into())
    }

    pub(super) fn predict(&mut self, model: &Model, inputs: &[Input]) -> Vec<Latent> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(g) = &mut self.metal {
            return g.predict(model, inputs);
        }
        cpu(model, inputs)
    }

    pub(super) fn changes(
        &mut self,
        observed: &Signature,
        references: &[Signature],
    ) -> Vec<Scores> {
        assert!((1..=6).contains(&references.len()));
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(g) = &mut self.metal {
            return g.changes(observed, references);
        }
        references.iter().map(|r| energy(observed, r)).collect()
    }

    pub(super) fn compare(&mut self, model: &Model, inputs: &[Input]) -> f64 {
        let actual = self.predict(model, inputs);
        let reference = cpu(model, inputs);
        assert_eq!(actual.len(), reference.len());
        actual
            .iter()
            .flatten()
            .zip(reference.iter().flatten())
            .map(|(x, y)| {
                let d = (x - y).abs();
                assert!(d <= 1e-5 + 1e-4 * y.abs(), "latent mismatch {x} {y}");
                d
            })
            .fold(0., f64::max)
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
mod gpu {
    use super::*;
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::NonNull;

    extern "C" {
        fn swph_open_forecast(source: *const c_char) -> *mut c_void;
        fn swph_forecast(
            owner: *mut c_void,
            words: *const u32,
            rows: u32,
            weights: *const f32,
            gate: *const u32,
            out: *mut f32,
        ) -> i32;
        fn swph_change_energy(
            owner: *mut c_void,
            observed: *const i16,
            references: *const i16,
            count: u32,
            scores: *mut u32,
        ) -> i32;
        fn swph_close_forecast(owner: *mut c_void);
    }

    pub(super) struct Pipeline(NonNull<c_void>);
    impl Pipeline {
        pub(super) fn open() -> Result<Self, String> {
            let src = CString::new(include_str!("../../metal/forecast.metal")).unwrap();
            // SAFETY: the bridge compiles a NUL-terminated source synchronously.
            NonNull::new(unsafe { swph_open_forecast(src.as_ptr()) })
                .map(Self)
                .ok_or_else(|| "Metal device or pipeline unavailable".to_owned())
        }

        pub(super) fn changes(
            &mut self,
            observed: &Signature,
            references: &[Signature],
        ) -> Vec<Scores> {
            const {
                assert!(BANKS == 64);
            }
            let mut scores = vec![[0u32; BANKS]; references.len()];
            // SAFETY: signatures are packed arrays of 1024 i16s. The bridge synchronously
            // returns exactly 64 u32s per reference, and never retains these pointers.
            let code = unsafe {
                swph_change_energy(
                    self.0.as_ptr(),
                    observed.as_ptr().cast(),
                    references.as_ptr().cast(),
                    references.len() as u32,
                    scores.as_mut_ptr().cast(),
                )
            };
            assert_eq!(code, 0, "Metal change detection failed");
            scores
        }

        pub(super) fn predict(&mut self, model: &Model, inputs: &[Input]) -> Vec<Latent> {
            const {
                assert!(WIDTH == 12 && BANKS == 64);
            }
            assert!((1..=8192).contains(&inputs.len()));
            let mut words = Vec::with_capacity(inputs.len() * 13);
            for x in inputs {
                words.extend(x.tokens);
                words.push((x.x as f32).to_bits());
            }
            let mut weights = Vec::with_capacity(BANKS * 32);
            for b in &model.banks {
                weights.extend(b.offset.iter().chain(&b.slope).flatten().map(|v| *v as f32));
            }
            let mut out = vec![[0f32; 2]; inputs.len() * BANKS];
            // SAFETY: only internal, bounded cue codes and masks reach the kernel.
            // The exclusive pipeline waits for completion before returning.
            let result = unsafe {
                swph_forecast(
                    self.0.as_ptr(),
                    words.as_ptr(),
                    inputs.len() as u32,
                    weights.as_ptr(),
                    model.gate.as_ptr(),
                    out.as_mut_ptr().cast(),
                )
            };
            assert_eq!(result, 0, "Metal prediction failed");
            out.into_iter().map(|v| v.map(f64::from)).collect()
        }
    }
    impl Drop for Pipeline {
        fn drop(&mut self) {
            // SAFETY: release the single retained reference from open exactly once.
            unsafe { swph_close_forecast(self.0.as_ptr()) }
        }
    }
}
