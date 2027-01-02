//! Deterministic CPU readouts. The Python harness supplies a contiguous [16,64] window.
pub const BANKS: usize = 64;
pub const TICKS: usize = 16;
pub type Window = [[f64; BANKS]; TICKS];

#[derive(Debug, Copy, Clone)]
#[repr(u32)]
pub enum Rule {
    Count,
    Clipped,
    Recurrent,
    Independent,
    Refractory,
    Spaced,
    Guarded,
    Censored,
}

fn first_max<const N: usize>(score: &[f64; N]) -> usize {
    (1..N).fold(0, |a, b| if score[b] > score[a] { b } else { a })
}

pub fn select(e: &Window, rule: Rule, scale: f64, weights: [f64; 3]) -> usize {
    select_window(e, rule, scale, weights)
}

fn select_window<const N: usize>(
    e: &[[f64; N]; TICKS],
    rule: Rule,
    scale: f64,
    weights: [f64; 3],
) -> usize {
    first_max(&score_window(e, rule, scale, weights))
}

fn score_window<const N: usize>(
    e: &[[f64; N]; TICKS],
    rule: Rule,
    scale: f64,
    weights: [f64; 3],
) -> [f64; N] {
    use Rule::*;
    let mut score = [0.; N];
    match rule {
        Count | Clipped | Censored => {
            for row in e {
                for (s, &x) in score.iter_mut().zip(row) {
                    *s += if matches!(rule, Count) {
                        (x > scale) as u8 as f64
                    } else if matches!(rule, Censored) {
                        if x > scale {
                            1.0
                        } else {
                            x.min(5.)
                        }
                    } else {
                        x.min(scale)
                    };
                }
            }
        }
        Guarded => {
            // Ignore isolated high-energy sensor contamination only when it
            // persists for three consecutive samples. No access to fault labels.
            for t in 0..TICKS {
                for (i, s) in score.iter_mut().enumerate() {
                    let x = e[t][i];
                    let burst = x > scale
                        && (t.saturating_sub(2)..=t.min(TICKS - 3))
                            .any(|k| e[k][i] > scale && e[k + 1][i] > scale && e[k + 2][i] > scale);
                    *s += if burst { 1.0 } else { x.min(5.) };
                }
            }
        }
        Spaced => {
            // Non-neural baseline: greedily count threshold crossings at least
            // three ticks apart.
            let mut next = [0; N];
            for (t, row) in e.iter().enumerate() {
                for i in 0..N {
                    if t >= next[i] && row[i] > scale {
                        score[i] += 1.;
                        next[i] = t + 3;
                    }
                }
            }
        }
        Recurrent | Independent | Refractory => {
            let mut v = [0.; N];
            let mut last = [false; N];
            let mut next = [0; N];
            let mut total = 0;
            let levels = [1.6 * scale, 3. * scale, 12. * scale];
            let cumulative = [
                0.,
                weights[0],
                weights[0] + weights[1],
                weights.iter().sum(),
            ];
            for (t, row) in e.iter().enumerate() {
                let mut fired = 0;
                for i in 0..N {
                    if t < next[i] {
                        last[i] = false;
                        continue;
                    }
                    let x = row[i];
                    let level = (x > levels[0]) as usize
                        + (x > levels[1]) as usize
                        + (x > levels[2]) as usize;
                    let mut drive = cumulative[level];
                    if !matches!(rule, Independent) {
                        let prior = last[i] as i32;
                        drive =
                            (drive + 0.16 * prior as f64 - 0.025 * (total - prior) as f64).max(0.);
                    }
                    v[i] *= 0.7;
                    if v[i] < 0.001 {
                        v[i] = 0.;
                    }
                    v[i] += drive;
                    last[i] = v[i] >= 1.;
                    if last[i] {
                        v[i] = 0.;
                        score[i] += 1.;
                        fired += 1;
                        if matches!(rule, Refractory) {
                            next[i] = t + 3;
                        }
                    }
                }
                total = fired;
            }
            for i in 0..N {
                score[i] += v[i];
            }
        }
    }
    score
}

/// Returns the selected bank or -1 for an invalid selector/shape.
///
/// # Safety
/// Inputs must reference aligned, initialized, immutable f64 arrays of the
/// specified length and three weights respectively for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn swph_select(
    data: *const f64,
    len: usize,
    mode: u32,
    scale: f64,
    weights: *const f64,
) -> i32 {
    use Rule::*;
    let modes = [
        Count,
        Clipped,
        Recurrent,
        Independent,
        Refractory,
        Spaced,
        Guarded,
        Censored,
    ];
    let Some(&rule) = modes.get(mode as usize) else {
        return -1;
    };
    if len != BANKS * TICKS
        || data.is_null()
        || weights.is_null()
        || scale <= 0.
        || !scale.is_finite()
    {
        return -1;
    }
    // SAFETY: fixed dimensions checked above. Callers guarantee pointer validity.
    unsafe {
        select(
            &*data.cast::<Window>(),
            rule,
            scale,
            *weights.cast::<[f64; 3]>(),
        ) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn time_matters() {
        let mut e = [[0.; BANKS]; TICKS];
        for t in 0..4 {
            e[t][0] = 5.;
            e[t * 4][1] = 5.;
        }
        assert_eq!(select(&e, Rule::Count, 1., [1.; 3]), 0);
        for method in [Rule::Refractory, Rule::Spaced] {
            assert_eq!(select(&e, method, 1., [1.; 3]), 1);
        }
    }
    #[test]
    fn late_peak() {
        let mut e = [[1.; BANKS]; TICKS];
        for row in &mut e[13..] {
            row[1] = 25.;
        }
        for row in &mut e[..3] {
            row[2] = 25.;
        }
        e[10][5] = 3.;
        assert_eq!(select(&e, Rule::Guarded, 8., [1.; 3]), 5);
    }
}

pub mod adaptive;
pub mod compute;
