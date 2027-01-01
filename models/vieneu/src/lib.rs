//! Single-channel sampling for the 1024-entry V3 Turbo codebooks.
use std::slice;

// NEON projections. The name is from the Mac, where they were first used.
#[cfg(target_arch = "aarch64")]
pub mod apple;

const VOCAB: usize = 1024;

#[derive(Clone, Copy)]
struct Candidate {
    score: f32,
    id: i32,
}

pub fn sample(
    logits: &[f32],
    seen: &[i32],
    penalty: f32,
    temp: f32,
    k: usize,
    p: f32,
    draw: f64,
) -> Option<i32> {
    if !penalty.is_finite() || penalty <= 0.0 || !temp.is_finite() || !(0.0..1.0).contains(&draw) {
        return None;
    }
    let mut items = [Candidate { score: 0.0, id: 0 }; VOCAB];
    for (i, (&score, item)) in logits.iter().zip(&mut items).enumerate() {
        *item = Candidate {
            score,
            id: i as i32,
        };
    }
    // The upstream sliding window iterates each distinct code once.
    for &id in seen {
        let v = &mut items.get_mut(id as usize)?.score;
        *v = if *v < 0.0 { *v * penalty } else { *v / penalty };
    }
    if temp > 0.0 {
        for c in &mut items {
            c.score /= temp;
        }
    }
    if items.iter().any(|c| !c.score.is_finite()) {
        return None;
    }
    let order =
        |a: &Candidate, b: &Candidate| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id));
    if temp <= 0.0 {
        return items.iter().min_by(|a, b| order(a, b)).map(|c| c.id);
    }
    let n = if k == 0 { VOCAB } else { k.min(VOCAB) };
    if n < VOCAB {
        items.select_nth_unstable_by(n, order);
    }
    let top = &mut items[..n];
    top.sort_unstable_by(order);
    let peak = top[0].score;
    let mut sum = 0.0_f32;
    for c in top.iter_mut() {
        c.score = (c.score - peak).exp();
        sum += c.score;
    }
    let threshold = if p > 0.0 && p < 1.0 { p * sum } else { sum };
    let mut mass = 0.0_f64;
    let mut keep = 0;
    for c in top.iter() {
        mass += f64::from(c.score);
        keep += 1;
        if mass >= f64::from(threshold) && p > 0.0 && p < 1.0 {
            break;
        }
    }
    let mut point = draw * mass;
    for c in &top[..keep] {
        point -= f64::from(c.score);
        if point < 0.0 {
            return Some(c.id);
        }
    }
    Some(top[keep - 1].id)
}

/// Returns a code or -1 for invalid arguments.
///
/// # Safety
/// logits must point to VOCAB contiguous floats. seen must point to len
/// contiguous i32 codes if len is nonzero. Both arrays must stay live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sample_code(
    logits: *const f32,
    seen: *const i32,
    len: usize,
    penalty: f32,
    temp: f32,
    k: usize,
    p: f32,
    draw: f64,
) -> i32 {
    if logits.is_null() || len > VOCAB || (len != 0 && seen.is_null()) {
        return -1;
    }
    // SAFETY: the caller owns both arrays until this function returns.
    let logits = unsafe { slice::from_raw_parts(logits, VOCAB) };
    let seen = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(seen, len) }
    };
    sample(logits, seen, penalty, temp, k, p, draw).unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_and_greedy() {
        let mut logits = [-5.0; VOCAB];
        logits[0] = -1.0;
        logits[1] = -1.5;
        assert_eq!(sample(&logits, &[0], 2., 0., 0, 0., 0.), Some(1));
        assert_eq!(sample(&logits, &[-1], 1., 0., 0, 0., 0.), None);
    }

    #[test]
    fn top_k_and_nucleus() {
        let mut logits = [0.; VOCAB];
        logits[15] = 1000.;
        logits[8] = 999.;
        assert_eq!(sample(&logits, &[], 1., 1., 2, 0.7, 0.99), Some(15));
        assert_eq!(sample(&logits, &[], 1., 1., 2, 0.9, 0.99), Some(8));
        assert_eq!(sample(&logits, &[], 1., 1., 1, 1., 0.999), Some(15));
    }
}
