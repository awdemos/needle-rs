//! Weight-programmed digit circuits, exact in f32.
//!
//! One uniform digit base everywhere: 2048 = 2^11. A u64 is 6 digits
//! (66 bits, room for carries). Base 2048 is chosen so every intermediate
//! stays below 2^24, the exact-integer range of f32:
//!
//! - digit sum `s = a + b + cin` <= 4095 (< 2^12)
//! - digit product `p = a * b` <= 2047^2 (< 2^22); `(a+b)^2` <= 4094^2 (< 2^24)
//! - scoring bias `j*j` <= 2047^2 (< 2^22)
//!
//! Circuit contract: inputs arrive as one-hot blocks (a single 1.0 in an
//! f32 vector — the same discrete interface token embeddings provide);
//! every data-dependent linear map is an archived weight tensor (f16 in the
//! `.cact`, f32 at use); the only fixed nonlinearities are the exact
//! integer ops [`relu`], [`square`], [`split_base`], [`floor_div`], and
//! [`leq_one`]/[`geq_one`] (ReLU-family indicators, exact on integers).
//! Per-digit results are returned twice: as exact integers (the substrate
//! register file) and as a score vector whose argmax is the digit — the
//! decode interface the LM's vocab logits would provide.

/// Digit base for all circuits.
pub const BASE: u32 = 2048;
/// Digits per u64 (66 bits).
pub const NDIGITS: usize = 6;
/// All circuit values are exact integers below this.
pub const EXACT_LIM: f64 = (1u64 << 24) as f64;

/// One step of a digit-serial operation, with the score-vector decode.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceDigit {
    /// result digit (or quotient digit for div), exact
    pub digit: u32,
    /// carry to the next step (add: 0/1; mul: < BASE; div: remainder),
    /// exact
    pub carry: u64,
    /// argmax of `scores` — must equal `digit` (the model-facing decode)
    pub scores_argmax: u32,
    /// per-candidate scores, `scores[digit]` the unique maximum
    pub scores: Vec<f32>,
}

/// The archived substrate tensors as f32, loaded once and reused (the
/// circuits reference these slices directly — no per-step copies).
#[derive(Debug, Clone)]
pub struct Weights {
    pub add_extract: Vec<f32>,
    pub add_score_w: Vec<f32>,
    pub add_score_b: Vec<f32>,
    pub mul_extract: Vec<f32>,
    pub mul_sum_w: Vec<f32>,
    pub mul_score_w: Vec<f32>,
    pub mul_score_b: Vec<f32>,
    pub div_score_w: Vec<f32>,
    pub div_score_b: Vec<f32>,
}

impl Weights {
    pub fn load(sw: &crate::SubstrateWeights) -> Result<Self, String> {
        let g = |n: &str| sw.get_f32(n).ok_or_else(|| format!("substrate tensor {n} missing"));
        Ok(Weights {
            add_extract: g("add/extract")?,
            add_score_w: g("add/score_w")?,
            add_score_b: g("add/score_b")?,
            mul_extract: g("mul/extract")?,
            mul_sum_w: g("mul/sum_w")?,
            mul_score_w: g("mul/score_w")?,
            mul_score_b: g("mul/score_b")?,
            div_score_w: g("div/score_w")?,
            div_score_b: g("div/score_b")?,
        })
    }
}

/// `y = W x (+ b)`; W is row-major `[rows, cols]`. With one-hot x this picks
/// out whole weight entries, and every product here is an exact integer < 2^24.
pub fn linear(w: &[f32], rows: usize, cols: usize, x: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols, "linear: bad weight shape");
    assert_eq!(x.len(), cols, "linear: bad input width");
    let mut y = vec![0.0f32; rows];
    for (i, y_i) in y.iter_mut().enumerate() {
        let mut acc = b.map(|b| b[i]).unwrap_or(0.0f32);
        let row = &w[i * cols..(i + 1) * cols];
        for (xj, wj) in x.iter().zip(row) {
            if *xj != 0.0 {
                acc += wj * xj;
            }
        }
        *y_i = acc;
    }
    y
}

pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// Exact integer square (operand must be < 2^12).
pub fn square(x: f32) -> f32 {
    let y = x * x;
    debug_assert_exact(y);
    y
}

/// Split `x` into `(x mod base, x div base)`; exact for integers < 2^24.
pub fn split_base(x: f32, base: u32) -> (f32, f32) {
    let xi = x as u64;
    debug_assert_eq!(xi as f32, x, "split_base: non-integer input");
    let lo = xi % base as u64;
    let hi = xi / base as u64;
    (lo as f32, hi as f32)
}

/// `floor(x / y)` for exact integers < 2^24; f32 divide may be off by one
/// near boundaries, callers must verify and correct (see [`digit_div_step`]).
pub fn floor_div(x: f32, y: f32) -> f32 {
    debug_assert!(y > 0.0, "floor_div: zero divisor");
    let q = (x / y).floor();
    debug_assert_exact(q);
    q
}

/// 1 if the integer `x <= k`, else 0 (ReLU difference, exact on integers).
pub fn leq_one(x: f32, k: f32) -> f32 {
    relu(k + 1.0 - x) - relu(k - x)
}

/// 1 if the integer `x >= k`, else 0.
pub fn geq_one(x: f32, k: f32) -> f32 {
    relu(x - k + 1.0) - relu(x - k)
}

fn debug_assert_exact(x: f32) {
    debug_assert!(
        x.abs() < EXACT_LIM as f32,
        "value {x} outside exact f32 integer range"
    );
    debug_assert_eq!(x.fract(), 0.0, "value {x} not an exact integer");
}

/// Score vector for a digit `d`: `scores[j] = 2*j*d - d*d - j*j`, the unique
/// maximum at `j == d` (distance-squared negated, built from features
/// `[d, d*d]` so the map stays linear in archived weights).
fn digit_scores(score_w: &[f32], score_b: &[f32], d: f32) -> Vec<f32> {
    let d2 = square(d);
    let feats = [d, d2];
    let scores = linear(score_w, BASE as usize, 2, &feats, Some(score_b));
    for s in &scores {
        debug_assert_exact(*s);
    }
    scores
}

fn argmax(scores: &[f32]) -> u32 {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn trace(scores: Vec<f32>, digit: f32, carry: u64) -> TraceDigit {
    let d = digit as u32;
    let a = argmax(&scores);
    TraceDigit {
        digit: d,
        carry,
        scores_argmax: a,
        scores,
    }
}

/// `s = a + b + cin`; returns `(dout, cout)` and the score decode of
/// `dout`. The one-hot input interface (`onehot(a) | onehot(b) | cin` over
/// the extract block) is applied sparsely: a one-hot times the archived
/// extract matrix selects extract rows — the identity `onehot(i) x W = W[i]`
/// computed without materializing 8k-wide vectors.
pub fn digit_add(w: &Weights, a: u32, b: u32, cin: u32) -> TraceDigit {
    assert!(a < BASE && b < BASE && cin <= 1);
    let bsz = BASE as usize;
    let e = &w.add_extract;
    // archived extract: s = a + b + cin (row selection = one-hot matmul)
    let s = e[a as usize] + e[bsz + b as usize] + e[2 * bsz + cin as usize];
    debug_assert_exact(s);
    // fixed exact ops: cout = [s >= BASE], dout = s - BASE*cout
    let cout = geq_one(s, BASE as f32);
    let dout = s - BASE as f32 * cout;
    debug_assert_exact(dout);
    // archived score layer: decode dout as a digit
    trace(digit_scores(&w.add_score_w, &w.add_score_b, dout), dout, cout as u64)
}

/// `s = a * b + carry` over one-hot blocks (`carry < 4096`); the product is
/// the square identity `a*b = ((a+b)^2 - a^2 - b^2) / 2`, all operands of
/// the fixed square op below 2^12.
pub fn digit_mul(w: &Weights, a: u32, b: u32, carry: u64) -> TraceDigit {
    assert!(a < BASE && b < BASE && carry < 4096);
    let bsz = BASE as usize;
    let wsz = 2 * bsz + 4096;
    let e = &w.mul_extract;
    // archived extract: features a, b, a+b, carry (one-hot row selection)
    let fa = e[a as usize];
    let fb = e[wsz + bsz + b as usize];
    let fab = e[2 * wsz + a as usize] + e[2 * wsz + bsz + b as usize];
    let fc = e[3 * wsz + 2 * bsz + carry as usize];
    debug_assert_exact(fab);
    // fixed exact ops: p = a*b, s = p + carry (archived sum weights)
    let p = (square(fab) - square(fa) - square(fb)) * 0.5;
    debug_assert_exact(p);
    let s = linear(&w.mul_sum_w, 1, 2, &[p, fc], None)[0];
    debug_assert_exact(s);
    let (dout, cout) = split_base(s, BASE);
    trace(digit_scores(&w.mul_score_w, &w.mul_score_b, dout), dout, cout as u64)
}

/// One digit step of long division: `q = floor(t / b)`, `r = t - q*b`, with
/// `t < BASE * b` so `q` is a single digit. `floor_div` may mis-round by one
/// near boundaries; the exact verify-and-correct below fixes it with two
/// ReLU indicators. `t` and `b` are exact-integer scalars (the register
/// file); the quotient still decodes through the archived score layer.
pub fn digit_div_step(w: &Weights, t: u64, b: u32) -> (u32, u32, TraceDigit) {
    assert!(b > 0 && b < BASE);
    let (tf, bf) = (t as f32, b as f32);
    debug_assert_exact(tf);
    let q0 = floor_div(tf, bf);
    // exact mul q0*b (both < 2^12) and remainder
    let qb = q0 * bf;
    debug_assert_exact(qb);
    let mut rem = tf - qb;
    let mut q = q0;
    // correction pass: at most one step each direction
    let under = leq_one(rem, -1.0);
    q -= under;
    rem += under * bf;
    let over = geq_one(rem, bf);
    q += over;
    rem -= over * bf;
    debug_assert!(rem >= 0.0 && rem < bf, "division correction failed");
    debug_assert_exact(q);
    let tr = trace(digit_scores(&w.div_score_w, &w.div_score_b, q), q, 0);
    (q as u32, rem as u32, tr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SubstrateWeights;

    #[test]
    fn add_digit_all_carries() {
        let sw = SubstrateWeights::compile();
        let w = Weights::load(&sw).unwrap();
        // systematic sweep plus every carry boundary
        for a in [0, 1, 2046, 2047] {
            for b in [0, 1, 2046, 2047] {
                for cin in 0..=1 {
                    let tr = digit_add(&w, a, b, cin);
                    let s = a + b + cin;
                    assert_eq!(tr.digit, s % BASE, "add digit {a}+{b}+{cin}");
                    assert_eq!(tr.carry, (s / BASE) as u64, "add carry {a}+{b}+{cin}");
                    assert_eq!(tr.scores_argmax, tr.digit, "add decode {a}+{b}+{cin}");
                    assert!(tr.scores[tr.digit as usize] > tr.scores[(tr.digit as usize + 1) % BASE as usize]);
                }
            }
        }
    }

    #[test]
    fn mul_digit_boundaries() {
        let sw = SubstrateWeights::compile();
        let w = Weights::load(&sw).unwrap();
        for a in [0, 1, 2, 1024, 2046, 2047] {
            for b in [0, 1, 2, 1024, 2046, 2047] {
                for carry in [0, 1, 2047, 2048, 4095] {
                    let tr = digit_mul(&w, a, b, carry);
                    let s = a * b + carry as u32;
                    assert_eq!(tr.digit, s % BASE, "mul digit {a}*{b}+{carry}");
                    assert_eq!(tr.carry, (s / BASE) as u64, "mul carry {a}*{b}+{carry}");
                    assert_eq!(tr.scores_argmax, tr.digit);
                }
            }
        }
    }

    #[test]
    fn div_step_exact() {
        let sw = SubstrateWeights::compile();
        let w = Weights::load(&sw).unwrap();
        // t < BASE*b keeps q a single digit
        for b in [1, 2, 3, 1021, 2047] {
            for t in [0, 1, b as u64 - 1, b as u64, b as u64 + 1, 2047 * b as u64, 2048 * b as u64 - 1] {
                let (q, r, tr) = digit_div_step(&w, t, b);
                assert_eq!(q as u64, t / b as u64, "div q {t}/{b}");
                assert_eq!(r as u64, t % b as u64, "div r {t}/{b}");
                assert_eq!(tr.scores_argmax, tr.digit);
            }
        }
    }
}
