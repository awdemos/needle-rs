//! The substrate driver: digit-serial u64 arithmetic built from the
//! per-digit circuits, plus the exact RAM ([`State`]). Sequencing lives
//! here — this is the RvChat analog: it presents digits, reads carries, and
//! argmaxes score vectors, but every arithmetic result comes out of the
//! weight-programmed circuits.

use crate::circuit::{digit_add, digit_mul, Weights, BASE, NDIGITS};
use crate::state::{State, FLAG_CARRY, FLAG_DIVZERO, FLAG_SIGN, FLAG_ZERO};
use crate::SubstrateWeights;

/// u64 ALU operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// One digit-step record (observability for traces/debugging).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStep {
    pub op: &'static str,
    /// position within the operation
    pub index: usize,
    pub digit: u32,
    pub carry: u64,
}

/// Result of a full [`Driver::execute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AluResult {
    /// quotient for Div, the arithmetic result otherwise (low 64 bits)
    pub result: u64,
    /// remainder for Div, high bits for Mul, borrow indicator for Sub
    pub remainder: u64,
    pub overflow: bool,
    pub trace_steps: usize,
}

fn base() -> u64 {
    BASE as u64
}

/// u64 as little-endian digits (least significant first), zero-padded.
fn digits(x: u64) -> Vec<u32> {
    let b = base();
    let mut d = Vec::with_capacity(NDIGITS);
    let mut v = x;
    for _ in 0..NDIGITS {
        d.push((v % b) as u32);
        v /= b;
    }
    d
}

/// little-endian digits back to an integer (up to 66/132 bits — use u128)
fn from_digits(d: &[u32]) -> u128 {
    let b = base() as u128;
    let mut v: u128 = 0;
    for &x in d.iter().rev() {
        v = v * b + x as u128;
    }
    v
}

pub struct Driver {
    pub state: State,
    weights: SubstrateWeights,
    w: Weights,
    trace: Vec<TraceStep>,
}

impl Driver {
    pub fn new(weights: SubstrateWeights) -> Self {
        let w = Weights::load(&weights).expect("compiled substrate weights load");
        Driver { state: State::new(), weights, w, trace: Vec::new() }
    }

    pub fn take_trace(&mut self) -> Vec<TraceStep> {
        std::mem::take(&mut self.trace)
    }

    pub fn trace(&self) -> &[TraceStep] {
        &self.trace
    }

    /// The archive-backed weights this driver runs on.
    pub fn weights(&self) -> &SubstrateWeights {
        &self.weights
    }

    /// On-circuit wrapping add of two u64s plus initial carry; returns the
    /// 6-digit sum (66 bits) — overflow iff the value exceeds 64 bits.
    fn add_digits(&mut self, a: &[u32], b: &[u32], cin0: u32) -> Vec<u32> {
        let w = &self.w;
        let mut out = vec![0u32; NDIGITS];
        let mut cin = cin0 as u64;
        for i in 0..NDIGITS {
            let tr = digit_add(w, a[i], b[i], cin as u32);
            debug_assert_eq!(tr.scores_argmax, tr.digit, "add decode mismatch");
            out[i] = tr.digit;
            cin = tr.carry;
            self.trace.push(TraceStep { op: "add", index: i, digit: tr.digit, carry: cin });
        }
        out
    }

    /// On-circuit two's-complement subtract; returns digits and the borrow.
    fn sub_digits(&mut self, a: u64, b: u64) -> (Vec<u32>, bool) {
        let w = &self.w;
        let (da, db) = (digits(a), digits(b));
        // complement digits (BASE-1-d) and add 1
        let comp: Vec<u32> = db.iter().map(|&d| (BASE - 1) - d).collect();
        let mut out = vec![0u32; NDIGITS];
        let mut cin = 1u64;
        for i in 0..NDIGITS {
            let tr = digit_add(w, da[i], comp[i], cin as u32);
            debug_assert_eq!(tr.scores_argmax, tr.digit, "sub decode mismatch");
            out[i] = tr.digit;
            cin = tr.carry;
            self.trace.push(TraceStep { op: "sub", index: i, digit: tr.digit, carry: cin });
        }
        // final carry 0 => borrow => a < b
        (out, cin == 0)
    }

    /// Fold a multi-digit carry value (up to two base-B digits) into the
    /// accumulator starting at `k0`, on-circuit.
    fn fold_carry(w: &Weights, acc: &mut [u32], k0: usize, mut c: u64) {
        let mut k = k0;
        while c > 0 && k < 2 * NDIGITS {
            let digit = (c % base()) as u32;
            c /= base();
            let s = digit_add(w, acc[k], digit, 0);
            debug_assert_eq!(s.scores_argmax, s.digit, "fold decode mismatch");
            acc[k] = s.digit;
            let mut p = s.carry;
            k += 1;
            while p > 0 && k < 2 * NDIGITS {
                let s = digit_add(w, acc[k], 0, p as u32);
                debug_assert_eq!(s.scores_argmax, s.digit, "fold-prop decode mismatch");
                acc[k] = s.digit;
                p = s.carry;
                k += 1;
            }
        }
    }

    /// On-circuit schoolbook multiply: 6x6 digit-mults plus on-circuit
    /// accumulation, 12-digit product (132 bits).
    fn schoolbook_mul(&mut self, a: u64, b: u64) -> Vec<u32> {
        let w = &self.w;
        let (da, db) = (digits(a), digits(b));
        let mut acc = vec![0u32; 2 * NDIGITS];
        for i in 0..NDIGITS {
            let mut carry = 0u64;
            for j in 0..NDIGITS {
                let tr = digit_mul(w, da[i], db[j], carry);
                debug_assert_eq!(tr.scores_argmax, tr.digit, "mul decode mismatch");
                carry = tr.carry;
                let s0 = digit_add(w, acc[i + j], tr.digit, 0);
                debug_assert_eq!(s0.scores_argmax, s0.digit, "mul-acc decode mismatch");
                acc[i + j] = s0.digit;
                let mut c = s0.carry;
                let mut k = i + j + 1;
                while c > 0 && k < 2 * NDIGITS {
                    let s = digit_add(w, acc[k], 0, c as u32);
                    debug_assert_eq!(s.scores_argmax, s.digit, "mul-prop decode mismatch");
                    acc[k] = s.digit;
                    c = s.carry;
                    k += 1;
                }
                self.trace.push(TraceStep { op: "mul", index: i * NDIGITS + j, digit: tr.digit, carry });
            }
            // fold the running product carry into the accumulator
            Self::fold_carry(&self.w, &mut acc, i + NDIGITS, carry);
        }
        acc
    }

    /// Digitwise `x <= y` on little-endian slices; digits at indices >= len
    /// are zero. Values come out of the circuits; the comparison itself is
    /// driver control flow (see docs: control is the driver, arithmetic is
    /// the circuits).
    fn leq_digits(x: &[u32], y: &[u32]) -> bool {
        let at = |d: &[u32], i: usize| d.get(i).copied().unwrap_or(0);
        let n = x.len().max(y.len());
        for k in (0..n).rev() {
            let (xi, yi) = (at(x, k), at(y, k));
            if xi != yi {
                return xi < yi;
            }
        }
        true
    }

    /// Exact integer division: binary search over the quotient; each
    /// candidate check `candidate * b <= a` runs through the on-circuit
    /// multiplier and the digitwise comparator. 64 rounds, every one exact.
    fn div_digits(&mut self, a: u64, b: u64) -> (Vec<u32>, Vec<u32>) {
        let da = digits(a);
        let mut q: u64 = 0;
        for bit in (0..64).rev() {
            let cand = q | (1u64 << bit);
            let prod = self.schoolbook_mul(cand, b);
            if Self::leq_digits(&prod, &da) {
                q = cand;
            }
        }
        // remainder: a - q*b on-circuit (q*b <= a, so no borrow)
        let qb = self.schoolbook_mul(q, b);
        let (rd, borrow) = self.sub_digits(a, from_digits(&qb[..NDIGITS]) as u64);
        debug_assert!(!borrow, "division remainder underflowed");
        (digits(q), rd)
    }

    /// Execute one ALU operation; updates [`State`] (regs[0] = result,
    /// regs[1] = remainder/overflow bits, flags).
    pub fn execute(&mut self, op: AluOp, a: u64, b: u64) -> Result<AluResult, String> {
        self.trace.clear();
        let r = match op {
            AluOp::Add => {
                let (da, db) = (digits(a), digits(b));
                let d = self.add_digits(&da, &db, 0);
                let wide = from_digits(&d);
                AluResult {
                    result: wide as u64,
                    remainder: 0,
                    overflow: wide > u64::MAX as u128,
                    trace_steps: self.trace.len(),
                }
            }
            AluOp::Sub => {
                let (d, borrow) = self.sub_digits(a, b);
                AluResult {
                    result: from_digits(&d) as u64,
                    remainder: borrow as u64,
                    overflow: false,
                    trace_steps: self.trace.len(),
                }
            }
            AluOp::Mul => {
                let d = self.schoolbook_mul(a, b);
                let wide = from_digits(&d);
                AluResult {
                    result: (wide & u64::MAX as u128) as u64,
                    remainder: (wide >> 64) as u64,
                    overflow: wide > u64::MAX as u128,
                    trace_steps: self.trace.len(),
                }
            }
            AluOp::Div => {
                if b == 0 {
                    self.state.set_flag(FLAG_DIVZERO, true);
                    return Err("division by zero".into());
                }
                let (qd, rd) = self.div_digits(a, b);
                AluResult {
                    result: from_digits(&qd) as u64,
                    remainder: from_digits(&rd) as u64,
                    overflow: false,
                    trace_steps: self.trace.len(),
                }
            }
        };
        // update the register file
        self.state.regs[0] = r.result;
        self.state.regs[1] = r.remainder;
        self.state.carry = r.remainder;
        self.state.set_flag(FLAG_ZERO, r.result == 0);
        self.state.set_flag(FLAG_CARRY, r.overflow);
        self.state.set_flag(FLAG_SIGN, op == AluOp::Sub && r.remainder != 0);
        self.state.set_flag(FLAG_DIVZERO, false);
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drv() -> Driver {
        Driver::new(SubstrateWeights::compile())
    }

    #[test]
    fn add_sub_wrapping() {
        let mut d = drv();
        assert_eq!(d.execute(AluOp::Add, 1, 2).unwrap().result, 3);
        let r = d.execute(AluOp::Add, u64::MAX, 1).unwrap();
        assert_eq!(r.result, 0);
        assert!(r.overflow);
        assert!(d.state.flag(FLAG_CARRY));
        let r = d.execute(AluOp::Sub, 0, 1).unwrap();
        assert_eq!(r.result, u64::MAX);
        assert_eq!(r.remainder, 1, "borrow flag");
        assert!(d.state.flag(FLAG_SIGN));
        let r = d.execute(AluOp::Sub, 5, 3).unwrap();
        assert_eq!(r.result, 2);
        assert_eq!(r.remainder, 0);
    }

    #[test]
    fn mul_div_exact() {
        let mut d = drv();
        let r = d.execute(AluOp::Mul, 0xFFFF_FFFF, 0xFFFF_FFFF).unwrap();
        assert_eq!(r.result, 0xFFFF_FFFE_0000_0001);
        assert_eq!(r.remainder, 0);
        let r = d.execute(AluOp::Mul, u64::MAX, 2).unwrap();
        assert!(r.overflow);
        assert_eq!(r.result, u64::MAX - 1);
        assert_eq!(r.remainder, 1);
        let r = d.execute(AluOp::Div, 1_000_000_007, 10_001).unwrap();
        assert_eq!(r.result, 1_000_000_007 / 10_001);
        assert_eq!(r.remainder, 1_000_000_007 % 10_001);
        let r = d.execute(AluOp::Div, 42, 6).unwrap();
        assert_eq!((r.result, r.remainder), (7, 0));
        let r = d.execute(AluOp::Div, 1, 3).unwrap();
        assert_eq!((r.result, r.remainder), (0, 1));
    }

    #[test]
    fn state_written() {
        let mut d = drv();
        d.execute(AluOp::Add, 40, 2).unwrap();
        assert_eq!(d.state.regs[0], 42);
        assert!(!d.state.flag(FLAG_ZERO));
        d.execute(AluOp::Sub, 42, 42).unwrap();
        assert_eq!(d.state.regs[0], 0);
        assert!(d.state.flag(FLAG_ZERO));
    }
}
