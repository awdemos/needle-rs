//! The substrate compiler: emits the f16 weight tensors, serializes them as
//! a self-describing blob, finds them inside a `.cact` archive, and appends
//! them to one (archive surgery — the format and loader are untouched).
//!
//! The substrate travels as the **last** `DTYPE_RAW` record. The embedded
//! tokenizer is the *first* `Raw` record and `Archive::tokenizer_blob()`
//! keeps finding it, so existing archives load unchanged.

use half::f16;
use needle_format::{Archive, Tensor, DTYPE_RAW, HEADER_LEN, REC_LEN};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::circuit::BASE;

pub const MAGIC: &[u8; 4] = b"NSUB";
pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Manifest {
    version: u32,
    tensors: BTreeMap<String, TensorRec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorRec {
    shape: Vec<usize>,
    /// f16 or f32 elements in the payload
    dtype: String,
    /// element offset into the payload
    offset: usize,
    len: usize,
}

/// Named f16/f32 tensors: the compiled substrate weights. Every value is an
/// exact integer below 2^24; tensors whose values are not exactly
/// representable in f16 (score biases up to 2047^2) are stored f32.
#[derive(Debug, Clone)]
pub struct SubstrateWeights {
    tensors: BTreeMap<String, (Vec<usize>, Vec<f16>)>,
    wide: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl SubstrateWeights {
    /// Compile the substrate: every weight the digit circuits use, stored
    /// losslessly (f16 where exact, f32 otherwise).
    pub fn compile() -> Self {
        let b = BASE as usize;
        let mut t: BTreeMap<String, (Vec<usize>, Vec<f16>)> = BTreeMap::new();
        let mut wide: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        // lossless storage: f16 when every value round-trips, else f32
        let mut put = |name: &str, shape: &[usize], data: Vec<f32>| {
            assert_eq!(
                shape.iter().product::<usize>(),
                data.len(),
                "{name}: shape/data mismatch"
            );
            for v in &data {
                assert!(
                    v.abs() < crate::circuit::EXACT_LIM as f32 && v.fract() == 0.0,
                    "{name}: value {v} not an exact sub-2^24 integer"
                );
            }
            if data.iter().all(|&v| f16::from_f32(v).to_f32() == v) {
                t.insert(name.to_string(), (shape.to_vec(), data.iter().map(|&v| f16::from_f32(v)).collect()));
            } else {
                wide.insert(name.to_string(), (shape.to_vec(), data));
            }
        };

        // ---- add: extract s = a + b + cin over [onehot(a)|onehot(b)|cin] ----
        let mut extract = Vec::with_capacity(2 * b + 2);
        extract.extend((0..b).map(|i| i as f32)); // a block
        extract.extend((0..b).map(|i| i as f32)); // b block
        extract.extend([0.0, 1.0]); // cin one-hot of width 2
        put("add/extract", &[1, 2 * b + 2], extract);
        let (sw, sb) = score_layer(b);
        put("add/score_w", &[b, 2], sw);
        put("add/score_b", &[b], sb);

        // ---- mul: extract features a, b, a+b, carry over
        //      [onehot(a)|onehot(b)|onehot(carry<4096)] ----
        let w = 2 * b + 4096;
        // row 0: a ; row 1: b ; row 2: a+b ; row 3: carry
        let mut rows = vec![vec![0.0f32; w]; 4];
        for j in 0..b {
            rows[0][j] = j as f32;
            rows[1][b + j] = j as f32;
            rows[2][j] = j as f32;
            rows[2][b + j] = j as f32;
        }
        for j in 0..4096 {
            rows[3][2 * b + j] = j as f32;
        }
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        put("mul/extract", &[4, w], flat);
        put("mul/sum_w", &[1, 2], vec![1.0, 1.0]);
        let (sw, sb) = score_layer(b);
        put("mul/score_w", &[b, 2], sw);
        put("mul/score_b", &[b], sb);

        // ---- div: score layer for the quotient digit ----
        let (sw, sb) = score_layer(b);
        put("div/score_w", &[b, 2], sw);
        put("div/score_b", &[b], sb);

        SubstrateWeights { tensors: t, wide }
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys().chain(self.wide.keys())
    }

    pub fn num_params(&self) -> usize {
        self.tensors.values().map(|(_, d)| d.len()).sum::<usize>()
            + self.wide.values().map(|(_, d)| d.len()).sum::<usize>()
    }

    /// f32 view of a tensor (what the circuits consume).
    pub fn get_f32(&self, name: &str) -> Option<Vec<f32>> {
        if let Some((_, d)) = self.tensors.get(name) {
            return Some(d.iter().map(|h| h.to_f32()).collect());
        }
        self.wide.get(name).map(|(_, d)| d.clone())
    }

    /// Serialize: magic + manifest + payload (f16 and f32 elements).
    pub fn to_blob(&self) -> Vec<u8> {
        let mut manifest = Manifest { version: FORMAT_VERSION, tensors: BTreeMap::new() };
        let mut payload: Vec<u8> = Vec::new();
        for (name, (shape, data)) in &self.tensors {
            manifest.tensors.insert(
                name.clone(),
                TensorRec {
                    shape: shape.clone(),
                    dtype: "f16".into(),
                    offset: payload.len() / 2,
                    len: data.len(),
                },
            );
            for h in data {
                payload.extend_from_slice(&h.to_le_bytes());
            }
        }
        for (name, (shape, data)) in &self.wide {
            manifest.tensors.insert(
                name.clone(),
                TensorRec {
                    shape: shape.clone(),
                    dtype: "f32".into(),
                    offset: payload.len() / 4,
                    len: data.len(),
                },
            );
            for v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let m = serde_json::to_vec(&manifest).expect("manifest serializes");
        let mut out = Vec::with_capacity(8 + m.len() + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(m.len() as u32).to_le_bytes());
        out.extend_from_slice(&m);
        out.extend_from_slice(&payload);
        out
    }

    pub fn from_blob(blob: &[u8]) -> Result<Self, String> {
        if blob.len() < 8 || &blob[0..4] != MAGIC {
            return Err("not a substrate blob (bad magic)".into());
        }
        let mlen = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
        let manifest: Manifest = serde_json::from_slice(&blob[8..8 + mlen])
            .map_err(|e| format!("substrate manifest: {e}"))?;
        if manifest.version != FORMAT_VERSION {
            return Err(format!("substrate blob version {}, expect {FORMAT_VERSION}", manifest.version));
        }
        let payload = &blob[8 + mlen..];
        let mut tensors = BTreeMap::new();
        let mut wide = BTreeMap::new();
        for (name, rec) in manifest.tensors {
            let esz = match rec.dtype.as_str() {
                "f16" => 2,
                "f32" => 4,
                other => return Err(format!("substrate tensor {name}: bad dtype {other:?}")),
            };
            let at = rec.offset * esz;
            let end = at + rec.len * esz;
            if end > payload.len() {
                return Err(format!("substrate tensor {name} truncated"));
            }
            if rec.len != rec.shape.iter().product::<usize>() {
                return Err(format!("substrate tensor {name} shape/len mismatch"));
            }
            if esz == 2 {
                let data: Vec<f16> = payload[at..end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c))
                    .collect();
                tensors.insert(name, (rec.shape, data));
            } else {
                let data: Vec<f32> = payload[at..end]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                wide.insert(name, (rec.shape, data));
            }
        }
        Ok(SubstrateWeights { tensors, wide })
    }

    /// Find the substrate attachment in a loaded archive. Returns `None` when
    /// the archive carries none (the normal case for stock archives).
    pub fn from_archive(ar: &Archive) -> Option<Self> {
        for t in &ar.tensors {
            if let Tensor::Raw(b) = t {
                if b.len() >= 8 && &b[0..4] == MAGIC {
                    return Self::from_blob(b).ok();
                }
            }
        }
        None
    }
}

/// Build the digit score layer: features `[d, d*d]`, row j is `[2j, -1]`
/// with bias `-j*j` (all exact in f16/f32 for base 2048).
fn score_layer(base: usize) -> (Vec<f32>, Vec<f32>) {
    let mut w = Vec::with_capacity(base * 2);
    let mut b = Vec::with_capacity(base);
    for j in 0..base {
        w.push(2.0 * j as f32);
        w.push(-1.0);
        b.push(-((j * j) as f32));
    }
    (w, b)
}

// ---------------------------------------------------------------------------
// Archive surgery: append the substrate blob as the last RAW record.
// ---------------------------------------------------------------------------

/// Append `blob` (a serialized [`SubstrateWeights`]) to the `.cact` archive
/// at `cact`, writing the result to `out`. Existing records keep their blob
/// bytes verbatim; their directory offsets shift by one record slot.
///
/// The reader-side guarantees that make this safe:
/// - the tensor directory is positional and trailing records are ignored by
///   the model loader, which walks it with a cursor;
/// - `Archive::tokenizer_blob()` returns the *first* Raw tensor — appending
///   ours after it cannot shadow the tokenizer.
pub fn attach_blob(cact: &std::path::Path, blob: &[u8], out: &std::path::Path) -> Result<(), String> {
    let raw = std::fs::read(cact).map_err(|e| e.to_string())?;
    if raw.len() < HEADER_LEN + REC_LEN {
        return Err("archive too small".into());
    }
    let num = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    // the codebook floats sit between the fixed header and the directory
    let cb_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let dir_at = HEADER_LEN + cb_len * 4;
    let blobs_at = dir_at + num * REC_LEN;
    if raw.len() < blobs_at {
        return Err("archive directory truncated".into());
    }

    let mut o = Vec::with_capacity(raw.len() + REC_LEN + blob.len());
    // header: bump num_tensors
    o.extend_from_slice(&raw[..4]);
    o.extend_from_slice(&(num as u32 + 1).to_le_bytes());
    o.extend_from_slice(&raw[8..HEADER_LEN]);
    // the codebook floats sit between the header and the directory
    o.extend_from_slice(&raw[HEADER_LEN..dir_at]);
    // directory: shift every record's offset by REC_LEN, then append ours
    for i in 0..num {
        let rec_at = dir_at + i * REC_LEN;
        let mut rec = raw[rec_at..rec_at + REC_LEN].to_vec();
        let off = u64::from_le_bytes(rec[20..28].try_into().unwrap()) + REC_LEN as u64;
        rec[20..28].copy_from_slice(&off.to_le_bytes());
        o.extend_from_slice(&rec);
    }
    let new_off = (raw.len() + REC_LEN) as u64;
    let mut rec = vec![0u8; REC_LEN];
    rec[0] = DTYPE_RAW;
    rec[1] = 0; // ndim
    rec[20..28].copy_from_slice(&new_off.to_le_bytes());
    rec[28..36].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    o.extend_from_slice(&rec);
    // blobs: originals (verbatim), then the attachment
    o.extend_from_slice(&raw[blobs_at..]);
    o.extend_from_slice(blob);
    std::fs::write(out, o).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_exact_and_blob_roundtrip() {
        let sw = SubstrateWeights::compile();
        assert!(sw.num_params() < 100_000, "substrate grew: {}", sw.num_params());
        let blob = sw.to_blob();
        let back = SubstrateWeights::from_blob(&blob).unwrap();
        assert_eq!(sw.tensor_names().collect::<Vec<_>>(), back.tensor_names().collect::<Vec<_>>());
        for n in sw.tensor_names() {
            let a = sw.get_f32(n).unwrap();
            let b = back.get_f32(n).unwrap();
            assert_eq!(a, b, "tensor {n} roundtrip");
        }
        assert!(SubstrateWeights::from_blob(&blob[..blob.len() - 3]).is_err());
    }

    #[test]
    fn score_layer_peaks_at_digit() {
        let (w, b) = score_layer(BASE as usize);
        for d in [0, 1, 777, 2047] {
            let d2 = (d * d) as f32;
            let feats = [d as f32, d2];
            let scores = crate::circuit::linear(&w, BASE as usize, 2, &feats, Some(&b));
            let am = scores
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .unwrap()
                .0;
            assert_eq!(am, d as usize);
        }
    }
}
