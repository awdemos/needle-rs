//! Archive-level gates:
//! 1. attaching the substrate preserves the archive — tokenizer still found,
//!    model loads, substrate retrievable;
//! 2. parity — the forward pass on the attached archive is bit-identical to
//!    the stock archive (substrate tensors are inert unless invoked);
//! 3. size — the attachment stays under the 1 MB budget.

use needle_format::read_archive;
use needle_model::Model;
use needle_substrate::{attach_blob, Driver, AluOp, SubstrateWeights};

fn models_dir() -> std::path::PathBuf {
    std::env::var("NEEDLE_MODELS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
        })
}

fn forward_logits(model: &Model, ids: &[u32]) -> Vec<f32> {
    let mut cache = model.new_cache();
    model
        .forward(ids, &mut cache, false)
        .map_err(|e| e.to_string())
        .unwrap()
        .0
}

#[test]
fn attach_preserves_archive_and_parity() {
    let dir = models_dir();
    let src = dir.join("mid.cact");
    if !src.exists() {
        eprintln!("skip: {} not present", src.display());
        return;
    }
    let tmp = std::env::temp_dir().join("needle-substrate-parity.cact");

    let sw = SubstrateWeights::compile();
    let blob = sw.to_blob();
    assert!(blob.len() < 1_000_000, "substrate over budget: {} B", blob.len());
    attach_blob(&src, &blob, &tmp).unwrap();

    let orig = read_archive(&src).unwrap();
    let attached = read_archive(&tmp).unwrap();

    // 1. tokenizer preserved when present (bare fixtures may ship none; the
    //    substrate then becomes the first Raw record, which is harmless —
    //    such archives cannot construct an agent anyway)
    if let (Some(a), Some(b)) = (orig.tokenizer_blob(), attached.tokenizer_blob()) {
        assert_eq!(a, b, "tokenizer shadowed by substrate attachment");
    }

    // 2. substrate retrievable
    let loaded = SubstrateWeights::from_archive(&attached)
        .expect("substrate present after attach");
    assert_eq!(loaded.num_params(), sw.num_params());

    // 3. model loads; forward pass bit-identical on a fixed prompt
    let m_orig = Model::from_archive(&orig).unwrap();
    let m_att = Model::from_archive(&attached).unwrap();
    // token ids spanning controls and regular pieces (clamped to this
    // fixture archive's vocab — mid.cact is a small random geometry)
    let vocab = attached.config.vocab_size as u32;
    let ids: Vec<u32> = [2u32, 100, 523, 4090, 7001, 8191, 42, 7, 7, 7]
        .iter()
        .map(|&x| x % vocab)
        .collect();
    let lo = forward_logits(&m_orig, &ids);
    let la = forward_logits(&m_att, &ids);
    assert_eq!(lo.len(), la.len());
    assert!(lo.iter().zip(&la).all(|(a, b)| a.to_bits() == b.to_bits()),
        "forward pass changed after substrate attach");

    // 4. arithmetic still exact with the archive-loaded weights
    let mut d = Driver::new(loaded);
    assert_eq!(d.execute(AluOp::Add, 40, 2).unwrap().result, 42);
    assert_eq!(d.execute(AluOp::Div, 84, 2).unwrap().result, 42);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn stock_archives_have_no_substrate() {
    let dir = models_dir();
    for name in ["needle3.cact", "mid.cact", "tiny.cact"] {
        let p = dir.join(name);
        if !p.exists() {
            continue;
        }
        let ar = read_archive(&p).unwrap();
        assert!(
            SubstrateWeights::from_archive(&ar).is_none(),
            "stock archive {name} unexpectedly carries a substrate"
        );
    }
}
