# needle-rs

<!-- product-intro-video -->
<a href="https://github.com/awdemos/needle-rs/releases/download/intro-video/awdemos-needle-rs-intro.mp4?v=3"><img src="https://github.com/awdemos/needle-rs/releases/download/intro-video/awdemos-needle-rs-preview.gif?v=3" alt="Needle RS intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/needle-rs/releases/download/intro-video/awdemos-needle-rs-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/needle-rs/releases/download/intro-video/awdemos-needle-rs-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


A Rust port of [Needle 3](https://github.com/awdemos/needle) (Cactus Compute), the on-device model for tool calling, device control, and structured extraction. This workspace reads the same `.cact` weight archives and runs inference in pure Rust: no native engine, no JAX, no native SentencePiece library. Current workspace version is 3.0.1.

> **Disclaimer:** needle-rs is a community project. It is not affiliated with, endorsed by, or supported by Cactus Compute (the developers of Needle), and it is not an official Rust implementation of Needle. Trademarks and model weights belong to their respective owners; weights are downloaded from the upstream project's published channels.

## Requirements

- A Rust toolchain that supports edition 2021 (the workspace sets `edition = "2021"`).
- Network access for `needle-rs download`, which fetches the base archive from the upstream model host.
- A real weight archive at `models/needle3.cact` if you want the real-weight tests to run. Those tests skip when the file is absent.

## What it does

```
crates/
  needle-format     .cact archive reader (header, CQ 1/2/3/4-bit + ternary, tokenizer blob)
  needle-tokenizer  the SentencePiece byte-pair-encoding (BPE) tokenizer, reimplemented in Rust
  needle-model      the SAN forward pass: engram memory, MHC lanes, grouped-query attention
                    (GQA) with conv taps, Hadamard MLP, probe heads; incremental key/value
                    (KV) cached decoding
  needle-engine     prompt rendering, grammar-constrained tool-call decode, confidence gating,
                    response envelope
  needle-agent      the `Needle` agent API: complete / run / extract / embed, grounding
  needle-build      checkpoint to .cact export: safetensors reader, LoRA (low-rank adaptation)
                    merge, rung slicing, CQ quantization
  needle-substrate  lower-level weight/state/circuit plumbing; see docs/substrate-design.md
  needle-cli        the `needle-rs` binary
examples/
  smart_home        example program built on the agent API
scripts/            Python reference helpers used to build differential test fixtures
```

Terms used above: the SAN is the model architecture; "engram memory" and "MHC lanes" are its state blocks; a "rung" is one size step of the model ladder; CQ stands for Cactus Quants, the archive's quantization scheme (W4A8 by default, meaning 4-bit weights and 8-bit activations); tps means tokens per second.

## Quick start

```sh
cargo build --release
./target/release/needle-rs download --out models          # fetch the base needle3.cact
./target/release/needle-rs run --model models/needle3.cact \
    --query "turn on the living room lights" --tools tools.json
```

`tools.json` is a JSON array of tool descriptions in the same JSON Schema shape the Python package consumes:

```json
[
  {
    "name": "set_lights",
    "description": "Turn a room's lights on or off",
    "parameters": {
      "type": "object",
      "properties": {
        "room": {"type": "string"},
        "on": {"type": "boolean"}
      },
      "required": ["room", "on"]
    }
  }
]
```

Library use:

```rust
let mut agent = needle_agent::Needle::new(
    std::path::Path::new("models/needle3.cact"),
    tools,               // Vec<serde_json::Value> raw JSON Schemas
    None,                // optional system facts; a `date:` fact is auto-prefixed
)?;
let response = agent.complete("turn on the living room lights")?;
println!("{}", serde_json::to_string_pretty(&response.to_json())?);
```

Each turn returns one envelope. Illustrative shape (field values are not fixed):

```json
{
  "type": "call", "success": true, "error": null, "error_code": null,
  "function_calls": [{"name": "set_lights", "arguments": {"room": "living room", "on": true}}],
  "suppressed_calls": [], "reasoning": "...", "confidence": 0.72,
  "prefill_tps": 48.0, "decode_tps": 12.0
}
```

Off-topic input returns an empty `function_calls` list. Calls the engine is unsure about move to `suppressed_calls`, so you can show them to the user for confirmation.

## CLI

```
needle-rs run --model m.cact --query "..." --tools tools.json [--system "..."] [--max-tokens N]
needle-rs info --model m.cact          # header geometry
needle-rs tokens --model m.cact --text "..."   # tokenizer debug
needle-rs embed --model m.cact --text "..."    # sentence embedding (needs an embedding head)
needle-rs download --out models        # fetch the base archive
needle-rs build ckpt.safetensors [--lora adapter.safetensors] [--layers N] \
    --out tuned.cact --tokenizer-from models/needle3.cact
```

## Build and export your own archive

```sh
# from a checkpoint (LoRA-merged, any ladder rung 2..20), tokenizer copied from the base:
needle-rs build checkpoints/needle3.safetensors --layers 8 --out needle3-8l.cact \
    --tokenizer-from models/needle3.cact
```

The exporter quantizes weights with Cactus Quants (CQ, W4A8 by default) at group 128. The Hadamard permutations reproduce `np.random.RandomState(11/13).permutation` exactly.

## Verification status

Exact, checked by differential tests against the Python JAX reference on the real weights and on random models of several geometries:

- `.cact` parsing and CQ dequantization (2/3/4-bit, ternary), against `needle.model.export.read_export`: see `crates/needle-format/tests/cq_dump.rs` and `crates/needle-format/tests/malformed.rs`.
- The SAN forward pass, logits and per-layer cells, plus greedy decode of a tool-call prompt: see `crates/needle-model/tests/oracle.rs`, `crates/needle-model/tests/validation.rs`, and `crates/needle-model/tests/smoke.rs`.
- The embedded tokenizer, token ids against `RefTokenizer`: see `crates/needle-tokenizer/tests`.
- Tool-call selection and argument grounding, end to end: see `crates/needle-engine/tests/e2e.rs`.

Approximated, where the closed-source engine's internals are not public:

- **Confidence**: `min(sigmoid(confidence_head), mean token probability of the tool-call region)`. The native engine reports higher scores (for example 1.0 for clean calls). The suppression floor and the gating semantics match.
- **Grammar**: guarantees well-formed, schema-shaped calls (types, enums, required keys). Numeric ranges and string patterns are not enforced at decode time.
- **Multi-turn result feedback**: the engine's exact wire format is not public, so results are fed back in a `<tool_result>` user turn.
- The published base archive ships only the confidence probe head, so `embed()` returns `None` unless a tuned archive carries the embedding head.

Training is out of scope for this project: LoRA fine-tuning and data generation live in the JAX stack. Weights are consumed and exported, not trained.

## Tests and scripts

```sh
cargo test --workspace --release
```

Real-weight end-to-end tests skip gracefully if `models/needle3.cact` is absent; fetch it with `needle-rs download --out models`.

The Python helpers under `scripts/` produce the reference fixtures and reference outputs used by those tests: `make_oracle.py` generates the differential fixtures, and `ref_real.py`, `ref_layer0.py`, `jax_real_greedy.py`, and `ablate_bisect.py` produce reference activations, greedy decode output, and bisection traces from the JAX implementation.

## License

Apache-2.0 (same as the upstream Needle project).
