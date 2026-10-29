# Needle 3 Exact Compute Substrate — Design

Status: implemented 2026-10-29 in `crates/needle-substrate` (this document
describes the built system; the review that motivated it is in git history).

## Claim (honest)

A small external **driver** owns sequencing, carries, and argmax decoding;
the **arithmetic executes as weight-programmed circuits** whose weights are
tensors stored inside the `.cact` archive (a self-describing RAW attachment —
the format and the model loader are untouched). Claim = *no external
arithmetic*, not *"no external runtime"* (same division of labor as
Qwenputer's RvChat driver).

## Why this can be exact

- needle-rs dequantizes CQ weights at load and computes in **f32 throughout**
  (`crates/needle-model/src/lib.rs`).
- The only perfectly discrete channel in an LM is **token IDs** (8192 vocab,
  ~13 bits each). Operands travel as base-2048 digit tokens; results decode
  by argmax over per-digit score vectors — the same interface the LM's vocab
  logits provide.
- Substrate weights live in a **reserved lossless region** of the archive:
  f16 where exact, f32 otherwise (score biases reach 2047² > f16's exact
  integer range — the compiler auto-promotes per tensor). No codebook
  quantization touches the substrate.
- All circuit intermediates stay **< 2^24**, the exact-integer range of f32.
  Uniform digit base **2048**: digit sums < 2^12, products < 2^22, squares
  of (a+b) < 4094² < 2^24, score biases 2047² < 2^22.

## Architecture (as built)

```
SubstrateExecutor (needle_agent::Executor impl; engine untouched)
   │ intercepts calc/add/sub/mul/div tool calls
   ▼
Driver — digit-serial u64 loops, carries, argmax, State (16 regs + flags)
   │ per digit: exact integer results AND score-vector decode
   ▼
Circuits — logits = W · onehot, W from the archive (f16/f32)
   ├─ add: extract s = a+b+cin; cout = [s≥B]; score layer decodes dout
   ├─ mul: p = ((a+b)²−a²−b²)/2 (square op); s = p+carry; split base
   └─ div: binary search over q; each check candidate·b ≤ a via the
      on-circuit multiplier + digitwise compare; remainder on-circuit
Fixed nonlinearities (the "activation functions"): ReLU indicators,
square, base split — all exact on integers < 2^24.
```

One-hot inputs are applied sparsely (`onehot(i) × W = W[i]` — row
selection), so a digit step is ~1µs; division costs ~2.6ms (64 binary-search
rounds). Multi-digit carries fold digit-by-digit through the add circuit.

## Archive attachment

`attach_blob` appends the substrate as the **last DTYPE_RAW record**.
Safety invariants (tested): the model loader walks the directory with a
cursor and ignores trailing records; `Archive::tokenizer_blob()` returns the
*first* Raw record, so the tokenizer cannot be shadowed; existing blob bytes
are preserved verbatim (only directory offsets shift). Cost: 189 KB on a
35.3 MB archive → 35.5 MB total.

## Validation gates (all green)

1. **Exactness**: 80,000 random cases (20k×4 ops, edge-biased operands:
   powers of two, u64::MAX±k, small values) — zero mismatches vs the Rust
   `u64` reference (`needle-substrate demo`).
2. **Parity**: forward pass on an attached archive is bit-identical to the
   stock archive (tests/archive.rs).
3. **Regression**: the full workspace suite passes; needle-engine and
   needle-agent are unchanged, so normal tool-calling is structurally
   undisturbed.
4. **Size**: substrate attachment 189 KB ≤ 1 MB budget.
