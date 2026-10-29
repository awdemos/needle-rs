//! Exact compute substrate for Needle 3 (see `docs/substrate-design.md`).
//!
//! The arithmetic executes as f32 matrix circuits whose weights are f16
//! tensors stored inside the `.cact` archive (a self-describing RAW
//! attachment, so the format and the model loader are untouched). All
//! intermediates stay below 2^24, so f32 accumulation is exact; operands and
//! results travel as base-B digit vectors decoded by argmax over per-digit
//! score vectors — the same decode interface the LM's vocab logits would
//! provide. A small external driver owns sequencing and the token protocol;
//! there is no external arithmetic.

mod circuit;
mod driver;
mod state;
mod weights;

pub use circuit::{digit_add, digit_mul, digit_div_step, TraceDigit};
pub use driver::{AluOp, Driver, TraceStep};
pub use state::{State, NREGS};
pub use weights::{attach_blob, SubstrateWeights, MAGIC, FORMAT_VERSION};

use serde_json::{json, Value};

/// An [`needle_agent::Executor`] that routes `calc`/`add`/`sub`/`mul`/`div`
/// tool calls through the substrate driver. Tool arguments are
/// `{"a": int, "b": int}` (u64 or i64); the result envelope is
/// `{"result": int, "overflow": bool, "trace_steps": int}`.
///
/// This is the agent-level integration point: `needle-engine` and
/// `needle-agent` need no changes, so the "normal tool-calling is
/// undisturbed" gate holds structurally.
pub struct SubstrateExecutor {
    driver: Driver,
}

impl SubstrateExecutor {
    pub fn new(weights: SubstrateWeights) -> Self {
        SubstrateExecutor {
            driver: Driver::new(weights),
        }
    }

    /// Executor for the compiled-in default weights (no archive attached).
    pub fn compiled() -> Self {
        Self::new(SubstrateWeights::compile())
    }

    pub fn driver(&self) -> &Driver {
        &self.driver
    }

    pub fn driver_mut(&mut self) -> &mut Driver {
        &mut self.driver
    }

    fn get_int(args: &Value, key: &str) -> Result<i128, String> {
        let v = args
            .get(key)
            .ok_or_else(|| format!("missing argument '{key}'"))?;
        v.as_i64()
            .map(|x| x as i128)
            .or_else(|| v.as_u64().map(|x| x as i128))
            .ok_or_else(|| format!("argument '{key}' is not an integer"))
    }
}

impl needle_agent::Executor for SubstrateExecutor {
    fn call(&mut self, name: &str, arguments: &Value) -> Result<Value, String> {
        let op = match name {
            "calc" => match arguments.get("op").and_then(|v| v.as_str()) {
                Some("add") | Some("+") => AluOp::Add,
                Some("sub") | Some("-") => AluOp::Sub,
                Some("mul") | Some("*") => AluOp::Mul,
                Some("div") | Some("/") => AluOp::Div,
                other => return Err(format!("unknown calc op {other:?}")),
            },
            "add" | "calc_add" => AluOp::Add,
            "sub" | "calc_sub" => AluOp::Sub,
            "mul" | "calc_mul" => AluOp::Mul,
            "div" | "calc_div" => AluOp::Div,
            other => return Err(format!("not a substrate tool: {other}")),
        };
        let (a, b) = (Self::get_int(arguments, "a")?, Self::get_int(arguments, "b")?);
        if a < 0 || a > u64::MAX as i128 {
            return Err("argument 'a' out of u64 range".into());
        }
        if b < 0 || b > u64::MAX as i128 {
            return Err("argument 'b' out of u64 range".into());
        }
        let out = self.driver.execute(op, a as u64, b as u64)?;
        Ok(json!({
            "result": out.result,
            "overflow": out.overflow,
            "trace_steps": out.trace_steps,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use needle_agent::Executor;

    #[test]
    fn executor_routes_calc_calls() {
        let mut ex = SubstrateExecutor::compiled();
        let r = ex
            .call("calc", &json!({"op": "add", "a": 40, "b": 2}))
            .unwrap();
        assert_eq!(r["result"], 42);
        let r = ex.call("mul", &json!({"a": 6, "b": 7})).unwrap();
        assert_eq!(r["result"], 42);
        let r = ex.call("div", &json!({"a": 84, "b": 2})).unwrap();
        assert_eq!(r["result"], 42);
        assert!(ex.call("div", &json!({"a": 1, "b": 0})).is_err());
        assert!(ex.call("calc", &json!({"op": "wat", "a": 1, "b": 2})).is_err());
    }
}
