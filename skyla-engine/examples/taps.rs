//! Prints the residual stream after some layers, to compare two backends.
//!
//! Usage: `taps <model.gguf> <comma-separated token ids>`

use anyhow::{bail, Result};
use skyla_engine::{Engine, KvPrecision};
use skyla_gguf::Gguf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, ids] = args.as_slice() else {
        bail!("usage: taps <model.gguf> <token ids>");
    };
    let ids: Vec<u32> = ids.split(',').map(str::parse).collect::<Result<_, _>>()?;
    let g = Gguf::open(path)?;
    let mut engine = Engine::new(&g, 256, KvPrecision::F16, false)?;
    let layers: Vec<usize> = (0..engine.config.n_layer).step_by(3).collect();
    engine.residuals(&ids, &layers, |t, i, x| {
        let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!(
            "token {t} after layer {:>2}: norm {norm:>10.4} first {:>9.4} {:>9.4} {:>9.4} {:>9.4}",
            layers[i], x[0], x[1], x[2], x[3]
        );
    })?;
    Ok(())
}
