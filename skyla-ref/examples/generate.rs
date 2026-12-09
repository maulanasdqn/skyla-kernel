//! Greedy generation with the CPU forward pass, for CPUs that have no Skyla
//! GPU engine, such as RISC-V boards.
//!
//! Usage: `generate <model.gguf> <comma-separated token ids> [tokens to generate]`

use anyhow::{Context, Result};
use skyla_gguf::Gguf;
use skyla_ref::{argmax, Model};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, ids, rest @ ..] = args.as_slice() else {
        anyhow::bail!("usage: generate <model.gguf> <token ids> [tokens to generate]");
    };
    let ids = ids
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()
        .context("token ids")?;
    let n: usize = rest
        .first()
        .map_or(Ok(8), |s| s.parse())
        .context("tokens to generate")?;

    let g = Gguf::open(path)?;
    let mut model = Model::load(&g)?;
    println!("SIMD kernels: {}", skyla_simd::kernels().unwrap_or("none"));

    let start = Instant::now();
    let mut logits = Vec::new();
    for &t in &ids {
        logits = model.forward(t);
    }
    let prompt = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let t = argmax(&logits);
        out.push(t);
        logits = model.forward(t);
    }
    let decode = start.elapsed().as_secs_f64();

    let list: Vec<String> = out.iter().map(u32::to_string).collect();
    println!("generated: {}", list.join(","));
    println!(
        "prompt {} tok in {prompt:.2}s | decode {n} tok at {:.2} tok/s",
        ids.len(),
        n as f64 / decode
    );
    Ok(())
}
