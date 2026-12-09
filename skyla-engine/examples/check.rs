//! Runs the GPU engine and the CPU reference side by side, for any backend.
//!
//! Usage: `check <model.gguf> <comma-separated token ids> [steps] [kv: f16|v8|q8]`

use anyhow::{bail, Context, Result};
use skyla_engine::{Engine, KvPrecision};
use skyla_gguf::Gguf;
use skyla_ref::{argmax, Model};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, ids, rest @ ..] = args.as_slice() else {
        bail!("usage: check <model.gguf> <token ids> [steps] [kv: f16|v8|q8]");
    };
    let ids = ids
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()
        .context("token ids")?;
    let steps: usize = rest.first().map_or(Ok(8), |s| s.parse()).context("steps")?;
    let kv = match rest.get(1).map(String::as_str).unwrap_or("v8") {
        "f16" => KvPrecision::F16,
        "q8" => KvPrecision::Q8,
        _ => KvPrecision::F16KeysQ8Values,
    };

    let g = Gguf::open(path)?;
    let t = Instant::now();
    let profile = std::env::var_os("SKYLA_PROFILE").is_some();
    let mut engine = Engine::new(&g, 1024, kv, profile)?;
    println!("{} | loaded in {:.2?} | kv {kv:?}", engine.device_name(), t.elapsed());
    let mut reference = Model::load(&g)?;

    let mut worst = 0.0f32;
    let mut diffs = 0;
    let gpu = engine.prefill(&ids)?.to_vec();
    let mut cpu = Vec::new();
    for &tok in &ids {
        cpu = reference.forward(tok);
    }
    let mut next = argmax(&gpu);
    let mut report = |i: usize, gpu: &[f32], cpu: &[f32]| {
        let d = gpu.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        worst = worst.max(d);
        let (gt, ct) = (argmax(gpu), argmax(cpu));
        diffs += (gt != ct) as usize;
        println!("pos {i:>4}  gpu {gt:>6}  cpu {ct:>6}  max|dlogit| {d:.4}");
    };
    report(ids.len() - 1, &gpu, &cpu);
    for i in 0..steps {
        let gpu = engine.step(next)?.to_vec();
        let cpu = reference.forward(next);
        report(ids.len() + i, &gpu, &cpu);
        next = argmax(&gpu);
    }
    println!(
        "worst |dlogit| {worst:.4}, {diffs} top-1 differences in {} steps",
        steps + 1
    );

    engine.reset();
    let t = Instant::now();
    engine.prefill(&ids)?;
    let prefill = t.elapsed().as_secs_f64();
    let t = Instant::now();
    for _ in 0..steps {
        next = argmax(engine.step(next)?);
    }
    let decode = t.elapsed().as_secs_f64();
    println!(
        "prefill {} tok at {:.1} tok/s | decode {steps} tok at {:.2} tok/s",
        ids.len(),
        ids.len() as f64 / prefill,
        steps as f64 / decode
    );
    if profile {
        let mut stages: Vec<(&str, f64)> = Vec::new();
        for (label, ns) in engine.last_step_profile(false)? {
            match stages.iter_mut().find(|s| s.0 == label) {
                Some(s) => s.1 += ns,
                None => stages.push((label, ns)),
            }
        }
        for (label, ns) in stages {
            println!("  {label:<16} {:>9.3} ms", ns / 1e6);
        }
    }
    Ok(())
}
