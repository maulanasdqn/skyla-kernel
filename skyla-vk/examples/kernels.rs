//! Runs single kernels on known data and compares them with the CPU, to check
//! a driver.

use anyhow::Result;
use skyla_vk::Context;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn float(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
}

fn f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = ((bits >> 13) & 0x3ff) as u16;
    match exp {
        e if e <= 0 => sign,
        e if e >= 31 => sign | 0x7c00,
        e => sign | ((e as u16) << 10) | mant,
    }
}

/// matvec_q8_0 on an n_out x n_in matrix with ROWS rows for each subgroup.
/// INPUT 1 folds an RMS norm with weights g; INPUT 2 reads silu(x) * up.
/// Returns the worst error and the time of one product.
fn q8_0(
    ctx: &Context,
    name: &'static str,
    (waves, rows): (u32, u32),
    input: u32,
    n_in: usize,
    n_out: usize,
) -> Result<(f32, f64)> {
    let eps = 1e-6f32;
    let mut rng = Rng(42);
    let q: Vec<i8> = (0..n_in * n_out).map(|_| (rng.next() % 255) as i32 as i8).collect();
    let d: Vec<f32> = (0..n_in * n_out / 32)
        .map(|_| 0.01 + (rng.next() % 100) as f32 / 1e4)
        .collect();
    let x: Vec<f32> = (0..n_in).map(|_| rng.float()).collect();
    let d16: Vec<u16> = d.iter().map(|&v| f16_bits(v)).collect();
    let dq: Vec<f32> = d16.iter().map(|&h| half_to_f32(h)).collect();

    let g: Vec<f32> = (0..n_in).map(|_| 0.5 + rng.float().abs()).collect();
    let up: Vec<f32> = (0..n_in).map(|_| rng.float()).collect();
    let q_bytes = q.len();
    let g_off = q_bytes + d16.len() * 2;
    let mut w = ctx.alloc_host((g_off + 4 * n_in) as u64)?;
    let wb = w.as_mut_slice().unwrap();
    for (o, v) in wb.iter_mut().zip(&q) {
        *o = *v as u8;
    }
    for (i, h) in d16.iter().enumerate() {
        wb[q_bytes + 2 * i..q_bytes + 2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    for (i, v) in g.iter().enumerate() {
        wb[g_off + 4 * i..g_off + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut a = ctx.alloc_host(((2 * n_in + n_out + 64) * 4) as u64)?;
    let af = a.as_f32_mut().unwrap();
    af[..n_in].copy_from_slice(&x);
    af[n_in..2 * n_in].copy_from_slice(&up);
    let y_off = 2 * n_in;
    let p = ctx.create_pipeline(name, &[waves, 0, rows, 0, 32, input])?;
    p.bind_buffers(&[&w, &w, &a, &a, &a, &w]);
    let aux = match input {
        1 => (g_off / 4) as u32,
        _ => n_in as u32,
    };
    let push = [
        0,
        (q_bytes / 2) as u32,
        0,
        y_off as u32,
        n_in as u32,
        n_out as u32,
        0,
        0,
        0,
        aux,
        eps.to_bits(),
    ];
    let groups = (n_out as u32).div_ceil(waves * rows);
    let rec = ctx.record(false, |r| {
        r.dispatch(&p, [groups, 1, 1], &push);
        r.host_barrier();
    })?;
    let mut time = f64::MAX;
    for _ in 0..20 {
        let t = std::time::Instant::now();
        ctx.replay(&rec)?;
        time = time.min(t.elapsed().as_secs_f64());
    }
    let rms = 1.0 / ((x.iter().map(|v| v * v).sum::<f32>() / n_in as f32) + eps).sqrt();
    let xin: Vec<f32> = match input {
        1 => x.iter().zip(&g).map(|(x, g)| x * g * rms).collect(),
        2 => x.iter().zip(&up).map(|(x, u)| x / (1.0 + (-x).exp()) * u).collect(),
        _ => x.clone(),
    };
    let y = &a.as_f32().unwrap()[y_off..y_off + n_out];
    let mut worst = 0.0f32;
    for (r, &got) in y.iter().enumerate().take(4096) {
        let want: f32 = (0..n_in)
            .map(|i| dq[(r * n_in + i) / 32] * q[r * n_in + i] as f32 * xin[i])
            .sum();
        worst = worst.max((got - want).abs());
    }
    Ok((worst, time))
}

fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        e => sign * (1.0 + mant / 1024.0) * 2f32.powi(e - 15),
    }
}

/// matmul_simd for Q8_0 weights and `tokens` f16 token vectors, against the
/// CPU. Returns the worst error and the time.
fn matmul_q8_0(ctx: &Context, n_in: usize, n_out: usize, tokens: usize) -> Result<(f32, f64)> {
    let mut rng = Rng(7);
    let q: Vec<i8> = (0..n_in * n_out).map(|_| (rng.next() % 255) as i32 as i8).collect();
    let d16: Vec<u16> = (0..n_in * n_out / 32)
        .map(|_| f16_bits(0.01 + (rng.next() % 100) as f32 / 1e4))
        .collect();
    let x16: Vec<u16> = (0..n_in * tokens).map(|_| f16_bits(rng.float())).collect();
    let q_bytes = q.len();
    let mut w = ctx.alloc_host((q_bytes + d16.len() * 2) as u64)?;
    let wb = w.as_mut_slice().unwrap();
    for (o, v) in wb.iter_mut().zip(&q) {
        *o = *v as u8;
    }
    for (i, h) in d16.iter().enumerate() {
        wb[q_bytes + 2 * i..q_bytes + 2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    // The arena: ctl words, then the f16 tokens, then the outputs.
    let x_words = 64;
    let y_off = x_words + n_in * tokens / 2;
    let mut a = ctx.alloc_host(((y_off + n_out * tokens + 64) * 4) as u64)?;
    {
        let au = a.as_u32_mut().unwrap();
        au[2] = tokens as u32;
        let ab = a.as_mut_slice().unwrap();
        for (i, h) in x16.iter().enumerate() {
            ab[4 * x_words + 2 * i..4 * x_words + 2 * i + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    let p = ctx.create_pipeline("matmul_simd", &[0, 0, 0, 1, 64])?;
    p.bind_buffers(&[&w, &w, &a, &a, &a]);
    let push = [
        0,
        (q_bytes / 2) as u32,
        0,
        0,
        (2 * x_words) as u32,
        y_off as u32,
        n_in as u32,
        n_out as u32,
        n_in as u32,
        n_out as u32,
        0,
        0,
        1,
    ];
    let groups = [(n_out as u32).div_ceil(128), 1, (tokens as u32).div_ceil(64)];
    let rec = ctx.record(false, |r| {
        r.dispatch(&p, groups, &push);
        r.host_barrier();
    })?;
    let mut time = f64::MAX;
    for _ in 0..10 {
        let t = std::time::Instant::now();
        ctx.replay(&rec)?;
        time = time.min(t.elapsed().as_secs_f64());
    }
    let y = &a.as_f32().unwrap()[y_off..y_off + n_out * tokens];
    let mut worst = 0.0f32;
    for t in 0..tokens {
        for r in 0..n_out {
            let want: f32 = (0..n_in)
                .map(|i| {
                    half_to_f32(d16[(r * n_in + i) / 32]) * q[r * n_in + i] as f32 * half_to_f32(x16[t * n_in + i])
                })
                .sum();
            worst = worst.max((y[t * n_out + r] - want).abs());
        }
    }
    Ok((worst, time))
}

/// The read bandwidth of a storage buffer of `mib` MiB, with `groups`
/// workgroups of `threads` threads, in GB/s.
fn bandwidth(ctx: &Context, mib: u64, threads: u32, groups: u32) -> Result<f64> {
    let mut src = ctx.alloc_host(mib << 20)?;
    src.as_mut_slice().unwrap().fill(1);
    let dst = ctx.alloc_host(64)?;
    let p = ctx.create_pipeline("bandwidth", &[threads])?;
    p.bind_buffers(&[&src, &dst]);
    let n = ((mib << 20) / 16) as u32;
    let rec = ctx.record(false, |r| r.dispatch(&p, [groups, 1, 1], &[n]))?;
    let mut best = f64::MAX;
    for _ in 0..30 {
        let t = std::time::Instant::now();
        ctx.replay(&rec)?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    Ok((mib << 20) as f64 / best / 1e9)
}

fn main() -> Result<()> {
    let ctx = Context::new()?;
    println!("{}", ctx.device_name());
    for (n_in, n_out, tokens) in [(256, 128, 1), (512, 256, 5), (1024, 512, 70), (1024, 3072, 128)] {
        let (e, t) = matmul_q8_0(&ctx, n_in, n_out, tokens)?;
        println!(
            "matmul_simd q8_0 {n_out}x{n_in}, {tokens} tokens: worst error {e:.5}, {:.2} ms, {:.1} GFLOPS",
            t * 1e3,
            2.0 * (n_in * n_out * tokens) as f64 / t / 1e9
        );
    }
    for (threads, groups) in [(64, 1024), (256, 1024)] {
        println!(
            "bandwidth 256 MiB, {threads} x {groups}: {:.1} GB/s",
            bandwidth(&ctx, 256, threads, groups)?
        );
    }
    for input in [0, 1, 2] {
        for rows in [1, 2, 4] {
            let (e, _) = q8_0(&ctx, "matvec_q8_0", (4, rows), input, 512, 96)?;
            println!("matvec_q8_0 input {input} rows {rows}: worst error {e:.5}");
        }
    }
    Ok(())
}
