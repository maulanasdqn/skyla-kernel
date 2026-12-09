pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let r = inv_rms(x, eps);
    out.iter_mut()
        .zip(x.iter().zip(w))
        .for_each(|(o, (x, w))| *o = x * r * w);
}

pub(crate) fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let r = inv_rms(x, eps);
    x.iter_mut().zip(w).for_each(|(x, w)| *x *= r * w);
}

fn inv_rms(x: &[f32], eps: f32) -> f32 {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (ms + eps).sqrt()
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The dot product. A RISC-V CPU with the vector extension uses its kernel.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    skyla_riscv::dot_f32(a, b)
}

/// The index of the largest value; the last one on a tie. The maximum is
/// found with 16 independent lanes so that the loop vectorizes.
pub fn argmax(x: &[f32]) -> u32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let (chunks, tail) = x.as_chunks::<16>();
    for c in chunks {
        for (m, &v) in lanes.iter_mut().zip(c) {
            *m = m.max(v);
        }
    }
    let max = lanes
        .into_iter()
        .chain(tail.iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    x.iter().rposition(|&v| v == max).map_or(0, |i| i as u32)
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub(crate) fn l2norm_inplace(x: &mut [f32], eps: f32) {
    let r = 1.0 / dot(x, x).sqrt().max(eps);
    x.iter_mut().for_each(|v| *v *= r);
}
