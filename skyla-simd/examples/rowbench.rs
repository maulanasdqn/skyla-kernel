//! Measures the Q8_0 row kernel on one thread over a large matrix, in GB/s.

use skyla_gguf::DType;
use skyla_simd::Q8;
use std::time::Instant;

fn main() {
    let (n_in, rows) = (1024usize, 98_304usize);
    let row_bytes = n_in / 32 * 34;
    let mut w = vec![0u8; row_bytes * rows];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 2_654_435_761) >> 13) as u8;
    }
    for r in w.chunks_mut(34) {
        r[..2].copy_from_slice(&0x2000u16.to_le_bytes());
    }
    let x: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.37).sin()).collect();
    let q = Q8::quantize(&x).expect("kernels");
    println!("{}", skyla_simd::kernels().unwrap_or("none"));
    for _ in 0..3 {
        let t = Instant::now();
        let mut s = 0.0;
        for r in w.chunks(row_bytes) {
            s += q.dot(DType::Q8_0, r).unwrap();
        }
        let dt = t.elapsed().as_secs_f64();
        println!("{:.2} GB/s ({s:.3})", w.len() as f64 / dt / 1e9);
    }
}
