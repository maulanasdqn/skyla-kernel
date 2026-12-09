//! RISC-V vector kernels for the CPU path.
//!
//! The kernels are RVV 1.0 assembly in `asm/`. They need only the V
//! extension. A matrix-vector product first quantizes the vector to int8
//! ([`Q8`]), then multiplies each weight row with it in integers, as
//! llama.cpp does. Rust unpacks the f16 and 6-bit block scales, and the
//! assembly does the vector work. On other CPUs, [`Q8::quantize`] returns
//! `None` and the f32 functions use plain Rust.

use skyla_gguf::{q4k_scale_min, DType};

#[cfg(target_arch = "riscv64")]
mod rvv {
    core::arch::global_asm!(include_str!("../asm/quantize_q8.S"));
    core::arch::global_asm!(include_str!("../asm/dot_q8_0.S"));
    core::arch::global_asm!(include_str!("../asm/dot_q4k.S"));
    core::arch::global_asm!(include_str!("../asm/dot_q6k.S"));
    core::arch::global_asm!(include_str!("../asm/dot_f32.S"));
    core::arch::global_asm!(include_str!("../asm/axpy_f32.S"));

    extern "C" {
        pub fn skyla_rv_quantize_q8(x: *const f32, blocks: usize, qs: *mut i8, d: *mut f32, sums: *mut i32);
        pub fn skyla_rv_dot_q8_0(row: *const u8, xq: *const i8, scales: *const f32, blocks: usize) -> f32;
        pub fn skyla_rv_dot_q4k(qs: *const u8, xq: *const i8, scales: *const f32) -> f32;
        pub fn skyla_rv_dot_q6k(block: *const u8, xq: *const i8, scales: *const f32) -> f32;
        pub fn skyla_rv_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32;
        pub fn skyla_rv_axpy_f32(y: *mut f32, a: f32, x: *const f32, n: usize);
    }

    /// The extension bits of the Linux `riscv_hwprobe` system call (6.4 and later).
    const SYS_RISCV_HWPROBE: usize = 258;
    const KEY_IMA_EXT_0: i64 = 4;
    const IMA_V: u64 = 1 << 2;

    /// Whether the kernel reports V on all CPUs. An older kernel fails the
    /// call, and the kernels then stay off.
    pub fn probe() -> bool {
        let mut pair = [KEY_IMA_EXT_0, 0i64];
        let ret: isize;
        // SAFETY: the call writes one (key, value) pair into `pair` and reads nothing else.
        unsafe {
            core::arch::asm!(
                "ecall",
                inlateout("a0") pair.as_mut_ptr() => ret,
                in("a1") 1usize,
                in("a2") 0usize,
                in("a3") 0usize,
                in("a4") 0usize,
                in("a7") SYS_RISCV_HWPROBE,
                options(nostack),
            );
        }
        ret == 0 && pair[0] == KEY_IMA_EXT_0 && pair[1] as u64 & IMA_V != 0
    }
}

/// The kernels on other CPUs. [`available`] is false there, so nothing
/// calls them.
#[cfg(not(target_arch = "riscv64"))]
mod rvv {
    pub fn probe() -> bool {
        false
    }

    pub unsafe fn skyla_rv_quantize_q8(_: *const f32, _: usize, _: *mut i8, _: *mut f32, _: *mut i32) {
        unreachable!()
    }

    pub unsafe fn skyla_rv_dot_q8_0(_: *const u8, _: *const i8, _: *const f32, _: usize) -> f32 {
        unreachable!()
    }

    pub unsafe fn skyla_rv_dot_q4k(_: *const u8, _: *const i8, _: *const f32) -> f32 {
        unreachable!()
    }

    pub unsafe fn skyla_rv_dot_q6k(_: *const u8, _: *const i8, _: *const f32) -> f32 {
        unreachable!()
    }

    pub unsafe fn skyla_rv_dot_f32(_: *const f32, _: *const f32, _: usize) -> f32 {
        unreachable!()
    }

    pub unsafe fn skyla_rv_axpy_f32(_: *mut f32, _: f32, _: *const f32, _: usize) {
        unreachable!()
    }
}

/// Whether this CPU can run the kernels.
pub fn available() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(rvv::probe)
}

/// The dot product of two f32 vectors of the same length.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    if !available() {
        return a.iter().zip(b).map(|(a, b)| a * b).sum();
    }
    // SAFETY: the CPU has V and both slices have a.len() values.
    unsafe { rvv::skyla_rv_dot_f32(a.as_ptr(), b.as_ptr(), a.len()) }
}

/// y += a * x for f32 vectors of the same length.
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    assert_eq!(y.len(), x.len());
    if !available() {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
        return;
    }
    // SAFETY: the CPU has V and both slices have y.len() values.
    unsafe { rvv::skyla_rv_axpy_f32(y.as_mut_ptr(), a, x.as_ptr(), y.len()) }
}

/// Values in one block of a [`Q8`] vector.
const BLOCK: usize = 32;

/// A vector quantized to int8 in blocks of 32 values. Each block has an f32
/// scale and the sum of its int8 values.
pub struct Q8 {
    qs: Vec<i8>,
    d: Vec<f32>,
    sums: Vec<i32>,
}

impl Q8 {
    /// Quantizes `x`, or returns `None` when this CPU has no kernels or the
    /// length is not a multiple of 32.
    pub fn quantize(x: &[f32]) -> Option<Self> {
        if !available() || !x.len().is_multiple_of(BLOCK) {
            return None;
        }
        let blocks = x.len() / BLOCK;
        let mut q = Self {
            qs: vec![0; x.len()],
            d: vec![0.0; blocks],
            sums: vec![0; blocks],
        };
        // SAFETY: the CPU has V; x has 32 values for each block, and each output holds `blocks` blocks.
        unsafe {
            rvv::skyla_rv_quantize_q8(
                x.as_ptr(),
                blocks,
                q.qs.as_mut_ptr(),
                q.d.as_mut_ptr(),
                q.sums.as_mut_ptr(),
            )
        };
        Some(q)
    }

    pub fn len(&self) -> usize {
        self.qs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.qs.is_empty()
    }

    /// The dot product of one quantized row with this vector, or `None` for a
    /// format with no kernel.
    pub fn dot(&self, dtype: DType, row: &[u8]) -> Option<f32> {
        let (block, bytes) = dtype.block().ok()?;
        assert_eq!(row.len() % bytes, 0);
        assert_eq!(row.len() / bytes * block, self.len());
        match dtype {
            DType::Q8_0 => Some(self.dot_q8_0(row)),
            DType::Q4K => Some(
                row.as_chunks()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(i, b)| self.dot_q4k(i, b))
                    .sum(),
            ),
            DType::Q6K => Some(
                row.as_chunks()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(i, b)| self.dot_q6k(i, b))
                    .sum(),
            ),
            _ => None,
        }
    }

    fn dot_q8_0(&self, row: &[u8]) -> f32 {
        let mut sum = 0.0;
        let chunks = row.chunks(34 * Q8_0_CHUNK).zip(self.qs.chunks(BLOCK * Q8_0_CHUNK));
        for ((r, xq), xd) in chunks.zip(self.d.chunks(Q8_0_CHUNK)) {
            let mut scales = [0.0f32; Q8_0_CHUNK];
            let blocks = r.as_chunks::<34>().0;
            for ((s, b), xd) in scales.iter_mut().zip(blocks).zip(xd) {
                *s = f16(b) * xd;
            }
            // SAFETY: the CPU has V; xq has 32 values and `scales` one value for each block.
            sum += unsafe { rvv::skyla_rv_dot_q8_0(r.as_ptr(), xq.as_ptr(), scales.as_ptr(), blocks.len()) };
        }
        sum
    }

    /// Super-block `i` of a Q4_K row. The kernel adds the scaled integer dot
    /// products; the block minimums need only the block sums.
    fn dot_q4k(&self, i: usize, b: &[u8; 144]) -> f32 {
        let (d, dmin) = (f16(&b[0..]), f16(&b[2..]));
        let mut scales = [0.0f32; 8];
        let mut mins = 0.0f32;
        for (j, s) in scales.iter_mut().enumerate() {
            let (sc, m) = q4k_scale_min(j, &b[4..16]);
            let xd = self.d[8 * i + j];
            *s = d * sc as f32 * xd;
            mins += dmin * m as f32 * xd * self.sums[8 * i + j] as f32;
        }
        let xq = &self.qs[256 * i..];
        // SAFETY: the CPU has V; the block has 128 bytes of qs at 16 and xq has 256 values from here.
        unsafe { rvv::skyla_rv_dot_q4k(b[16..].as_ptr(), xq.as_ptr(), scales.as_ptr()) - mins }
    }

    /// Super-block `i` of a Q6_K row. Scale s covers the values 16 s to
    /// 16 s + 15, so it uses the vector scale of block s / 2.
    fn dot_q6k(&self, i: usize, b: &[u8; 210]) -> f32 {
        let d = f16(&b[208..]);
        let scales: [f32; 16] = std::array::from_fn(|s| d * (b[192 + s] as i8) as f32 * self.d[8 * i + s / 2]);
        let xq = &self.qs[256 * i..];
        // SAFETY: the CPU has V; the block has 210 bytes and xq has 256 values from here.
        unsafe { rvv::skyla_rv_dot_q6k(b.as_ptr(), xq.as_ptr(), scales.as_ptr()) }
    }
}

fn f16(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Q8_0 blocks for each kernel call, so that their scales fit on the stack.
const Q8_0_CHUNK: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;
    use skyla_gguf::dequantize;

    /// A small xorshift generator, so the tests need no crate.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next() as u8).collect()
        }

        fn floats(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).collect()
        }
    }

    fn skip() -> bool {
        if !available() {
            eprintln!("skipped: this CPU has no RVV 1.0");
        }
        !available()
    }

    /// Random blocks with a sane f16 scale at each `scale` offset.
    fn row(rng: &mut Rng, bytes: usize, blocks: usize, scales: &[usize]) -> Vec<u8> {
        let mut r = rng.bytes(bytes * blocks);
        for b in r.chunks_mut(bytes) {
            for &s in scales {
                let h = 0x2000 + (rng.next() % 0x1000) as u16;
                b[s..s + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        r
    }

    /// The kernel against the dequantized row times the dequantized vector.
    /// Both use the same int8 vector, so only float rounding differs.
    fn check(dtype: DType, bytes: usize, values: usize, scales: &[usize]) {
        if skip() {
            return;
        }
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for blocks in [1, 3, 10, 70] {
            let r = row(&mut rng, bytes, blocks, scales);
            let x = rng.floats(values * blocks);
            let q = Q8::quantize(&x).unwrap();
            let mut w = vec![0.0f32; values * blocks];
            dequantize(dtype, &r, &mut w).unwrap();
            let xs = q.qs.iter().enumerate().map(|(i, &v)| v as f32 * q.d[i / BLOCK]);
            let want: f32 = w.iter().zip(xs.clone()).map(|(a, b)| a * b).sum();
            let size: f32 = w.iter().zip(xs).map(|(a, b)| (a * b).abs()).sum();
            let got = q.dot(dtype, &r).unwrap();
            assert!(
                (got - want).abs() <= 1e-5 * size,
                "{dtype:?} x{blocks}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn q8_0() {
        check(DType::Q8_0, 34, 32, &[0]);
    }

    #[test]
    fn q4k() {
        check(DType::Q4K, 144, 256, &[0, 2]);
    }

    #[test]
    fn q6k() {
        check(DType::Q6K, 210, 256, &[208]);
    }

    #[test]
    fn quantize() {
        if skip() {
            return;
        }
        let mut rng = Rng(7);
        let mut x = rng.floats(32 * 9);
        x[64..96].fill(0.0);
        let q = Q8::quantize(&x).unwrap();
        for (b, xb) in x.chunks(BLOCK).enumerate() {
            let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert_eq!(q.d[b], amax / 127.0);
            let qb = &q.qs[b * BLOCK..][..BLOCK];
            assert_eq!(q.sums[b], qb.iter().map(|&v| v as i32).sum::<i32>());
            for (&v, &xv) in qb.iter().zip(xb) {
                let want = if amax == 0.0 { 0.0 } else { xv * (127.0 / amax) };
                assert!((v as f32 - want).abs() <= 0.5 + 1e-4, "block {b}: {v} for {want}");
            }
        }
    }

    #[test]
    fn f32_ops() {
        if skip() {
            return;
        }
        let mut rng = Rng(11);
        for n in [0, 1, 7, 33, 100, 1000] {
            let (a, b) = (rng.floats(n), rng.floats(n));
            let want: f32 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
            let got = dot_f32(&a, &b);
            assert!((got - want).abs() <= 1e-4, "dot n={n}: got {got}, want {want}");

            let mut y = a.clone();
            axpy(&mut y, 0.75, &b);
            for ((y, a), b) in y.iter().zip(&a).zip(&b) {
                assert_eq!(*y, 0.75f32.mul_add(*b, *a), "axpy n={n}");
            }
        }
    }
}
