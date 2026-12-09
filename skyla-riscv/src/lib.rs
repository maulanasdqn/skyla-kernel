//! RISC-V vector kernels for the CPU path.
//!
//! The kernels are RVV 1.0 assembly in `asm/`. They need only the V
//! extension. Rust unpacks the f16 and 6-bit block scales, and the assembly
//! does the vector work. [`dot`] returns `None` on other CPUs, and the caller
//! then uses its portable code.

use skyla_gguf::{q4k_scale_min, DType};

#[cfg(target_arch = "riscv64")]
mod rvv {
    core::arch::global_asm!(include_str!("../asm/dot_q8_0.S"));
    core::arch::global_asm!(include_str!("../asm/dot_q4k.S"));
    core::arch::global_asm!(include_str!("../asm/dot_q6k.S"));

    extern "C" {
        pub fn skyla_rv_dot_q8_0(row: *const u8, x: *const f32, scales: *const f32, blocks: usize) -> f32;
        pub fn skyla_rv_dot_q4k(qs: *const u8, x: *const f32, scales: *const f32, mins: *const f32) -> f32;
        pub fn skyla_rv_dot_q6k(block: *const u8, x: *const f32, scales: *const f32) -> f32;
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

/// The kernels on other CPUs. [`available`] is false there, so `dot` never
/// calls them.
#[cfg(not(target_arch = "riscv64"))]
mod rvv {
    pub fn probe() -> bool {
        false
    }

    pub unsafe fn skyla_rv_dot_q8_0(_: *const u8, _: *const f32, _: *const f32, _: usize) -> f32 {
        unreachable!()
    }

    pub unsafe fn skyla_rv_dot_q4k(_: *const u8, _: *const f32, _: *const f32, _: *const f32) -> f32 {
        unreachable!()
    }

    pub unsafe fn skyla_rv_dot_q6k(_: *const u8, _: *const f32, _: *const f32) -> f32 {
        unreachable!()
    }
}

/// Whether this CPU can run the kernels.
pub fn available() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(rvv::probe)
}

/// The dot product of one quantized row with `x`, or `None` when this CPU
/// or the format has no kernel.
pub fn dot(dtype: DType, row: &[u8], x: &[f32]) -> Option<f32> {
    if !available() {
        return None;
    }
    let (block, bytes) = dtype.block().ok()?;
    assert_eq!(row.len() % bytes, 0);
    assert_eq!(row.len() / bytes * block, x.len());
    match dtype {
        DType::Q8_0 => Some(dot_q8_0(row, x)),
        DType::Q4K => Some(
            row.as_chunks()
                .0
                .iter()
                .zip(x.as_chunks().0)
                .map(|(b, x)| dot_q4k(b, x))
                .sum(),
        ),
        DType::Q6K => Some(
            row.as_chunks()
                .0
                .iter()
                .zip(x.as_chunks().0)
                .map(|(b, x)| dot_q6k(b, x))
                .sum(),
        ),
        _ => None,
    }
}

fn f16(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Q8_0 blocks for each kernel call, so that their scales fit on the stack.
const Q8_0_CHUNK: usize = 64;

fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (r, x) in row.chunks(34 * Q8_0_CHUNK).zip(x.chunks(32 * Q8_0_CHUNK)) {
        let mut scales = [0.0f32; Q8_0_CHUNK];
        let blocks = r.as_chunks::<34>().0;
        for (s, b) in scales.iter_mut().zip(blocks) {
            *s = f16(b);
        }
        // SAFETY: `dot` checked the CPU; x has 32 values and `scales` one value for each block.
        sum += unsafe { rvv::skyla_rv_dot_q8_0(r.as_ptr(), x.as_ptr(), scales.as_ptr(), blocks.len()) };
    }
    sum
}

fn dot_q4k(b: &[u8; 144], x: &[f32; 256]) -> f32 {
    let (d, dmin) = (f16(&b[0..]), f16(&b[2..]));
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    for j in 0..8 {
        let (sc, m) = q4k_scale_min(j, &b[4..16]);
        scales[j] = d * sc as f32;
        mins[j] = dmin * m as f32;
    }
    // SAFETY: `dot` checked the CPU; the block has 128 bytes of qs at 16 and x has 256 values.
    unsafe { rvv::skyla_rv_dot_q4k(b[16..].as_ptr(), x.as_ptr(), scales.as_ptr(), mins.as_ptr()) }
}

fn dot_q6k(b: &[u8; 210], x: &[f32; 256]) -> f32 {
    let d = f16(&b[208..]);
    let scales: [f32; 16] = std::array::from_fn(|i| d * (b[192 + i] as i8) as f32);
    // SAFETY: `dot` checked the CPU; the block has 210 bytes and x has 256 values.
    unsafe { rvv::skyla_rv_dot_q6k(b.as_ptr(), x.as_ptr(), scales.as_ptr()) }
}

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

    fn check(dtype: DType, bytes: usize, values: usize, scales: &[usize]) {
        if !available() {
            eprintln!("skipped: this CPU has no RVV 1.0");
            return;
        }
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for blocks in [1, 3, 10, 70] {
            let r = row(&mut rng, bytes, blocks, scales);
            let x = rng.floats(values * blocks);
            let mut w = vec![0.0f32; values * blocks];
            dequantize(dtype, &r, &mut w).unwrap();
            let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = dot(dtype, &r, &x).unwrap();
            let size: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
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
}
