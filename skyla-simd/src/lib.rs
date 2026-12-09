//! SIMD kernels for the CPU path.
//!
//! The kernels are assembly in `asm/`: RVV 1.0 on 64-bit RISC-V (only the
//! V extension), AVX2 with FMA on x86-64, and NEON with SDOT on 64-bit ARM
//! outside Apple. A matrix-vector product first
//! quantizes the vector to int8 ([`Q8`]), then multiplies each weight row
//! with it in integers, as llama.cpp does. Rust unpacks the f16 and 6-bit block scales, and the
//! assembly does the vector work. On other CPUs, [`Q8::quantize`] returns
//! `None` and the f32 functions use plain Rust.

use skyla_gguf::{q4k_scales_mins, DType};

/// The functions of one kernel set. Each backend module exports them under
/// these names, with the C or System V calling convention of its assembly.
#[cfg_attr(
    not(any(
        target_arch = "riscv64",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(target_vendor = "apple"))
    )),
    allow(unused_macros)
)]
macro_rules! kernels {
    ($abi:literal, $prefix:ident) => {
        extern $abi {
            #[link_name = concat!(stringify!($prefix), "quantize_q8")]
            pub fn quantize_q8(x: *const f32, blocks: usize, qs: *mut i8, d: *mut f32, sums: *mut i32);
            #[link_name = concat!(stringify!($prefix), "dot_q8_0")]
            pub fn dot_q8_0(row: *const u8, xq: *const i8, scales: *const f32, blocks: usize) -> f32;
            #[link_name = concat!(stringify!($prefix), "dot_q4k")]
            pub fn dot_q4k(qs: *const u8, xq: *const i8, scales: *const f32) -> f32;
            #[link_name = concat!(stringify!($prefix), "dot_q6k")]
            pub fn dot_q6k(block: *const u8, xq: *const i8, scales: *const f32) -> f32;
            #[link_name = concat!(stringify!($prefix), "dot_f32")]
            pub fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32;
            #[link_name = concat!(stringify!($prefix), "axpy_f32")]
            pub fn axpy_f32(y: *mut f32, a: f32, x: *const f32, n: usize);
            #[link_name = concat!(stringify!($prefix), "dot_q8_0_many")]
            pub fn dot_q8_0_many(
                row: *const u8,
                xq: *const i8,
                stride: usize,
                tokens: usize,
                wd: *const f32,
                xd: *const f32,
                blocks: usize,
                out: *mut f32,
            );
            #[link_name = concat!(stringify!($prefix), "dot_q4k_many")]
            pub fn dot_q4k_many(
                qs: *const u8,
                xq: *const i8,
                stride: usize,
                tokens: usize,
                ws: *const f32,
                xd: *const f32,
                out: *mut f32,
            );
            #[link_name = concat!(stringify!($prefix), "dot_q6k_many")]
            pub fn dot_q6k_many(
                block: *const u8,
                xq: *const i8,
                stride: usize,
                tokens: usize,
                ws: *const f32,
                xd: *const f32,
                out: *mut f32,
            );
        }
    };
}

/// RVV 1.0 on 64-bit RISC-V Linux.
#[cfg(target_arch = "riscv64")]
mod arch {
    core::arch::global_asm!(include_str!("../asm/riscv/quantize_q8.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_q8_0.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_q4k.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_q6k.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_f32.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/axpy_f32.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_q8_0_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_q4k_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/riscv/dot_q6k_many.S"), options(raw));

    kernels!("C", skyla_rv_);

    pub const Q8_0X4: bool = false;

    pub unsafe fn dot_q8_0x4(_: *const u8, _: *const i8, _: *const f32, _: usize, _: *mut f32) {
        unreachable!()
    }

    pub unsafe fn gemm_q8_0x4(_: *const u8, _: *const i8, _: usize, _: usize, _: *const f32, _: usize, _: *mut f32) {
        unreachable!()
    }

    pub const NAME: &str = "RISC-V vector kernels";
    /// Whether the Q8_0 kernels read the f16 row scales themselves.
    pub const Q8_0_ROW_SCALES: bool = false;
    /// Scratch values for each vector in the many-token kernels: out[t] only.
    pub const OUT_LANES: usize = 1;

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

/// AVX2 and FMA on x86-64. The assembly uses the System V calling
/// convention on every OS, so it needs no Windows variant.
#[cfg(target_arch = "x86_64")]
mod arch {
    core::arch::global_asm!(include_str!("../asm/x86/quantize_q8.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_q8_0.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_q4k.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_q6k.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_f32.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/axpy_f32.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_q8_0_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_q4k_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/x86/dot_q6k_many.S"), options(raw));

    kernels!("sysv64", skyla_x86_);

    pub const Q8_0X4: bool = false;

    pub unsafe fn dot_q8_0x4(_: *const u8, _: *const i8, _: *const f32, _: usize, _: *mut f32) {
        unreachable!()
    }

    pub unsafe fn gemm_q8_0x4(_: *const u8, _: *const i8, _: usize, _: usize, _: *const f32, _: usize, _: *mut f32) {
        unreachable!()
    }

    pub const NAME: &str = "AVX2 kernels";
    pub const Q8_0_ROW_SCALES: bool = false;
    /// Scratch values for each vector in the many-token kernels: an 8-lane
    /// accumulator, whose sum the kernel leaves in the first lane.
    pub const OUT_LANES: usize = 8;

    pub fn probe() -> bool {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
}

/// NEON with the dot-product extension (SDOT) on 64-bit ARM, as on Android
/// phones. Apple CPUs keep the portable code, because the CPU reference
/// that checks the Metal kernels must stay exact there.
#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
mod arch {
    core::arch::global_asm!(include_str!("../asm/aarch64/quantize_q8.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q8_0.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q4k.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q6k.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_f32.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/axpy_f32.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q8_0_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q4k_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q6k_many.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/dot_q8_0x4.S"), options(raw));
    core::arch::global_asm!(include_str!("../asm/aarch64/gemm_q8_0x4.S"), options(raw));

    kernels!("C", skyla_a64_);

    extern "C" {
        #[link_name = "skyla_a64_dot_q8_0x4"]
        pub fn dot_q8_0x4(group: *const u8, xq: *const i8, xd: *const f32, blocks: usize, out: *mut f32);
        #[link_name = "skyla_a64_gemm_q8_0x4"]
        pub fn gemm_q8_0x4(
            group: *const u8,
            xq: *const i8,
            stride: usize,
            tokens: usize,
            xd: *const f32,
            blocks: usize,
            out: *mut f32,
        );
    }

    /// Whether the Q8_0x4 kernels for four interleaved rows exist.
    pub const Q8_0X4: bool = true;

    pub const NAME: &str = "NEON dot-product kernels";
    /// The Q8_0 kernels convert the f16 row scales themselves and take the
    /// vector scales, so a row is one call.
    pub const Q8_0_ROW_SCALES: bool = true;
    /// Scratch values for each vector in the many-token kernels: two 4-lane
    /// accumulators, whose sum the kernel leaves in the first lane.
    pub const OUT_LANES: usize = 8;

    pub fn probe() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
}

/// Other CPUs have no kernels. [`available`] is false there, so nothing
/// calls these.
#[cfg(not(any(
    target_arch = "riscv64",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(target_vendor = "apple"))
)))]
#[allow(clippy::too_many_arguments)]
mod arch {

    pub const Q8_0X4: bool = false;

    pub unsafe fn dot_q8_0x4(_: *const u8, _: *const i8, _: *const f32, _: usize, _: *mut f32) {
        unreachable!()
    }

    pub unsafe fn gemm_q8_0x4(_: *const u8, _: *const i8, _: usize, _: usize, _: *const f32, _: usize, _: *mut f32) {
        unreachable!()
    }

    pub const NAME: &str = "";
    pub const Q8_0_ROW_SCALES: bool = false;
    pub const OUT_LANES: usize = 1;

    pub fn probe() -> bool {
        false
    }

    pub unsafe fn quantize_q8(_: *const f32, _: usize, _: *mut i8, _: *mut f32, _: *mut i32) {
        unreachable!()
    }

    pub unsafe fn dot_q8_0(_: *const u8, _: *const i8, _: *const f32, _: usize) -> f32 {
        unreachable!()
    }

    pub unsafe fn dot_q4k(_: *const u8, _: *const i8, _: *const f32) -> f32 {
        unreachable!()
    }

    pub unsafe fn dot_q6k(_: *const u8, _: *const i8, _: *const f32) -> f32 {
        unreachable!()
    }

    pub unsafe fn dot_f32(_: *const f32, _: *const f32, _: usize) -> f32 {
        unreachable!()
    }

    pub unsafe fn axpy_f32(_: *mut f32, _: f32, _: *const f32, _: usize) {
        unreachable!()
    }

    pub unsafe fn dot_q8_0_many(
        _: *const u8,
        _: *const i8,
        _: usize,
        _: usize,
        _: *const f32,
        _: *const f32,
        _: usize,
        _: *mut f32,
    ) {
        unreachable!()
    }

    pub unsafe fn dot_q4k_many(
        _: *const u8,
        _: *const i8,
        _: usize,
        _: usize,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
    ) {
        unreachable!()
    }

    pub unsafe fn dot_q6k_many(
        _: *const u8,
        _: *const i8,
        _: usize,
        _: usize,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
    ) {
        unreachable!()
    }
}

/// Set this variable to turn the kernels off and run the portable code, for
/// example to measure what the kernels gain.
pub const NO_SIMD_ENV: &str = "SKYLA_NO_SIMD";

/// Whether this CPU can run the kernels.
pub fn available() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os(NO_SIMD_ENV).is_none() && arch::probe())
}

/// The name of the kernel set that this CPU runs, if any.
pub fn kernels() -> Option<&'static str> {
    available().then_some(arch::NAME)
}

/// The dot product of two f32 vectors of the same length.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    if !available() {
        return a.iter().zip(b).map(|(a, b)| a * b).sum();
    }
    // SAFETY: the CPU has V and both slices have a.len() values.
    unsafe { arch::dot_f32(a.as_ptr(), b.as_ptr(), a.len()) }
}

/// y += a * x for f32 vectors of the same length.
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    assert_eq!(y.len(), x.len());
    if !available() {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
        return;
    }
    // SAFETY: the CPU has V and both slices have y.len() values.
    unsafe { arch::axpy_f32(y.as_mut_ptr(), a, x.as_ptr(), y.len()) }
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
            arch::quantize_q8(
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
        if arch::Q8_0_ROW_SCALES {
            let blocks = row.len() / 34;
            // SAFETY: the CPU has the kernels; the row has `blocks` blocks, and
            // qs and d hold the vector for them.
            return unsafe { arch::dot_q8_0(row.as_ptr(), self.qs.as_ptr(), self.d.as_ptr(), blocks) };
        }
        let mut sum = 0.0;
        let chunks = row.chunks(34 * Q8_0_CHUNK).zip(self.qs.chunks(BLOCK * Q8_0_CHUNK));
        for ((r, xq), xd) in chunks.zip(self.d.chunks(Q8_0_CHUNK)) {
            let mut scales = [0.0f32; Q8_0_CHUNK];
            let blocks = r.as_chunks::<34>().0;
            for ((s, b), xd) in scales.iter_mut().zip(blocks).zip(xd) {
                *s = f16(b) * xd;
            }
            // SAFETY: the CPU has V; xq has 32 values and `scales` one value for each block.
            sum += unsafe { arch::dot_q8_0(r.as_ptr(), xq.as_ptr(), scales.as_ptr(), blocks.len()) };
        }
        sum
    }

    /// Super-block `i` of a Q4_K row. The kernel adds the scaled integer dot
    /// products; the block minimums need only the block sums.
    fn dot_q4k(&self, i: usize, b: &[u8; 144]) -> f32 {
        let (d, dmin) = (f16(&b[0..]), f16(&b[2..]));
        let (sc, mn) = q4k_scales_mins(b[4..16].try_into().expect("12 scale bytes"));
        let xd = &self.d[8 * i..8 * i + 8];
        let sums = &self.sums[8 * i..8 * i + 8];
        let scales: [f32; 8] = std::array::from_fn(|j| d * sc[j] as f32 * xd[j]);
        let mut mins = 0.0f32;
        for j in 0..8 {
            mins += dmin * mn[j] as f32 * xd[j] * sums[j] as f32;
        }
        let xq = &self.qs[256 * i..];
        // SAFETY: the CPU has V; the block has 128 bytes of qs at 16 and xq has 256 values from here.
        unsafe { arch::dot_q4k(b[16..].as_ptr(), xq.as_ptr(), scales.as_ptr()) - mins }
    }

    /// Super-block `i` of a Q6_K row. Scale s covers the values 16 s to
    /// 16 s + 15, so it uses the vector scale of block s / 2.
    fn dot_q6k(&self, i: usize, b: &[u8; 210]) -> f32 {
        let d = f16(&b[208..]);
        let scales: [f32; 16] = std::array::from_fn(|s| d * (b[192 + s] as i8) as f32 * self.d[8 * i + s / 2]);
        let xq = &self.qs[256 * i..];
        // SAFETY: the CPU has V; the block has 210 bytes and xq has 256 values from here.
        unsafe { arch::dot_q6k(b.as_ptr(), xq.as_ptr(), scales.as_ptr()) }
    }
}

/// Several vectors of the same length, quantized as [`Q8`] and stored one
/// after the other. The many-token kernels multiply a weight row with all of
/// them: they decode each block of the row once.
pub struct Q8Rows {
    q: Q8,
    n: usize,
}

impl Q8Rows {
    /// Quantizes the rows of `xs`, with `n` values in each, or returns `None`
    /// when this CPU has no kernels or n is not a multiple of 32.
    pub fn quantize(xs: &[f32], n: usize) -> Option<Self> {
        if !n.is_multiple_of(BLOCK) || !xs.len().is_multiple_of(n) {
            return None;
        }
        Some(Self {
            q: Q8::quantize(xs)?,
            n,
        })
    }

    pub fn rows(&self) -> usize {
        self.q.len() / self.n
    }

    /// out[t] = the dot product of one quantized row with vector t. The
    /// values are the same as [`Q8::dot`] on each vector. Returns false for a
    /// format with no kernel.
    pub fn dot(&self, dtype: DType, row: &[u8], out: &mut [f32]) -> bool {
        let Ok((block, bytes)) = dtype.block() else {
            return false;
        };
        assert_eq!(row.len() % bytes, 0);
        assert_eq!(row.len() / bytes * block, self.n);
        assert_eq!(out.len(), self.rows());
        let mut tmp = vec![0.0f32; out.len() * arch::OUT_LANES];
        out.fill(0.0);
        match dtype {
            DType::Q8_0 => self.dot_q8_0(row, &mut tmp, out),
            DType::Q4K => {
                for (i, b) in row.as_chunks().0.iter().enumerate() {
                    self.dot_q4k(i, b, &mut tmp, out);
                }
            }
            DType::Q6K => {
                for (i, b) in row.as_chunks().0.iter().enumerate() {
                    self.dot_q6k(i, b, &mut tmp, out);
                }
            }
            _ => return false,
        }
        true
    }

    fn dot_q8_0(&self, row: &[u8], tmp: &mut [f32], out: &mut [f32]) {
        if arch::Q8_0_ROW_SCALES {
            // SAFETY: the CPU has the kernels; each of the rows() vectors has the
            // values and scales of all the row blocks, and tmp has OUT_LANES
            // values for each vector.
            unsafe {
                arch::dot_q8_0_many(
                    row.as_ptr(),
                    self.q.qs.as_ptr(),
                    self.n,
                    out.len(),
                    std::ptr::null(),
                    self.q.d.as_ptr(),
                    row.len() / 34,
                    tmp.as_mut_ptr(),
                )
            };
            out.iter_mut()
                .zip(tmp.iter().step_by(arch::OUT_LANES))
                .for_each(|(o, t)| *o += t);
            return;
        }
        for (c, r) in row.chunks(34 * Q8_0_CHUNK).enumerate() {
            let mut wd = [0.0f32; Q8_0_CHUNK];
            let blocks = r.as_chunks::<34>().0;
            for (w, b) in wd.iter_mut().zip(blocks) {
                *w = f16(b);
            }
            tmp.fill(0.0);
            let first = c * Q8_0_CHUNK;
            // SAFETY: the CPU has V; each of the rows() vectors has n values from
            // block `first` on, and tmp has OUT_LANES values for each vector.
            unsafe {
                arch::dot_q8_0_many(
                    r.as_ptr(),
                    self.q.qs[first * BLOCK..].as_ptr(),
                    self.n,
                    out.len(),
                    wd.as_ptr(),
                    self.q.d[first..].as_ptr(),
                    blocks.len(),
                    tmp.as_mut_ptr(),
                )
            };
            out.iter_mut()
                .zip(tmp.iter().step_by(arch::OUT_LANES))
                .for_each(|(o, t)| *o += t);
        }
    }

    fn dot_q4k(&self, i: usize, b: &[u8; 144], tmp: &mut [f32], out: &mut [f32]) {
        let (d, dmin) = (f16(&b[0..]), f16(&b[2..]));
        let (sc, mn) = q4k_scales_mins(b[4..16].try_into().expect("12 scale bytes"));
        let ws: [f32; 8] = std::array::from_fn(|j| d * sc[j] as f32);
        let wm: [f32; 8] = std::array::from_fn(|j| dmin * mn[j] as f32);
        tmp.fill(0.0);
        // SAFETY: the CPU has V; the block has 128 bytes of qs at 16, each vector
        // has 256 values from super-block i on, and tmp has OUT_LANES values for each.
        unsafe {
            arch::dot_q4k_many(
                b[16..].as_ptr(),
                self.q.qs[256 * i..].as_ptr(),
                self.n,
                out.len(),
                ws.as_ptr(),
                self.q.d[8 * i..].as_ptr(),
                tmp.as_mut_ptr(),
            )
        };
        let blocks = self.n / BLOCK;
        for (t, (o, v)) in out.iter_mut().zip(tmp.iter().step_by(arch::OUT_LANES)).enumerate() {
            let mut mins = 0.0f32;
            for (j, m) in wm.iter().enumerate() {
                let k = t * blocks + 8 * i + j;
                mins += m * self.q.d[k] * self.q.sums[k] as f32;
            }
            *o += v - mins;
        }
    }

    fn dot_q6k(&self, i: usize, b: &[u8; 210], tmp: &mut [f32], out: &mut [f32]) {
        let d = f16(&b[208..]);
        let ws: [f32; 16] = std::array::from_fn(|s| d * (b[192 + s] as i8) as f32);
        tmp.fill(0.0);
        // SAFETY: the CPU has V; the block has 210 bytes, each vector has 256
        // values from super-block i on, and tmp has OUT_LANES values for each.
        unsafe {
            arch::dot_q6k_many(
                b.as_ptr(),
                self.q.qs[256 * i..].as_ptr(),
                self.n,
                out.len(),
                ws.as_ptr(),
                self.q.d[8 * i..].as_ptr(),
                tmp.as_mut_ptr(),
            )
        };
        out.iter_mut()
            .zip(tmp.iter().step_by(arch::OUT_LANES))
            .for_each(|(o, t)| *o += t);
    }
}

/// Rows in one group of the Q8_0x4 layout.
pub const X4_ROWS: usize = 4;
/// Bytes of one block of a Q8_0x4 group: four f16 scales and 4 x 32 values.
const X4_BLOCK: usize = 8 + 4 * BLOCK;

/// Copies a Q8_0 matrix of `n_out` rows into the Q8_0x4 layout, in which
/// each group of four rows stores, for each block, the four f16 scales and
/// then each 4-byte group of the four rows side by side. One sdot by element
/// then computes four rows at once. Returns None when this CPU has no Q8_0x4
/// kernels or n_out is not a multiple of four.
pub fn pack_q8_0x4(data: &[u8], n_in: usize, n_out: usize) -> Option<Vec<u8>> {
    if !available() || !arch::Q8_0X4 || !n_out.is_multiple_of(X4_ROWS) || !n_in.is_multiple_of(BLOCK) {
        return None;
    }
    let blocks = n_in / BLOCK;
    let row_bytes = blocks * 34;
    assert_eq!(data.len(), row_bytes * n_out);
    let mut out = vec![0u8; data.len()];
    for (g, dst) in out.chunks_mut(blocks * X4_BLOCK).enumerate() {
        let rows = &data[g * X4_ROWS * row_bytes..][..X4_ROWS * row_bytes];
        for (b, d) in dst.chunks_mut(X4_BLOCK).enumerate() {
            for r in 0..X4_ROWS {
                let src = &rows[r * row_bytes + b * 34..][..34];
                d[2 * r..2 * r + 2].copy_from_slice(&src[..2]);
                for k in 0..BLOCK / 4 {
                    d[8 + 16 * k + 4 * r..][..4].copy_from_slice(&src[2 + 4 * k..][..4]);
                }
            }
        }
    }
    Some(out)
}

impl Q8 {
    /// The four rows of one Q8_0x4 group times this vector.
    pub fn dot_q8_0x4(&self, group: &[u8]) -> [f32; X4_ROWS] {
        let blocks = self.d.len();
        assert_eq!(group.len(), blocks * X4_BLOCK);
        let mut out = [0.0f32; X4_ROWS];
        // SAFETY: packing checked the CPU; the group has `blocks` blocks, and qs
        // and d hold the vector for them.
        unsafe {
            arch::dot_q8_0x4(
                group.as_ptr(),
                self.qs.as_ptr(),
                self.d.as_ptr(),
                blocks,
                out.as_mut_ptr(),
            )
        };
        out
    }
}

impl Q8Rows {
    /// The four rows of one Q8_0x4 group times each vector: out[4 t + r] is
    /// row r times vector t. The values are the same as [`Q8::dot_q8_0x4`].
    pub fn dot_q8_0x4(&self, group: &[u8], out: &mut [f32]) {
        let blocks = self.n / BLOCK;
        assert_eq!(group.len(), blocks * X4_BLOCK);
        assert_eq!(out.len(), self.rows() * X4_ROWS);
        // SAFETY: packing checked the CPU; each vector has the values and scales
        // of all the blocks, and out has four values for each vector.
        unsafe {
            arch::gemm_q8_0x4(
                group.as_ptr(),
                self.q.qs.as_ptr(),
                self.n,
                self.rows(),
                self.q.d.as_ptr(),
                blocks,
                out.as_mut_ptr(),
            )
        };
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
            eprintln!("skipped: this CPU has no kernels");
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

    /// The many-token kernels must give exactly the single-token values.
    fn check_many(dtype: DType, bytes: usize, values: usize, scales: &[usize]) {
        if skip() {
            return;
        }
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for (blocks, tokens) in [(1, 1), (3, 5), (10, 2), (70, 7)] {
            let r = row(&mut rng, bytes, blocks, scales);
            let n = values * blocks;
            let xs = rng.floats(n * tokens);
            let many = Q8Rows::quantize(&xs, n).unwrap();
            let mut out = vec![0.0f32; tokens];
            assert!(many.dot(dtype, &r, &mut out));
            for (t, x) in xs.chunks(n).enumerate() {
                let want = Q8::quantize(x).unwrap().dot(dtype, &r).unwrap();
                assert_eq!(out[t], want, "{dtype:?} x{blocks}, token {t} of {tokens}");
            }
        }
    }

    #[test]
    fn q8_0_many() {
        check_many(DType::Q8_0, 34, 32, &[0]);
    }

    #[test]
    fn q4k_many() {
        check_many(DType::Q4K, 144, 256, &[0, 2]);
    }

    #[test]
    fn q6k_many() {
        check_many(DType::Q6K, 210, 256, &[208]);
    }

    #[test]
    fn q8_0x4() {
        if skip() || !arch::Q8_0X4 {
            return;
        }
        let mut rng = Rng(99);
        for (blocks, n_out, tokens) in [(1, 4, 1), (3, 8, 5), (32, 12, 9), (96, 8, 4)] {
            let n_in = 32 * blocks;
            let r = row(&mut rng, 34, blocks * n_out, &[0]);
            let packed = pack_q8_0x4(&r, n_in, n_out).unwrap();
            let xs = rng.floats(n_in * tokens);
            let many = Q8Rows::quantize(&xs, n_in).unwrap();
            let mut out = vec![0.0f32; tokens * 4];
            for (g, group) in packed.chunks(packed.len() / (n_out / 4)).enumerate() {
                many.dot_q8_0x4(group, &mut out);
                for (t, x) in xs.chunks(n_in).enumerate() {
                    let q = Q8::quantize(x).unwrap();
                    let single = q.dot_q8_0x4(group);
                    for k in 0..4 {
                        assert_eq!(out[4 * t + k], single[k], "x{blocks} group {g} token {t} row {k}");
                        let row_bytes = &r[(4 * g + k) * blocks * 34..][..blocks * 34];
                        let want = q.dot(DType::Q8_0, row_bytes).unwrap();
                        let size: f32 = row_bytes.len() as f32;
                        assert!(
                            (single[k] - want).abs() <= 1e-4 * size,
                            "x{blocks}: {} vs {want}",
                            single[k]
                        );
                    }
                }
            }
        }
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
