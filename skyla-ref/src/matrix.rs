use anyhow::{ensure, Result};
use rayon::prelude::*;
use skyla_gguf::{dequantize, DType, Gguf};
use skyla_simd::{Q8Rows, Q8, X4_ROWS};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Groups of four rows in one piece of work.
const GROUPS_PER_PIECE: usize = 4;

/// Runs `f(i)` for i in 0..n on all the threads of the pool, each taking the
/// next index from a shared counter. On a CPU with big and little cores, a
/// slow core then takes fewer pieces, instead of a fixed share that the
/// others wait for.
fn spread(n: usize, f: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    rayon::broadcast(|_| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    });
}

/// A pointer that the pieces of `spread` write through, each to its own part.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The pointer to value i. A method call makes a closure take the whole
    /// Out, which is Sync, and not only its raw pointer.
    fn at(self, i: usize) -> *mut f32 {
        // SAFETY: the caller keeps i inside the buffer.
        unsafe { self.0.add(i) }
    }
}

#[derive(Clone)]
pub struct Matrix<'a> {
    pub dtype: DType,
    pub data: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
    row_bytes: usize,
    /// A copy of a Q8_0 matrix in the Q8_0x4 layout, where the CPU has the
    /// kernels for it, with the offset of this matrix (one expert of a stack).
    packed: Option<(Arc<[u8]>, usize)>,
}

impl<'a> Matrix<'a> {
    pub fn new(g: &'a Gguf, name: &str) -> Result<Self> {
        let t = g.tensor(name)?;
        ensure!(
            matches!(t.dims.len(), 2 | 3),
            "{name} is not a matrix or a stack of experts"
        );
        let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
        let data = g.data(t);
        let row_bytes = t.dtype.row_bytes(n_in)?;
        let packed = match t.dtype == DType::Q8_0 && n_out.is_multiple_of(X4_ROWS) {
            true => skyla_simd::pack_q8_0x4(data, n_in, data.len() / row_bytes).map(|p| (Arc::from(p), 0)),
            false => None,
        };
        Ok(Self {
            dtype: t.dtype,
            data,
            n_in,
            n_out,
            row_bytes,
            packed,
        })
    }

    pub fn expert(&self, e: usize) -> Self {
        let size = self.n_out * self.row_bytes;
        Self {
            data: &self.data[e * size..(e + 1) * size],
            packed: self.packed.as_ref().map(|(p, off)| (p.clone(), off + e * size)),
            ..*self
        }
    }

    /// Rows 4 g to 4 g + 3 in the Q8_0x4 layout.
    fn group<'s>(&'s self, packed: &'s (Arc<[u8]>, usize), g: usize) -> &'s [u8] {
        let size = X4_ROWS * self.row_bytes;
        &packed.0[packed.1 + g * size..][..size]
    }

    fn bytes(&self, r: usize) -> &'a [u8] {
        &self.data[r * self.row_bytes..(r + 1) * self.row_bytes]
    }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        dequantize(self.dtype, self.bytes(r), out).expect("dtype checked at load");
    }

    /// Row `r` times `x`. On a RISC-V CPU with the vector extension, `q8` is
    /// `x` in int8 and the `skyla-simd` kernels multiply in integers. Other
    /// CPUs dequantize the row into `scratch`.
    fn dot(&self, r: usize, x: &[f32], q8: Option<&Q8>, scratch: &mut [f32]) -> f32 {
        if let Some(v) = q8.and_then(|q| q.dot(self.dtype, self.bytes(r))) {
            return v;
        }
        self.row(r, scratch);
        scratch.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    /// y = W x on all cores. The rayon pool keeps its threads between
    /// calls, so a token does not start a thread for each product.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!((x.len(), y.len()), (self.n_in, self.n_out));
        if let Some(packed) = &self.packed {
            let q8 = Q8::quantize(x).expect("packed matrices exist only where the kernels run");
            let groups = self.n_out / X4_ROWS;
            let out = Out(y.as_mut_ptr());
            spread(groups.div_ceil(GROUPS_PER_PIECE), |i| {
                for g in i * GROUPS_PER_PIECE..((i + 1) * GROUPS_PER_PIECE).min(groups) {
                    let v = q8.dot_q8_0x4(self.group(packed, g));
                    // SAFETY: group g writes only rows 4 g to 4 g + 3 of y.
                    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out.at(g * X4_ROWS), X4_ROWS) };
                }
            });
            return;
        }
        let q8 = Q8::quantize(x);
        let q8 = q8.as_ref();
        y.par_iter_mut()
            .enumerate()
            .with_min_len(16)
            .for_each_init(|| vec![0.0f32; self.n_in], |row, (r, yi)| *yi = self.dot(r, x, q8, row));
    }

    /// ys = W xs for each row of xs, with n_in values in each. Each weight
    /// row is multiplied with all of them while it is in the cache, so a
    /// prompt reads the weights once. The results are the same as matvec.
    pub fn matmul(&self, xs: &[f32], ys: &mut [f32]) {
        let t = xs.len() / self.n_in;
        assert_eq!((xs.len(), ys.len()), (t * self.n_in, t * self.n_out));
        if t == 1 {
            return self.matvec(xs, ys);
        }
        if let Some(packed) = &self.packed {
            let q8 = Q8Rows::quantize(xs, self.n_in).expect("packed matrices exist only where the kernels run");
            let mut by_group = vec![0.0f32; t * self.n_out];
            let out = Out(by_group.as_mut_ptr());
            spread(self.n_out / X4_ROWS, |g| {
                // SAFETY: group g writes only its own t * 4 values.
                let part = unsafe { std::slice::from_raw_parts_mut(out.at(g * t * X4_ROWS), t * X4_ROWS) };
                q8.dot_q8_0x4(self.group(packed, g), part);
            });
            for (g, out) in by_group.chunks(t * X4_ROWS).enumerate() {
                for (i, v) in out.chunks(X4_ROWS).enumerate() {
                    ys[i * self.n_out + g * X4_ROWS..][..X4_ROWS].copy_from_slice(v);
                }
            }
            return;
        }
        let int = matches!(self.dtype, DType::Q8_0 | DType::Q4K | DType::Q6K);
        let q8 = Q8Rows::quantize(xs, self.n_in).filter(|_| int);
        let mut by_row = vec![0.0f32; t * self.n_out];
        by_row.par_chunks_mut(t).enumerate().with_min_len(4).for_each_init(
            || vec![0.0f32; self.n_in],
            |w, (r, out)| match &q8 {
                Some(q8) => {
                    q8.dot(self.dtype, self.bytes(r), out);
                }
                None => {
                    self.row(r, w);
                    for (o, x) in out.iter_mut().zip(xs.chunks(self.n_in)) {
                        *o = w.iter().zip(x).map(|(a, b)| a * b).sum();
                    }
                }
            },
        );
        for (r, col) in by_row.chunks(t).enumerate() {
            for (i, &v) in col.iter().enumerate() {
                ys[i * self.n_out + r] = v;
            }
        }
    }
}
