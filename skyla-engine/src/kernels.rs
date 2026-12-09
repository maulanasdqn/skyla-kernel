use crate::arena::{ATTENTION_CHUNK, SMALL_BATCH};
use crate::gpu::{Buffer, Context, Pipeline};
use crate::kv::KvPrecision;
use anyhow::Result;
use skyla_gguf::DType;
use skyla_ref::Config;

/// Set this variable to run prefill without the Metal 4 tensor units.
pub const NO_TENSOR_ENV: &str = "SKYLA_NO_TENSOR";
/// The split size of decode attention. 0 sizes it at run time.
pub const DECODE_CHUNK: u32 = 0;
/// The simdgroups that run-time decode attention spreads its splits over.
pub const DECODE_GROUPS: u32 = 128;
/// Query heads that one simdgroup of the Metal attention kernel takes.
pub const ATTENTION_HEADS: u32 = 4;
pub const Q8_0_TACTIC: (u32, u32) = (4, 2);
pub const KQUANT_TACTIC: (u32, u32) = (8, 1);
/// The most tokens in one verify step of speculative decoding.
pub const VERIFY_TOKENS: usize = 8;
/// Tokens in one tile of the tensor matmul for a verify step. 16 is the
/// smallest tile of the kernel.
const VERIFY_TILE: u32 = 16;
/// Rows and tokens in one tile of the tensor matmul. A step of SMALL_BATCH
/// tokens uses the small token tile, so a short prompt computes fewer
/// unused tokens.
pub const MATMUL_TILE: (u32, u32, u32) = (64, 128, 64);
/// Rows and tokens in one tile of the matmul without tensor units.
pub const SIMD_MATMUL_TILE: (u32, u32, u32) = (128, 64, 64);
pub const MOE_TILE_COLS: u32 = 32;
/// The most experts, and expert slots in one prefill step, that moe_sort holds.
pub const MOE_EXPERTS: usize = 256;
pub const MOE_SLOTS: usize = 4096;
/// Lanes in one simdgroup.
const LANES: u32 = 32;
const EXPERT_LPR: [u32; 3] = [64, 32, 16];

/// How a matvec reads its input vector.
#[derive(Clone, Copy, PartialEq)]
pub enum Input {
    Plain,
    /// RMS norm the input on the fly.
    Norm,
    /// Read silu(gate) * up.
    Silu,
}

pub struct Matvec {
    pipelines: Vec<Pipeline>,
    /// The batched pipelines for a step of SMALL_BATCH tokens.
    small: Vec<Pipeline>,
    /// The tensor matmul pipelines for a verify step of VERIFY_TOKENS tokens.
    verify: Vec<Pipeline>,
    experts: Vec<(u32, Pipeline)>,
    pub rows_per_group: u32,
    /// Tokens in one tile of the batched pipelines and of the small ones.
    cols_per_group: (u32, u32),
}

pub struct Kernels {
    decode: [Matvec; 3],
    batch: [Matvec; 3],
    pub rmsnorm: Pipeline,
    pub qkv: Pipeline,
    pub attention: Pipeline,
    /// The attention kernel for one token. It sizes its key splits
    /// at run time, and the merge gets chunk 0 to do the same.
    pub decode_attention: Pipeline,
    pub merge: Pipeline,
    pub prefill: Option<Prefill>,
    pub silu: Pipeline,
    pub take_last: Pipeline,
    pub logits: Pipeline,
    pub route: Pipeline,
    pub combine: Pipeline,
    pub sort: Pipeline,
    pub to_half: Pipeline,
    pub ssm_conv: Option<Pipeline>,
    pub deltanet: Option<Pipeline>,
    pub ssm_norm: Option<Pipeline>,
}

struct Kind {
    name: &'static str,
    /// The kernel reads the weights through two bindings of one buffer.
    dual_view: bool,
    matmul_type: Option<u32>,
    tactic: (u32, u32),
    folds: bool,
    /// Rows, tokens, and small-step tokens in one matmul tile.
    tile: (u32, u32, u32),
}

fn matvec(ctx: &Context, kind: Kind, weights: &[Buffer], a: &Buffer) -> Result<Matvec> {
    let (waves, rows) = kind.tactic;
    // The folding kernels also read the norm weights in weights[0].
    let folds = kind.folds;
    let (tile_rows, tile_cols, small_cols) = kind.tile;
    let build = |accum: u32, moe: u32, lpr: u32, input: Input, cols: u32| -> Result<Pipeline> {
        let mut spec = match kind.matmul_type {
            Some(ty) => vec![ty, accum, moe, 1, cols],
            None => vec![waves, accum, rows, moe, lpr],
        };
        if folds {
            spec.push(input as u32);
        }
        let p = ctx.create_pipeline_sets(kind.name, &spec, weights.len() as u32)?;
        for (i, w) in weights.iter().enumerate() {
            let mut bufs = vec![w];
            if kind.dual_view {
                bufs.push(w);
            }
            bufs.extend([a, a, a]);
            if folds {
                bufs.push(&weights[0]);
            }
            p.bind_set_buffers(i, &bufs);
        }
        Ok(p)
    };
    let plain = |cols: u32| -> Result<Vec<Pipeline>> {
        Ok(vec![
            build(0, 0, LANES, Input::Plain, cols)?,
            build(1, 0, LANES, Input::Plain, cols)?,
        ])
    };
    let mut pipelines = plain(tile_cols)?;
    if folds {
        pipelines.push(build(0, 0, LANES, Input::Norm, 0)?);
        pipelines.push(build(1, 0, LANES, Input::Silu, 0)?);
    }
    let small = match kind.matmul_type.is_some() && small_cols != tile_cols {
        true => plain(small_cols)?,
        false => Vec::new(),
    };
    let verify = match kind.matmul_type.is_some() && kind.name == "matmul" {
        true => plain(VERIFY_TILE)?,
        false => Vec::new(),
    };
    let mut experts = Vec::new();
    match kind.matmul_type {
        Some(_) => experts.push((0, build(0, 1, 0, Input::Plain, 0)?)),
        None => {
            for lpr in EXPERT_LPR.into_iter().filter(|&l| l <= LANES) {
                experts.push((lpr, build(0, 1, lpr, Input::Plain, 0)?));
            }
        }
    }
    Ok(Matvec {
        pipelines,
        small,
        verify,
        experts,
        rows_per_group: match kind.matmul_type {
            Some(_) => tile_rows,
            None => waves * rows,
        },
        cols_per_group: match small_cols != tile_cols {
            true => (tile_cols, small_cols),
            false => (tile_cols, tile_cols),
        },
    })
}

/// Whether prefill can use the Metal 4 tensor units.
fn has_tensor_units(ctx: &Context) -> bool {
    std::env::var_os(NO_TENSOR_ENV).is_none() && ctx.has_tensor_units()
}

/// The prefill attention kernel for this model, with its query rows and key
/// chunk. None means prefill uses the split attention kernel.
pub fn prefill_shape(ctx: &Context, c: &Config) -> Option<(&'static str, u32, u32)> {
    let n_rep = (c.n_head / c.n_head_kv) as u32;
    let head_dim = c.head_dim as u32;
    match head_dim {
        _ if !matches!(n_rep, 1 | 2 | 4 | 8) => None,
        128 | 256 if has_tensor_units(ctx) => Some(("attention_tensor", 8192 / head_dim, 512)),
        128 if n_rep <= 4 && ctx.has_prefill_attention() => Some(("attention_prefill", 32, 256)),
        _ => None,
    }
}

/// The batched attention kernel for prefill. One threadgroup takes `rows`
/// query rows over `chunk` keys.
pub struct Prefill {
    pub pipeline: Pipeline,
    pub rows: u32,
    pub chunk: u32,
}

impl Kernels {
    pub fn new(
        ctx: &Context,
        weights: &[Buffer],
        a: &Buffer,
        kv: &Buffer,
        c: &Config,
        precision: KvPrecision,
    ) -> Result<Self> {
        let n_rep = (c.n_head / c.n_head_kv) as u32;
        let (head_dim, gated) = (c.head_dim as u32, c.attn_gate as u32);
        let q_head = head_dim * (1 + gated);
        let (k8, v8) = (precision.keys_q8() as u32, precision.values_q8() as u32);
        let build = |name: &'static str, bufs: &[&Buffer], spec: &[u32]| -> Result<Pipeline> {
            let p = ctx.create_pipeline(name, spec)?;
            p.bind_buffers(bufs);
            Ok(p)
        };
        let tensor = has_tensor_units(ctx);
        let (matmul, tile) = match tensor {
            true => ("matmul", MATMUL_TILE),
            false => ("matmul_simd", SIMD_MATMUL_TILE),
        };
        let kind = |name, dual_view, matmul_type, tactic| Kind {
            name,
            dual_view,
            matmul_type,
            tactic,
            folds: false,
            tile,
        };
        let decode = |name, dual_view, tactic, folds| {
            matvec(
                ctx,
                Kind {
                    folds,
                    ..kind(name, dual_view, None, tactic)
                },
                weights,
                a,
            )
        };
        let w0 = &weights[0];
        let mm = (0, 0);
        Ok(Self {
            decode: [
                decode("matvec_q8_0", true, Q8_0_TACTIC, true)?,
                decode("matvec_q4k", false, KQUANT_TACTIC, false)?,
                decode("matvec_q6k", true, KQUANT_TACTIC, false)?,
            ],
            batch: [
                matvec(ctx, kind(matmul, true, Some(0), mm), weights, a)?,
                matvec(ctx, kind(matmul, true, Some(1), mm), weights, a)?,
                matvec(ctx, kind(matmul, true, Some(2), mm), weights, a)?,
            ],
            rmsnorm: build("rmsnorm", &[w0, a, a], &[])?,
            qkv: build(
                "qkv_prep",
                &[w0, a, a, kv, kv],
                &[k8, v8, head_dim, c.n_rot as u32, gated],
            )?,
            attention: build(
                "attention",
                &[a, a, kv, kv, kv],
                &[n_rep, ATTENTION_CHUNK, k8, v8, head_dim, q_head],
            )?,
            decode_attention: build(
                "attention",
                &[a, a, kv, kv, kv],
                &[n_rep, DECODE_CHUNK, k8, v8, head_dim, q_head],
            )?,
            merge: build("attention_merge", &[a, a], &[head_dim, gated])?,
            prefill: prefill_shape(ctx, c)
                .map(|(name, rows, chunk)| {
                    let spec = [n_rep, k8, v8, gated, chunk, head_dim];
                    let pipeline = build(name, &[a, a, kv, kv, kv], &spec)?;
                    Ok::<_, anyhow::Error>(Prefill { pipeline, rows, chunk })
                })
                .transpose()?,
            silu: build("silu_mul", &[a, a], &[])?,
            take_last: build("take_last", &[a, a], &[])?,
            logits: build("moe_logits", &[w0, a, a], &[])?,
            route: build("moe_route", &[a, a], &[])?,
            combine: build("moe_combine", &[a], &[])?,
            sort: build("moe_sort", &[a], &[])?,
            to_half: build("to_half", &[a, a, a], &[])?,
            ssm_conv: c
                .ssm
                .as_ref()
                .map(|s| build("ssm_conv", &[w0, a, a], &[s.conv as u32]))
                .transpose()?,
            deltanet: c
                .ssm
                .as_ref()
                .map(|_| build("deltanet", &[w0, a, a], &[]))
                .transpose()?,
            ssm_norm: c
                .ssm
                .as_ref()
                .map(|_| build("ssm_norm", &[w0, a, a], &[]))
                .transpose()?,
        })
    }

    pub fn matvec(&self, dtype: DType, batched: bool) -> &Matvec {
        let set = if batched { &self.batch } else { &self.decode };
        match dtype {
            DType::Q4K => &set[1],
            DType::Q6K => &set[2],
            _ => &set[0],
        }
    }
}

impl Matvec {
    pub fn pipeline(&self, accum: bool) -> &Pipeline {
        &self.pipelines[accum as usize]
    }

    /// The batched pipeline for a step of `tokens` tokens, with the tokens
    /// in one of its tiles.
    pub fn batch_pipeline(&self, accum: bool, tokens: u32) -> (&Pipeline, u32) {
        let tokens = tokens as usize;
        if tokens <= VERIFY_TOKENS && !self.verify.is_empty() {
            return (&self.verify[accum as usize], VERIFY_TILE);
        }
        match tokens <= SMALL_BATCH && !self.small.is_empty() {
            true => (&self.small[accum as usize], self.cols_per_group.1),
            false => (&self.pipelines[accum as usize], self.cols_per_group.0),
        }
    }

    /// Whether the decode pipelines can fold a norm or the silu gate into
    /// their input. Only q8_0 gains: the k-quant kernels slow down more than
    /// the stage they save.
    pub fn folds(&self) -> bool {
        self.pipelines.len() > 2
    }

    /// The decode pipeline that folds a norm (no accumulate) or the silu
    /// gate (accumulate) into its input.
    pub fn folded(&self, input: Input) -> &Pipeline {
        match input {
            Input::Norm => &self.pipelines[2],
            Input::Silu => &self.pipelines[3],
            Input::Plain => unreachable!("plain input has no folded pipeline"),
        }
    }

    pub fn grouped(&self) -> &Pipeline {
        &self.experts[0].1
    }

    pub fn experts(&self, units_per_row: u32) -> (&Pipeline, u32) {
        let wanted = units_per_row.next_power_of_two().clamp(16, LANES);
        let (lpr, pipeline) = self
            .experts
            .iter()
            .find(|(l, _)| *l == wanted)
            .unwrap_or(&self.experts[0]);
        (pipeline, self.rows_per_group * LANES / lpr)
    }
}
