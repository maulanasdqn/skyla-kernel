use crate::arena::ATTENTION_CHUNK;
use crate::backend::{
    has_tensor_units, ATTENTION_PREFILL, ATTENTION_TENSOR, DELTANET, HALF_INPUTS, HYBRID, MATMUL_SIMD, SSM_CONV,
    SSM_NORM, TO_HALF,
};
use crate::gpu::{Buffer, Context, Pipeline};
use crate::kv::KvPrecision;
use anyhow::{bail, Result};
use skyla_gguf::DType;
use skyla_ref::Config;
use skyla_shaders::Shader;

/// The split size of decode attention; 0 sizes it at run time (Metal only).
pub const DECODE_CHUNK: u32 = if HYBRID { 0 } else { ATTENTION_CHUNK };
/// The simdgroups that run-time decode attention spreads its splits over.
pub const DECODE_GROUPS: u32 = 128;
/// Query heads that one simdgroup of the Metal attention kernel takes.
pub const ATTENTION_HEADS: u32 = 4;
pub const Q8_0_TACTIC: (u32, u32) = (4, 2);
pub const KQUANT_TACTIC: (u32, u32) = (2, 4);
pub const KQUANT_TACTIC_W32: (u32, u32) = (8, 1);
pub const MATMUL_TILE_ROWS: u32 = 128;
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
    experts: Vec<(u32, Pipeline)>,
    lanes: u32,
    pub rows_per_group: u32,
}

pub struct Kernels {
    decode: [Matvec; 3],
    batch: [Matvec; 3],
    pub rmsnorm: Pipeline,
    pub qkv: Pipeline,
    pub attention: Pipeline,
    /// The attention kernel for one token. On Metal it sizes its key splits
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
    pub to_half: Option<Pipeline>,
    pub ssm_conv: Option<Pipeline>,
    pub deltanet: Option<Pipeline>,
    pub ssm_norm: Option<Pipeline>,
}

struct Kind<'a> {
    spirv: &'a Shader,
    dual_view: bool,
    push: u32,
    matmul_type: Option<u32>,
    tactic: (u32, u32),
    lanes: u32,
    folds: bool,
}

fn matvec(ctx: &Context, kind: Kind, weights: &[Buffer], a: &Buffer) -> Result<Matvec> {
    let (waves, rows) = kind.tactic;
    // The folding kernels also read the norm weights in weights[0].
    let folds = kind.folds;
    let build = |accum: u32, moe: u32, lpr: u32, input: Input| -> Result<Pipeline> {
        let mut spec = match kind.matmul_type {
            Some(ty) if HALF_INPUTS => vec![ty, accum, moe, 1],
            Some(ty) => vec![ty, accum, moe],
            None => vec![waves, accum, rows, moe, lpr],
        };
        if folds {
            spec.push(input as u32);
        }
        let n_buffers = 4 + kind.dual_view as u32 + folds as u32;
        let p = ctx.create_pipeline_sets(kind.spirv, n_buffers, kind.push, &spec, weights.len() as u32)?;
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
    let mut pipelines = vec![
        build(0, 0, kind.lanes, Input::Plain)?,
        build(1, 0, kind.lanes, Input::Plain)?,
    ];
    if folds {
        pipelines.push(build(0, 0, kind.lanes, Input::Norm)?);
        pipelines.push(build(1, 0, kind.lanes, Input::Silu)?);
    }
    let mut experts = Vec::new();
    match kind.matmul_type {
        Some(_) => experts.push((0, build(0, 1, 0, Input::Plain)?)),
        None => {
            for lpr in EXPERT_LPR.into_iter().filter(|&l| l <= kind.lanes) {
                experts.push((lpr, build(0, 1, lpr, Input::Plain)?));
            }
        }
    }
    Ok(Matvec {
        pipelines,
        experts,
        lanes: kind.lanes,
        rows_per_group: match kind.matmul_type {
            Some(_) => MATMUL_TILE_ROWS,
            None => waves * rows,
        },
    })
}

fn wave32(ctx: &Context) -> Result<bool> {
    match ctx.subgroup_size {
        64 => Ok(false),
        32 => Ok(true),
        n => bail!("no kernels for subgroup size {n} (need 32 or 64)"),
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
        let w32 = wave32(ctx)?;
        let kquant = if w32 { KQUANT_TACTIC_W32 } else { KQUANT_TACTIC };
        let lanes = if w32 { 32 } else { 64 };
        let pick = |w64: &'static Shader, w32_spirv: &'static Shader| if w32 { w32_spirv } else { w64 };
        let build = |spirv: &Shader, bufs: &[&Buffer], push: u32, spec: &[u32]| -> Result<Pipeline> {
            let p = ctx.create_pipeline(spirv, bufs.len() as u32, push, spec)?;
            p.bind_buffers(bufs);
            Ok(p)
        };
        use skyla_shaders as s;
        let kind = |spirv, dual_view, push, matmul_type, tactic| Kind {
            spirv,
            dual_view,
            push,
            matmul_type,
            tactic,
            lanes,
            folds: false,
        };
        let decode = |w64, w32, dual_view, push, tactic, folds| {
            let kind = Kind {
                folds,
                ..kind(pick(w64, w32), dual_view, push, None, tactic)
            };
            matvec(ctx, kind, weights, a)
        };
        let w0 = &weights[0];
        let mm = (0, 0);
        let tensor = has_tensor_units(ctx);
        let matmul = if tensor || !HYBRID { &s::MATMUL } else { &MATMUL_SIMD };
        Ok(Self {
            decode: [
                decode(&s::MATVEC_Q8_0, &s::MATVEC_Q8_0_W32, true, 36, Q8_0_TACTIC, HYBRID)?,
                decode(&s::MATVEC_Q4K, &s::MATVEC_Q4K_W32, false, 36, kquant, false)?,
                decode(&s::MATVEC_Q6K, &s::MATVEC_Q6K_W32, true, 44, kquant, false)?,
            ],
            batch: [
                matvec(ctx, kind(matmul, true, 52, Some(0), mm), weights, a)?,
                matvec(ctx, kind(matmul, true, 52, Some(1), mm), weights, a)?,
                matvec(ctx, kind(matmul, true, 52, Some(2), mm), weights, a)?,
            ],
            rmsnorm: build(pick(&s::RMSNORM, &s::RMSNORM_W32), &[w0, a, a], 24, &[])?,
            qkv: build(
                pick(&s::QKV_PREP, &s::QKV_PREP_W32),
                &[w0, a, a, kv, kv],
                68,
                &[k8, v8, head_dim, c.n_rot as u32, gated],
            )?,
            attention: build(
                pick(&s::ATTENTION, &s::ATTENTION_W32),
                &[a, a, kv, kv, kv],
                48,
                &[n_rep, ATTENTION_CHUNK, k8, v8, head_dim, q_head],
            )?,
            decode_attention: build(
                pick(&s::ATTENTION, &s::ATTENTION_W32),
                &[a, a, kv, kv, kv],
                48,
                &[n_rep, DECODE_CHUNK, k8, v8, head_dim, q_head],
            )?,
            merge: build(&s::ATTENTION_MERGE, &[a, a], 24, &[head_dim, gated])?,
            prefill: match (head_dim, k8) {
                _ if !HYBRID || !matches!(n_rep, 1 | 2 | 4 | 8) => None,
                (128 | 256, _) if tensor => Some((&ATTENTION_TENSOR, 8192 / head_dim, 512)),
                (128, _) if n_rep <= 4 => Some((&ATTENTION_PREFILL, 32, 256)),
                _ => None,
            }
            .map(|(shader, rows, chunk)| {
                let spec = [n_rep, k8, v8, gated, chunk, head_dim];
                let pipeline = build(shader, &[a, a, kv, kv, kv], 44, &spec)?;
                Ok::<_, anyhow::Error>(Prefill { pipeline, rows, chunk })
            })
            .transpose()?,
            silu: build(&s::SILU_MUL, &[a, a], 16, &[])?,
            take_last: build(&s::TAKE_LAST, &[a, a], 16, &[])?,
            logits: build(pick(&s::MOE_LOGITS, &s::MOE_LOGITS_W32), &[w0, a, a], 20, &[])?,
            route: build(pick(&s::MOE_ROUTE, &s::MOE_ROUTE_W32), &[a, a], 20, &[])?,
            combine: build(&s::MOE_COMBINE, &[a], 24, &[])?,
            sort: build(&s::MOE_SORT, &[a], 20, &[])?,
            to_half: HALF_INPUTS.then(|| build(&TO_HALF, &[a, a, a], 24, &[])).transpose()?,
            ssm_conv: c
                .ssm
                .as_ref()
                .map(|s| build(&SSM_CONV, &[w0, a, a], 20, &[s.conv as u32]))
                .transpose()?,
            deltanet: c
                .ssm
                .as_ref()
                .map(|_| build(&DELTANET, &[w0, a, a], 48, &[]))
                .transpose()?,
            ssm_norm: c
                .ssm
                .as_ref()
                .map(|_| build(&SSM_NORM, &[w0, a, a], 24, &[]))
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
        let wanted = units_per_row.next_power_of_two().clamp(16, self.lanes);
        let (lpr, pipeline) = self
            .experts
            .iter()
            .find(|(l, _)| *l == wanted)
            .unwrap_or(&self.experts[0]);
        (pipeline, self.rows_per_group * self.lanes / lpr)
    }
}
