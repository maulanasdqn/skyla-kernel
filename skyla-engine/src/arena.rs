use crate::gpu::{Buffer, Context};
use crate::kernels::VERIFY_TOKENS;
use crate::kv::{KvLayout, KvPrecision};
use anyhow::{ensure, Result};
use skyla_ref::Config;

pub const ATTENTION_CHUNK: u32 = 64;
/// The most prompt tokens in one prefill step. Large steps give each expert
/// of a MoE model enough tokens for its matmul tiles.
pub const BATCH: usize = 512;
/// The prefill step for a chunk of this many tokens or fewer.
pub const SMALL_BATCH: usize = 128;

pub struct Arena {
    pub buffer: Buffer,
    pub kv: Buffer,
    pub x: u32,
    pub n: u32,
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub attn: u32,
    pub gate: u32,
    pub up: u32,
    pub part: u32,
    pub last: u32,
    pub half: u32,
    pub logits: u32,
    pub s_embd: u32,
    pub s_q: u32,
    pub s_attn: u32,
    pub s_kv: u32,
    pub s_ff: u32,
    pub s_part: u32,
    /// Key splits of decode attention.
    pub n_split: u32,
    /// Key splits of each token in batched attention.
    pub batch_split: u32,
    pub max_ctx: u32,
    pub kv_layout: KvLayout,
    pub moe: MoeRegions,
    pub ssm: Option<SsmRegions>,
}

pub struct SsmRegions {
    pub qkv: u32,
    pub z: u32,
    pub alpha: u32,
    pub beta: u32,
    pub o: u32,
    pub s_qkv: u32,
    pub s_z: u32,
    pub s_ab: u32,
    pub states: Vec<(u32, u32)>,
    pub state_range: (u32, u32),
}

#[derive(Clone, Copy)]
pub struct MoeRegions {
    pub logits: u32,
    pub ids: u32,
    pub weights: u32,
    pub gate: u32,
    pub up: u32,
    pub down: u32,
    pub table: u32,
    pub list: u32,
    pub stride: u32,
}

struct Layout {
    size: usize,
}

impl Layout {
    fn batched(&mut self, width: usize) -> (u32, u32) {
        let stride = width.next_multiple_of(64);
        let off = self.size;
        self.size += stride * BATCH;
        (off as u32, stride as u32)
    }

    fn single(&mut self, width: usize) -> u32 {
        let off = self.size;
        self.size += width.next_multiple_of(64);
        off as u32
    }
}

impl Arena {
    /// `prefill_chunk` is the key chunk of the prefill attention kernel, if
    /// the model has one.
    pub fn new(
        ctx: &Context,
        c: &Config,
        max_ctx: usize,
        precision: KvPrecision,
        prefill_chunk: Option<u32>,
    ) -> Result<Self> {
        let n_split = (max_ctx as u32).div_ceil(ATTENTION_CHUNK);
        let batch_split = (max_ctx as u32).div_ceil(prefill_chunk.unwrap_or(ATTENTION_CHUNK));
        let mut l = Layout { size: 64 };
        let (x, s_embd) = l.batched(c.n_embd);
        let (n, _) = l.batched(c.n_embd);
        let q_width = c.n_head * c.head_dim * if c.attn_gate { 2 } else { 1 };
        let (q, s_q) = l.batched(q_width);
        let (k, s_kv) = l.batched(c.n_head_kv * c.head_dim);
        let (v, _) = l.batched(c.n_head_kv * c.head_dim);
        let (attn, s_attn) = l.batched(c.n_head * c.head_dim);
        let (gate, s_ff) = l.batched(c.n_ff);
        let (up, _) = l.batched(c.n_ff);
        let part_head = c.n_head * (c.head_dim + 2);
        let s_part = (part_head * batch_split as usize).next_multiple_of(64);
        let part = l.single((s_part * BATCH).max(part_head * n_split as usize));
        let s_part = s_part as u32;
        let last = l.single(c.n_embd);
        let logits = l.single(c.n_vocab * VERIFY_TOKENS);
        let stride = c.n_ff_expert.next_multiple_of(64);
        let slots = c.n_expert_used * BATCH;
        let moe = MoeRegions {
            logits: l.single(c.n_expert * BATCH),
            ids: l.single(slots),
            weights: l.single(slots),
            gate: l.single(stride * slots),
            up: l.single(stride * slots),
            down: l.single(s_embd as usize * slots),
            table: l.single(2 * c.n_expert),
            list: l.single(slots),
            stride: stride as u32,
        };
        let value_dim = c.ssm.as_ref().map_or(0, |s| s.value_dim());
        let widest = [c.n_embd, c.n_head * c.head_dim, c.n_ff, value_dim].map(|w| w.next_multiple_of(64) * BATCH);
        let half = l.single(widest.into_iter().chain([stride * slots]).max().unwrap_or(0) / 2 + 64);
        let ssm = c.ssm.as_ref().map(|s| {
            let (qkv, s_qkv) = l.batched(s.channels());
            let (z, s_z) = l.batched(s.value_dim());
            let (alpha, s_ab) = l.batched(s.n_v_head);
            let (beta, _) = l.batched(s.n_v_head);
            let (o, _) = l.batched(s.value_dim());
            let start = l.size as u32;
            let states = (0..c.n_layer)
                .map(|i| match c.recurrent(i) {
                    true => {
                        let conv = l.single(s.channels() * (s.conv - 1));
                        (conv, l.single(s.n_v_head * s.head_dim * s.head_dim))
                    }
                    false => (0, 0),
                })
                .collect();
            SsmRegions {
                qkv,
                z,
                alpha,
                beta,
                o,
                s_qkv,
                s_z,
                s_ab,
                states,
                state_range: (start, l.size as u32),
            }
        });

        let buffer = ctx.alloc_host(l.size as u64 * 4)?;
        let attention: Vec<bool> = (0..c.n_layer).map(|i| !c.recurrent(i)).collect();
        let kv_layout = KvLayout::new(precision, &attention, max_ctx, c.n_head_kv * c.head_dim);
        let kv_bytes = kv_layout.bytes();
        ensure!(
            kv_bytes <= ctx.max_buffer(),
            "KV cache for {max_ctx} tokens needs {} MiB, above the allocation cap",
            kv_bytes >> 20
        );
        let kv = ctx.alloc_host(kv_bytes)?;
        Ok(Self {
            buffer,
            kv,
            x,
            n,
            q,
            k,
            v,
            attn,
            gate,
            up,
            part,
            last,
            half,
            logits,
            s_embd,
            s_q,
            s_attn,
            s_kv,
            s_ff,
            s_part,
            n_split,
            batch_split,
            max_ctx: max_ctx as u32,
            kv_layout,
            moe,
            ssm,
        })
    }

    pub fn k_cache(&self, layer: usize) -> u32 {
        self.kv_layout.keys(layer)
    }

    pub fn v_cache(&self, layer: usize) -> u32 {
        self.kv_layout.values(layer)
    }

    pub fn k_scales(&self, layer: usize) -> u32 {
        self.kv_layout.key_scales(layer)
    }

    pub fn v_scales(&self, layer: usize) -> u32 {
        self.kv_layout.value_scales(layer)
    }
}
