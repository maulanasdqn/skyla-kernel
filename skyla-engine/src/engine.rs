use crate::arena::{Arena, BATCH, SMALL_BATCH};
use crate::gpu::{Context, Recording};
use crate::graph::{self, Mode};
use crate::kernels::{prefill_shape, Kernels, MOE_EXPERTS, MOE_SLOTS, VERIFY_TOKENS};
use crate::kv::KvPrecision;
use crate::weights::Weights;
use anyhow::{anyhow, ensure, Result};
use skyla_gguf::{dequantize, DType, Gguf};
use skyla_ref::Config;

pub struct Engine<'g> {
    decode: Recording,
    /// The prefill steps for SMALL_BATCH and for BATCH tokens.
    prefill: [Recording; 2],
    /// The prefill step that ran last.
    last_prefill: usize,
    /// The verify step of speculative decoding. Only models whose state is
    /// the KV cache alone have it, because `rewind` must undo a step.
    verify: Option<Recording>,
    pub(crate) kernels: Kernels,
    pub(crate) arena: Arena,
    pub(crate) weights: Weights,
    embd: (DType, &'g [u8], usize),
    pub config: Config,
    pub pos: u32,
    pub(crate) ctx: Context,
}

impl<'g> Engine<'g> {
    pub fn new(g: &'g Gguf, max_ctx: usize, kv: KvPrecision, profile: bool) -> Result<Self> {
        let config = Config::from_gguf(g)?;
        ensure!(
            matches!(config.head_dim, 128 | 256) && config.n_rot % 64 == 0 && config.n_rot <= config.head_dim,
            "no attention kernels for head_dim {} with {} rotary dims",
            config.head_dim,
            config.n_rot
        );
        if let Some(s) = &config.ssm {
            ensure!(
                s.head_dim == 128 && s.conv >= 2 && s.n_v_head % s.n_k_head == 0,
                "no linear attention kernels for this layout"
            );
        }
        ensure!(
            matches!(config.n_head / config.n_head_kv, 1..=8),
            "unsupported GQA ratio"
        );
        ensure!(
            config.n_expert <= MOE_EXPERTS && config.n_expert_used * BATCH <= MOE_SLOTS,
            "no MoE kernels for {} experts with {} used per token",
            config.n_expert,
            config.n_expert_used
        );
        let t = g.tensor("token_embd.weight")?;
        let embd = (t.dtype, g.data(t), t.dtype.row_bytes(config.n_embd)?);

        let ctx = Context::new()?;
        let weights = Weights::load(&ctx, g, &config)?;
        let prefill_chunk = prefill_shape(&ctx, &config).map(|(_, _, chunk)| chunk);
        let arena = Arena::new(&ctx, &config, max_ctx, kv, prefill_chunk)?;
        let kernels = Kernels::new(&ctx, &weights.buffers, &arena.buffer, &arena.kv, &config, kv)?;
        let decode = graph::record(&ctx, &kernels, &weights, &arena, &config, Mode::Decode, profile)?;
        let prefill = [SMALL_BATCH, BATCH]
            .map(|batch| graph::record(&ctx, &kernels, &weights, &arena, &config, Mode::Prefill(batch), profile));
        let [small, large] = prefill;
        let prefill = [small?, large?];
        let verify = match config.ssm.is_none() && config.n_expert == 0 {
            true => Some(graph::record(
                &ctx,
                &kernels,
                &weights,
                &arena,
                &config,
                Mode::Verify,
                profile,
            )?),
            false => None,
        };

        let mut engine = Self {
            decode,
            prefill,
            last_prefill: 0,
            verify,
            kernels,
            arena,
            weights,
            embd,
            config,
            pos: 0,
            ctx,
        };
        engine.reset();
        Ok(engine)
    }

    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weights.buffers.iter().map(|b| b.size).sum()
    }

    pub fn weight_buffers(&self) -> usize {
        self.weights.buffers.len()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        if let Some((start, end)) = self.arena.ssm.as_ref().map(|s| s.state_range) {
            if let Some(a) = self.arena.buffer.as_f32_mut() {
                a[start as usize..end as usize].fill(0.0);
            }
        }
    }

    pub fn last_step_profile(&self, prefill: bool) -> Result<Vec<(&'static str, f64)>> {
        match prefill {
            true => self.ctx.marks(&self.prefill[self.last_prefill]),
            false => self.ctx.marks(&self.decode),
        }
    }

    pub(crate) fn load(&mut self, tokens: &[u32]) -> Result<()> {
        let max = self.arena.max_ctx;
        ensure!(self.pos + tokens.len() as u32 <= max, "context full ({max} tokens)");
        let (dtype, data, row) = self.embd;
        let n = self.config.n_embd;
        let (x, stride) = (self.arena.x as usize, self.arena.s_embd as usize);
        let arena = self
            .arena
            .buffer
            .as_f32_mut()
            .ok_or_else(|| anyhow!("arena is not mapped"))?;
        for (t, &token) in tokens.iter().enumerate() {
            let src = data
                .get(token as usize * row..(token as usize + 1) * row)
                .ok_or_else(|| anyhow!("token {token} is outside the vocabulary"))?;
            let dst = x + t * stride;
            dequantize(dtype, src, &mut arena[dst..dst + n])?;
        }
        let ctl = self
            .arena
            .buffer
            .as_u32_mut()
            .ok_or_else(|| anyhow!("arena is not mapped"))?;
        ctl[0] = tokens[0];
        ctl[1] = self.pos;
        ctl[2] = tokens.len() as u32;
        Ok(())
    }

    fn logits(&self) -> Result<&[f32]> {
        let all = self
            .arena
            .buffer
            .as_f32()
            .ok_or_else(|| anyhow!("arena is not mapped"))?;
        let start = self.arena.logits as usize;
        Ok(&all[start..start + self.config.n_vocab])
    }

    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.load(&[token])?;
        self.ctx.replay(&self.decode)?;
        self.pos += 1;
        self.logits()
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        ensure!(!tokens.is_empty(), "prefill needs at least one token");
        for chunk in tokens.chunks(BATCH) {
            self.load(chunk)?;
            self.replay_prefill(chunk.len())?;
            self.pos += chunk.len() as u32;
        }
        self.logits()
    }

    /// Whether this model can run `verify` and `rewind`.
    pub fn can_verify(&self) -> bool {
        self.verify.is_some()
    }

    /// Runs up to VERIFY_TOKENS tokens in one step and returns the logits
    /// after each of them, `n_vocab` values for each token.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        ensure!(
            (1..=VERIFY_TOKENS).contains(&tokens.len()),
            "a verify step takes 1 to {VERIFY_TOKENS} tokens"
        );
        self.load(tokens)?;
        let step = self
            .verify
            .as_ref()
            .ok_or_else(|| anyhow!("this model has no verify step"))?;
        self.ctx.replay(step)?;
        self.pos += tokens.len() as u32;
        let all = self
            .arena
            .buffer
            .as_f32()
            .ok_or_else(|| anyhow!("arena is not mapped"))?;
        let start = self.arena.logits as usize;
        Ok(&all[start..start + tokens.len() * self.config.n_vocab])
    }

    /// Moves back to position `pos`. The KV cache entries after it are
    /// written again by the next steps.
    pub fn rewind(&mut self, pos: u32) -> Result<()> {
        ensure!(self.verify.is_some(), "this model cannot rewind");
        ensure!(pos <= self.pos, "cannot rewind forward from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    /// Replays the smallest prefill step that holds `tokens` tokens.
    pub(crate) fn replay_prefill(&mut self, tokens: usize) -> Result<()> {
        self.last_prefill = (tokens > SMALL_BATCH) as usize;
        self.ctx.replay(&self.prefill[self.last_prefill])
    }
}
