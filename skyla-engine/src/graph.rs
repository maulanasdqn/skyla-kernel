use crate::arena::{Arena, ATTENTION_CHUNK, BATCH};
use crate::gpu::{Context, Recorder, Recording};
use crate::kernels::{Input, Kernels, ATTENTION_HEADS, DECODE_CHUNK, DECODE_GROUPS, VERIFY_TOKENS};
use crate::weights::{Attention, DeltaNet, LayerWeights, Mixer, QMatrix, Weights};
use anyhow::Result;
use skyla_gguf::DType;
use skyla_ref::Config;

mod moe;

/// A matvec input: the vector, how the kernel reads it, and the offset of the
/// norm weights or the up vector that it folds in.
type Src = ((u32, u32), Input, u32);

struct Graph<'a> {
    r: &'a Recorder<'a>,
    k: &'a Kernels,
    a: &'a Arena,
    c: &'a Config,
    batched: bool,
    b: u32,
}

impl Graph<'_> {
    fn matvec(&self, m: QMatrix, x: (u32, u32), y: (u32, u32), accum: bool, batched: bool) {
        self.matvec_src(m, (x, Input::Plain, 0), y, accum, batched);
    }

    fn matvec_src(&self, m: QMatrix, (x, input, aux): Src, y: (u32, u32), accum: bool, batched: bool) {
        let mv = self.k.matvec(m.dtype, batched);
        let groups = m.n_out.div_ceil(mv.rows_per_group);
        let o = m.off;
        let mut push = match (batched, m.dtype) {
            (true, _) => vec![o[0], o[1], o[2], o[3], x.0, y.0, m.n_in, m.n_out, x.1, y.1, 0, 0, 1],
            (false, DType::Q6K) => vec![o[0], o[1], o[2], o[3], x.0, y.0, m.n_in, m.n_out, 0, 0, 0],
            (false, _) => vec![o[0], o[1], x.0, y.0, m.n_in, m.n_out, 0, 0, 0],
        };
        let (pipeline, cols) = match input {
            Input::Plain if batched => {
                let (pipeline, tile_cols) = mv.batch_pipeline(accum, self.b);
                (pipeline, self.b.div_ceil(tile_cols))
            }
            Input::Plain => (mv.pipeline(accum), 1),
            _ => {
                push.extend([aux, self.c.eps.to_bits()]);
                (mv.folded(input), 1)
            }
        };
        self.r.dispatch_set(pipeline, m.buf, [groups, 1, cols], &push);
    }

    /// Decode on Metal folds the norms and the silu gate into the matvecs
    /// that read them when all of them can, which saves their stages.
    fn folds(&self, ms: &[QMatrix]) -> bool {
        !self.batched && ms.iter().all(|m| self.k.matvec(m.dtype, false).folds())
    }

    /// The input of `ms` after the norm with weights `norm`.
    fn normed(&self, norm: u32, ms: &[QMatrix]) -> Src {
        let a = self.a;
        if self.folds(ms) {
            return ((a.x, a.s_embd), Input::Norm, norm);
        }
        self.rmsnorm(a.x, norm, a.n, self.b);
        self.stage("rmsnorm");
        (self.input((a.n, a.s_embd), self.c.n_embd, 1), Input::Plain, 0)
    }

    fn input(&self, x: (u32, u32), width: usize, per_token: u32) -> (u32, u32) {
        if !self.batched {
            return x;
        }
        let p = &self.k.to_half;
        let (dst, stride) = (2 * self.a.half, width.next_multiple_of(64) as u32);
        let push = [x.0, dst, width as u32, x.1, stride, per_token];
        let rows = self.b * per_token;
        self.r.dispatch(p, [(width as u32 / 4).div_ceil(256), rows, 1], &push);
        self.r.barrier();
        (dst, stride)
    }

    fn rmsnorm(&self, x: u32, w: u32, y: u32, tokens: u32) {
        let c = self.c;
        let push = [x, w, y, c.n_embd as u32, c.eps.to_bits(), self.a.s_embd];
        self.r.dispatch(&self.k.rmsnorm, [1, tokens, 1], &push);
    }

    fn stage(&self, label: &'static str) {
        self.r.barrier();
        self.r.mark(label);
    }

    fn attention(&self, l: usize, at: &Attention, w: &Weights, xn: Src) {
        let (a, c, b, bt) = (self.a, self.c, self.b, self.batched);
        self.matvec_src(at.wq, xn, (a.q, a.s_q), false, bt);
        self.matvec_src(at.wk, xn, (a.k, a.s_kv), false, bt);
        self.matvec_src(at.wv, xn, (a.v, a.s_kv), false, bt);
        self.stage("matvec qkv");
        let heads = (c.n_head + 2 * c.n_head_kv) as u32;
        let push = [
            a.q,
            a.k,
            a.v,
            at.q_norm,
            at.k_norm,
            a.k_cache(l),
            a.v_cache(l),
            c.n_head as u32,
            c.n_head_kv as u32,
            c.eps.to_bits(),
            w.rope,
            c.rope_mscale.to_bits(),
            a.s_q,
            a.s_kv,
            a.k_scales(l),
            a.v_scales(l),
            a.max_ctx,
        ];
        self.r.dispatch(&self.k.qkv, [heads, b, 1], &push);
        self.stage("qk norm + rope");
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let chunk = match self.k.prefill.as_ref().filter(|_| bt) {
            Some(prefill) => {
                let push = [
                    a.q,
                    a.part,
                    a.k_cache(l),
                    a.v_cache(l),
                    a.k_scales(l),
                    a.v_scales(l),
                    a.max_ctx,
                    scale.to_bits(),
                    a.s_q,
                    a.s_part,
                    self.n_split(),
                ];
                let tokens = prefill.rows / (c.n_head / c.n_head_kv) as u32;
                self.r.dispatch(
                    &prefill.pipeline,
                    [c.n_head_kv as u32, b.div_ceil(tokens), a.batch_split],
                    &push,
                );
                prefill.chunk
            }
            None => {
                self.split_attention(l, scale);
                if bt {
                    ATTENTION_CHUNK
                } else {
                    DECODE_CHUNK
                }
            }
        };
        self.stage("attention");
        let push = [a.part, a.attn, self.n_split(), chunk, a.s_part, a.s_attn, a.q, a.s_q];
        self.r.dispatch(&self.k.merge, [c.n_head as u32, b, 1], &push);
        self.stage("attention merge");
        let xa = self.input((a.attn, a.s_attn), c.n_head * c.head_dim, 1);
        self.matvec(at.wo, xa, (a.x, a.s_embd), true, bt);
        self.stage("matvec o");
    }

    /// The key splits of split attention. Decode with a run-time chunk uses
    /// enough splits for DECODE_GROUPS simdgroups over all KV heads.
    fn n_split(&self) -> u32 {
        match self.batched {
            false => self.a.n_split.min(DECODE_GROUPS / self.c.n_head_kv as u32).max(1),
            true => self.a.batch_split,
        }
    }

    fn split_attention(&self, l: usize, scale: f32) {
        let (a, c, b) = (self.a, self.c, self.b);
        let push = [
            a.q,
            a.part,
            a.k_cache(l),
            a.v_cache(l),
            c.n_head_kv as u32,
            self.n_split(),
            scale.to_bits(),
            a.s_q,
            a.s_part,
            a.k_scales(l),
            a.v_scales(l),
            a.max_ctx,
        ];
        let pipeline = if self.batched {
            &self.k.attention
        } else {
            &self.k.decode_attention
        };
        let n_rep = (c.n_head / c.n_head_kv) as u32;
        let groups = c.n_head_kv as u32 * (n_rep / n_rep.min(ATTENTION_HEADS));
        self.r.dispatch(pipeline, [groups, self.n_split(), b], &push);
    }

    fn deltanet(&self, l: usize, d: &DeltaNet, xn: Src) {
        let (a, c, bt) = (self.a, self.c, self.batched);
        let (Some(s), Some(m), Some(conv), Some(net), Some(norm)) =
            (&c.ssm, &a.ssm, &self.k.ssm_conv, &self.k.deltanet, &self.k.ssm_norm)
        else {
            unreachable!("recurrent layer without linear attention kernels");
        };
        self.matvec_src(d.qkv, xn, (m.qkv, m.s_qkv), false, bt);
        self.matvec_src(d.z, xn, (m.z, m.s_z), false, bt);
        self.matvec_src(d.alpha, xn, (m.alpha, m.s_ab), false, bt);
        self.matvec_src(d.beta, xn, (m.beta, m.s_ab), false, bt);
        self.stage("matvec qkvz");
        let (conv_state, state) = m.states[l];
        let channels = s.channels() as u32;
        let push = [m.qkv, m.s_qkv, d.conv, conv_state, channels];
        self.r.dispatch(conv, [channels.div_ceil(256), 1, 1], &push);
        self.stage("ssm conv");
        let push = [
            m.qkv,
            m.s_qkv,
            m.alpha,
            m.beta,
            m.s_ab,
            m.o,
            m.s_z,
            state,
            d.a,
            d.dt,
            s.n_k_head as u32,
            c.eps.to_bits(),
        ];
        self.r
            .dispatch(net, [s.n_v_head as u32, s.head_dim as u32 / 16, 1], &push);
        self.stage("deltanet");
        let push = [m.o, m.s_z, m.z, m.s_z, d.norm, c.eps.to_bits()];
        self.r.dispatch(norm, [s.n_v_head as u32, self.b, 1], &push);
        self.stage("ssm norm");
        let xo = self.input((m.o, m.s_z), s.value_dim(), 1);
        self.matvec(d.out, xo, (a.x, a.s_embd), true, bt);
        self.stage("matvec ssm out");
    }

    fn layer(&self, l: usize, lw: &LayerWeights, w: &Weights) {
        let (a, c, b, bt) = (self.a, self.c, self.b, self.batched);
        let emb = |off| (off, a.s_embd);
        match &lw.mixer {
            Mixer::Attention(at) => {
                let xn = self.normed(lw.attn_norm, &[at.wq, at.wk, at.wv]);
                self.attention(l, at, w, xn)
            }
            Mixer::DeltaNet(d) => {
                let xn = self.normed(lw.attn_norm, &[d.qkv, d.z, d.alpha, d.beta]);
                self.deltanet(l, d, xn)
            }
        }

        if let Some(router) = lw.router {
            self.rmsnorm(a.x, lw.ffn_norm, a.n, b);
            self.stage("rmsnorm");
            self.moe(lw, router);
            return;
        }
        let xn = self.normed(lw.ffn_norm, &[lw.gate, lw.up]);
        self.matvec_src(lw.gate, xn, (a.gate, a.s_ff), false, bt);
        self.matvec_src(lw.up, xn, (a.up, a.s_ff), false, bt);
        self.stage("matvec gate+up");
        let n_ff = c.n_ff as u32;
        let xg = match self.folds(&[lw.down]) {
            true => ((a.gate, a.s_ff), Input::Silu, a.up),
            false => {
                let push = [a.gate, a.up, n_ff, a.s_ff];
                self.r.dispatch(&self.k.silu, [n_ff.div_ceil(256), b, 1], &push);
                self.stage("silu");
                (self.input((a.gate, a.s_ff), c.n_ff, 1), Input::Plain, 0)
            }
        };
        self.matvec_src(lw.down, xg, emb(a.x), true, bt);
        self.stage("matvec down");
    }
}

#[derive(Clone, Copy)]
pub enum Mode {
    Decode,
    /// A prefill step of up to this many tokens.
    Prefill(usize),
    /// The first layers of a full prefill step.
    Prefix(usize),
    /// A verify step of up to VERIFY_TOKENS tokens, with the logits after each.
    Verify,
}

pub fn record(
    ctx: &Context,
    k: &Kernels,
    w: &Weights,
    a: &Arena,
    c: &Config,
    mode: Mode,
    profile: bool,
) -> Result<Recording> {
    let batched = !matches!(mode, Mode::Decode);
    let upto = match mode {
        Mode::Prefix(n) => Some(n),
        _ => None,
    };
    ctx.record(profile, |r| {
        let b = match mode {
            Mode::Decode => 1,
            Mode::Prefill(batch) => batch as u32,
            Mode::Prefix(_) => BATCH as u32,
            Mode::Verify => VERIFY_TOKENS as u32,
        };
        let g = Graph { r, k, a, c, batched, b };
        for (l, lw) in w.layers.iter().enumerate().take(upto.unwrap_or(usize::MAX)) {
            g.layer(l, lw, w);
        }
        if upto.is_some() {
            r.host_barrier();
            return;
        }
        if matches!(mode, Mode::Verify) {
            g.rmsnorm(a.x, w.out_norm, a.n, b);
            g.stage("rmsnorm");
            let x = g.input((a.n, a.s_embd), c.n_embd, 1);
            g.matvec(w.output, x, (a.logits, c.n_vocab as u32), false, true);
            r.host_barrier();
            r.mark("matvec output");
            return;
        }
        let src = match batched {
            true => {
                let n = c.n_embd as u32;
                r.dispatch(&k.take_last, [n.div_ceil(256), 1, 1], &[a.x, a.last, n, a.s_embd]);
                g.stage("take last");
                a.last
            }
            false => a.x,
        };
        let x = match k.matvec(w.output.dtype, false).folds() {
            true => ((src, 0), Input::Norm, w.out_norm),
            false => {
                g.rmsnorm(src, w.out_norm, a.last, 1);
                g.stage("rmsnorm");
                ((a.last, 0), Input::Plain, 0)
            }
        };
        g.matvec_src(w.output, x, (a.logits, 0), false, false);
        r.host_barrier();
        r.mark("matvec output");
    })
}
