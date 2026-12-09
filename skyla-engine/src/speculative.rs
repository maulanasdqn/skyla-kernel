use crate::engine::Engine;
use crate::kernels::VERIFY_TOKENS;
use anyhow::{ensure, Result};
use skyla_ref::argmax;

/// Greedy speculative decoding. A small draft model proposes `k` tokens, and
/// the target model checks them all in one verify step. The target keeps the
/// draft tokens up to the first one it would not pick, then adds its own
/// pick. Thus the output is the greedy output of the target.
pub struct Speculative<'a, 't, 'd> {
    target: &'a mut Engine<'t>,
    draft: &'a mut Engine<'d>,
    k: usize,
    /// The next token: picked by the target, not yet run by either model.
    next: u32,
    pub proposed: usize,
    pub accepted: usize,
}

impl<'a, 't, 'd> Speculative<'a, 't, 'd> {
    /// The most draft tokens for each verify step.
    pub const MAX_DRAFT: usize = VERIFY_TOKENS - 1;

    pub fn new(target: &'a mut Engine<'t>, draft: &'a mut Engine<'d>, k: usize) -> Result<Self> {
        ensure!(
            (1..=Self::MAX_DRAFT).contains(&k),
            "draft 1 to {} tokens for each step",
            Self::MAX_DRAFT
        );
        ensure!(
            target.can_verify() && draft.can_verify(),
            "speculative decoding needs dense attention models (no MoE, no linear attention)"
        );
        ensure!(
            target.config.n_vocab == draft.config.n_vocab,
            "the draft vocabulary ({}) differs from the target vocabulary ({})",
            draft.config.n_vocab,
            target.config.n_vocab
        );
        Ok(Self {
            target,
            draft,
            k,
            next: 0,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Runs the prompt on both models and returns the first token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.target.reset();
        self.draft.reset();
        self.next = argmax(self.target.prefill(prompt)?);
        self.draft.prefill(prompt)?;
        Ok(self.next)
    }

    /// Runs one draft and verify round and returns the new tokens, 1 to k + 1
    /// of them. The last token is the next one, and the next round runs it.
    pub fn step(&mut self) -> Result<Vec<u32>> {
        let (k, start) = (self.k, self.target.pos);
        ensure!(
            self.draft.pos == start,
            "the draft and the target are at different positions"
        );

        let mut tokens = Vec::with_capacity(k + 1);
        tokens.push(self.next);
        for i in 0..k {
            let t = argmax(self.draft.step(tokens[i])?);
            tokens.push(t);
        }

        let n_vocab = self.target.config.n_vocab;
        let logits = self.target.verify(&tokens)?;
        let picks: Vec<u32> = logits.chunks(n_vocab).map(argmax).collect();
        let m = (0..k).take_while(|&i| picks[i] == tokens[i + 1]).count();

        // Both models keep the next token and the m accepted draft tokens.
        let kept = start + m as u32 + 1;
        self.target.rewind(kept)?;
        match m == k {
            true => {
                self.draft.step(tokens[k])?;
            }
            false => self.draft.rewind(kept)?,
        }

        self.proposed += k;
        self.accepted += m;
        self.next = picks[m];
        let mut out = tokens[1..=m].to_vec();
        out.push(self.next);
        Ok(out)
    }
}
