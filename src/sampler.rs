use std::collections::HashMap;

use crate::types::{SamplingParams, TokenId};

/// Deterministic SplitMix64 pseudorandom number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Token sampler supporting greedy argmax, temperature scaling, top-k, top-p
/// (nucleus), min-p filtering, and repetition/frequency/presence penalties.
#[derive(Debug, Clone)]
pub struct Sampler {
    default_seed: u64,
}

impl Sampler {
    pub fn new(default_seed: u64) -> Self {
        Self { default_seed }
    }

    /// Return the index of the maximum finite logit, breaking ties deterministically
    /// in favor of the lowest token index. Returns `0` if empty or all NaN.
    pub fn argmax(logits: &[f32]) -> TokenId {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if !val.is_nan() && val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        best_idx as TokenId
    }

    /// Numerically stable max-shifted softmax.
    pub fn softmax(logits: &[f32]) -> Vec<f32> {
        if logits.is_empty() {
            return Vec::new();
        }

        let mut max_val = f32::NEG_INFINITY;
        let mut pos_inf_count = 0usize;
        for &v in logits {
            if v.is_nan() {
                continue;
            }
            if v == f32::INFINITY {
                pos_inf_count += 1;
            }
            if v > max_val {
                max_val = v;
            }
        }

        if pos_inf_count > 0 {
            let p = 1.0 / (pos_inf_count as f32);
            return logits
                .iter()
                .map(|&v| if v == f32::INFINITY { p } else { 0.0 })
                .collect();
        }

        if !max_val.is_finite() {
            let p = 1.0 / (logits.len() as f32);
            return vec![p; logits.len()];
        }

        let mut probs = Vec::with_capacity(logits.len());
        let mut sum = 0.0f32;
        for &v in logits {
            let e = if v.is_nan() || v == f32::NEG_INFINITY {
                0.0
            } else {
                (v - max_val).exp()
            };
            probs.push(e);
            sum += e;
        }

        if sum <= 0.0 || !sum.is_finite() {
            let p = 1.0 / (logits.len() as f32);
            return vec![p; logits.len()];
        }

        let inv_sum = 1.0 / sum;
        for p in &mut probs {
            *p *= inv_sum;
        }
        probs
    }

    /// Apply vLLM-style repetition penalty (dividing positive logits, multiplying
    /// negative logits) as well as frequency and presence penalties in-place.
    pub fn apply_penalties(logits: &mut [f32], history: &[TokenId], params: &SamplingParams) {
        if history.is_empty() || logits.is_empty() {
            return;
        }
        let has_rep = (params.repetition_penalty - 1.0).abs() >= 1e-6;
        let has_freq = params.frequency_penalty != 0.0;
        let has_pres = params.presence_penalty != 0.0;
        if !has_rep && !has_freq && !has_pres {
            return;
        }

        let vocab_len = logits.len();
        let mut counts: HashMap<TokenId, u32> = HashMap::new();
        for &tok in history {
            if (tok as usize) < vocab_len {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }

        for (tok, count) in counts {
            let idx = tok as usize;
            let mut val = logits[idx];
            if val.is_nan() {
                continue;
            }
            if has_rep {
                if val > 0.0 {
                    val /= params.repetition_penalty;
                } else {
                    val *= params.repetition_penalty;
                }
            }
            if has_freq {
                val -= params.frequency_penalty * (count as f32);
            }
            if has_pres && count > 0 {
                val -= params.presence_penalty;
            }
            logits[idx] = val;
        }
    }

    /// Sample the next token id from `logits` given token `history`, `params`,
    /// and deterministic RNG context `(default_seed, seq_seed, step_index, params.seed)`.
    pub fn sample(
        &self,
        logits: &[f32],
        history: &[TokenId],
        params: &SamplingParams,
        seq_seed: u64,
        step_index: usize,
    ) -> TokenId {
        if logits.is_empty() {
            return 0;
        }

        let mut work = logits.to_vec();
        Self::apply_penalties(&mut work, history, params);

        if params.is_greedy() || params.top_k == 1 {
            return Self::argmax(&work);
        }

        let inv_temp = 1.0 / params.temperature;
        for v in &mut work {
            if v.is_finite() {
                *v *= inv_temp;
            }
        }

        let mut candidates: Vec<(usize, f32)> = work
            .iter()
            .enumerate()
            .filter_map(|(idx, &v)| if v.is_nan() { None } else { Some((idx, v)) })
            .collect();
        if candidates.is_empty() {
            return 0;
        }

        // Descending logit order; tie-break deterministically by ascending token id.
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Top-k truncation.
        if params.top_k > 0 && params.top_k < candidates.len() {
            candidates.truncate(params.top_k);
        }

        let cand_logits: Vec<f32> = candidates.iter().map(|&(_, v)| v).collect();
        let probs = Self::softmax(&cand_logits);
        let mut surviving: Vec<(usize, f32)> = candidates
            .into_iter()
            .zip(probs)
            .map(|((idx, _), p)| (idx, p))
            .collect();

        // Min-p filtering relative to highest probability token.
        if params.min_p > 0.0 {
            let max_p = surviving[0].1;
            let threshold = max_p * params.min_p;
            let keep = surviving
                .iter()
                .take_while(|&&(_, p)| p >= threshold)
                .count()
                .max(1);
            surviving.truncate(keep);
            renormalize(&mut surviving);
        }

        // Top-p (nucleus) filtering.
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cumsum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &surviving {
                cumsum += p;
                keep += 1;
                if cumsum >= params.top_p {
                    break;
                }
            }
            surviving.truncate(keep.max(1));
            renormalize(&mut surviving);
        }

        // Deterministic per-sequence, per-step RNG draw.
        let mut rng = self.step_rng(seq_seed, step_index, params.seed);
        let u = rng.next_f32();
        let mut acc = 0.0f32;
        for &(tok_idx, p) in &surviving {
            acc += p;
            if u < acc {
                return tok_idx as TokenId;
            }
        }
        surviving.last().map(|&(idx, _)| idx as TokenId).unwrap_or(0)
    }

    fn step_rng(&self, seq_seed: u64, step_index: usize, param_seed: Option<u64>) -> Rng {
        let base = param_seed.unwrap_or(self.default_seed);
        let mut m1 = Rng::new(base);
        let mixed1 = m1.next_u64() ^ seq_seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut m2 = Rng::new(mixed1);
        let mixed2 = m2.next_u64() ^ (step_index as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        Rng::new(mixed2)
    }
}

fn renormalize(items: &mut [(usize, f32)]) {
    let sum: f32 = items.iter().map(|&(_, p)| p).sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for &mut (_, ref mut p) in items.iter_mut() {
            *p *= inv;
        }
    } else if !items.is_empty() {
        let p_eq = 1.0 / (items.len() as f32);
        for &mut (_, ref mut p) in items.iter_mut() {
            *p = p_eq;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_unit_interval() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = Rng::new(1234);
        for _ in 0..1000 {
            let v = c.next_f32();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn argmax_handles_ties_and_nan() {
        assert_eq!(Sampler::argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(Sampler::argmax(&[f32::NAN, -5.0, -2.0]), 2);
        assert_eq!(Sampler::argmax(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(Sampler::argmax(&[]), 0);
    }

    #[test]
    fn softmax_normalizes_and_is_shift_invariant() {
        let p1 = Sampler::softmax(&[1.0, 2.0, 3.0]);
        let p2 = Sampler::softmax(&[1001.0, 1002.0, 1003.0]);
        let sum: f32 = p1.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        for (a, b) in p1.iter().zip(p2.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        assert!(p1[2] > p1[1] && p1[1] > p1[0]);
    }

    #[test]
    fn greedy_and_top_k_one_match_argmax() {
        let sampler = Sampler::new(7);
        let logits = [0.2, 1.5, 0.9, 1.5];
        let greedy = SamplingParams::greedy(8);
        assert_eq!(sampler.sample(&logits, &[], &greedy, 1, 0), 1);

        let top_k_one = SamplingParams {
            temperature: 1.5,
            top_k: 1,
            ..SamplingParams::default()
        };
        assert_eq!(sampler.sample(&logits, &[], &top_k_one, 1, 0), 1);
    }

    #[test]
    fn sampling_is_deterministic_per_seed_and_step() {
        let sampler = Sampler::new(99);
        let logits = [1.0, 1.2, 1.1, 0.9, 1.05];
        let params = SamplingParams {
            temperature: 1.0,
            seed: Some(123),
            ..SamplingParams::default()
        };
        let t1 = sampler.sample(&logits, &[], &params, 5, 2);
        let t2 = sampler.sample(&logits, &[], &params, 5, 2);
        assert_eq!(t1, t2);
    }

    #[test]
    fn top_k_restricts_candidates() {
        let sampler = Sampler::new(42);
        let logits = [10.0, 9.0, 8.0, 7.0, 6.0];
        let params = SamplingParams {
            temperature: 2.0,
            top_k: 2,
            ..SamplingParams::default()
        };
        for step in 0..200 {
            let tok = sampler.sample(&logits, &[], &params, 1, step);
            assert!(tok == 0 || tok == 1, "unexpected token {tok}");
        }
    }

    #[test]
    fn top_p_restricts_candidates() {
        let sampler = Sampler::new(42);
        let logits = [5.0, 4.9, 0.0, 0.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.9,
            ..SamplingParams::default()
        };
        for step in 0..200 {
            let tok = sampler.sample(&logits, &[], &params, 1, step);
            assert!(tok == 0 || tok == 1, "unexpected token {tok}");
        }
    }

    #[test]
    fn min_p_filters_low_probability_tail() {
        let sampler = Sampler::new(42);
        // Token 0 has much higher logit than 2 and 3; min_p=0.5 drops them.
        let logits = [4.0, 3.9, 0.0, -2.0];
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.5,
            ..SamplingParams::default()
        };
        for step in 0..200 {
            let tok = sampler.sample(&logits, &[], &params, 1, step);
            assert!(tok == 0 || tok == 1, "unexpected token {tok}");
        }
    }

    #[test]
    fn penalties_adjust_positive_and_negative_logits() {
        let mut logits = [4.0, -2.0, 3.0];
        let params = SamplingParams {
            repetition_penalty: 2.0,
            frequency_penalty: 0.5,
            presence_penalty: 1.0,
            ..SamplingParams::default()
        };
        // Token 0 appears twice, token 1 appears once, token 2 never.
        Sampler::apply_penalties(&mut logits, &[0, 0, 1], &params);
        // token 0: 4.0 / 2.0 - 0.5 * 2 - 1.0 = 0.0
        assert!((logits[0] - 0.0).abs() < 1e-6);
        // token 1: -2.0 * 2.0 - 0.5 * 1 - 1.0 = -5.5
        assert!((logits[1] - (-5.5)).abs() < 1e-6);
        // token 2: untouched
        assert!((logits[2] - 3.0).abs() < 1e-6);
    }
}
