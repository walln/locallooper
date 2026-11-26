/// Sampling parameters for greedy and stochastic token selection.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 42,
        }
    }
}

/// Deterministic xoshiro256++ token sampler supporting greedy, temperature, top-k, top-p, and min-p.
pub struct Sampler {
    params: SamplingParams,
    state: [u64; 4],
}

impl Sampler {
    /// Initialize a sampler from `params` using SplitMix64 seeding.
    pub fn new(params: SamplingParams) -> Self {
        let mut z = params.seed;
        let mut state = [0u64; 4];
        for s in &mut state {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *s = x ^ (x >> 31);
        }
        Self { params, state }
    }

    /// Return true when sampling is deterministic greedy (`temperature <= 0`).
    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0
    }

    /// Return the configured sampling temperature.
    pub fn temperature(&self) -> f32 {
        self.params.temperature
    }

    /// Draw a uniform pseudo-random float in `[0, 1)`.
    pub fn next_uniform(&mut self) -> f32 {
        self.next_f64() as f32
    }

    /// Populate `out` with the exact normalized post-filter probability distribution for `logits`.
    pub fn filtered_probs_into(&self, logits: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        if self.params.temperature <= 0.0 {
            let best = argmax_logits(logits) as usize;
            if best < out.len() {
                out[best] = 1.0;
            }
            return;
        }
        let dist = self.filtered_distribution(logits);
        let total: f64 = dist.iter().map(|(_, p)| *p).sum();
        if total <= 0.0 {
            let best = argmax_logits(logits) as usize;
            if best < out.len() {
                out[best] = 1.0;
            }
            return;
        }
        let inv = 1.0 / total;
        for (id, p) in dist {
            let idx = id as usize;
            if idx < out.len() {
                out[idx] = (p * inv) as f32;
            }
        }
    }

    /// Sample one token ID from arbitrary non-negative unnormalized residual `weights`.
    pub fn sample_from_weights(&mut self, weights: &[f32]) -> u32 {
        let mut total = 0.0f64;
        let mut last_pos = 0u32;
        for (idx, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                total += w as f64;
                last_pos = idx as u32;
            }
        }
        if total <= 0.0 {
            return argmax_logits(weights);
        }
        let target = self.next_f64() * total;
        let mut acc = 0.0f64;
        for (idx, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                acc += w as f64;
                if acc >= target {
                    return idx as u32;
                }
            }
        }
        last_pos
    }

    /// Sample one token ID from a softcapped logit slice.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.params.temperature <= 0.0 {
            return argmax_logits(logits);
        }
        let probs = self.filtered_distribution(logits);
        if probs.is_empty() {
            return argmax_logits(logits);
        }
        let total: f64 = probs.iter().map(|(_, p)| *p).sum();
        if total <= 0.0 {
            return probs[0].0;
        }
        let target = self.next_f64() * total;
        let mut acc = 0.0f64;
        for &(id, p) in &probs {
            acc += p;
            if acc >= target {
                return id;
            }
        }
        probs.last().map(|&(id, _)| id).unwrap_or(0)
    }

    fn filtered_distribution(&self, logits: &[f32]) -> Vec<(u32, f64)> {
        let inv_temp = 1.0 / self.params.temperature;
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }

        let min_thresh = if self.params.min_p > 0.0 {
            max_l + self.params.min_p.ln() * self.params.temperature
        } else {
            f32::NEG_INFINITY
        };

        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
        let cutoff = max_l - 20.0 * self.params.temperature;
        let eff_cutoff = cutoff.max(min_thresh);
        for (idx, &v) in logits.iter().enumerate() {
            if v >= eff_cutoff {
                cands.push((idx as u32, v));
            }
        }
        if cands.is_empty() {
            return vec![(argmax_logits(logits), 1.0)];
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if self.params.top_k > 0 && cands.len() > self.params.top_k {
            cands.truncate(self.params.top_k);
        }

        let mut probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
        let mut sum = 0.0f64;
        for &(id, l) in &cands {
            let p = (((l - max_l) * inv_temp) as f64).exp();
            probs.push((id, p));
            sum += p;
        }
        if sum <= 0.0 {
            return vec![(cands[0].0, 1.0)];
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }

        if self.params.min_p > 0.0 {
            let p_max = probs[0].1;
            let p_cut = p_max * (self.params.min_p as f64);
            let keep = probs
                .iter()
                .take_while(|(_, p)| *p >= p_cut)
                .count()
                .max(1);
            probs.truncate(keep);
        }

        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cum = 0.0f64;
            let mut keep = 0usize;
            for (_, p) in &probs {
                cum += *p;
                keep += 1;
                if cum >= self.params.top_p as f64 {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        probs
    }

    fn next_u64(&mut self) -> u64 {
        let res = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        res
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Deterministic first-maximum argmax over a logit slice.
pub fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = idx as u32;
        }
    }
    best_id
}
