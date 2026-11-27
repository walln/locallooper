use crate::dflash2::{Dflash2Model, Dflash2Snapshot};
use crate::dspark::{DsparkModel, DsparkSnapshot};
use crate::model::{InklingModel, KV_PAGE_TOKENS, PromptSegment, TargetSnapshot};

/// Encode a text token ID into a `PrefixCache` key (top bit clear).
pub fn text_cache_key(token_id: u32) -> u64 {
    token_id as u64
}

/// Encode a vision embedding slot into a `PrefixCache` key (top bit set).
pub fn vision_cache_key(image_hash: u64, token_idx: usize) -> u64 {
    let mixed = image_hash
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (token_idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    0x8000_0000_0000_0000u64 | (mixed & 0x7fff_ffff_ffff_ffffu64)
}

#[inline]
fn mix64(mut v: u64) -> u64 {
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 31)
}

fn compute_block_hashes(keys: &[u64]) -> Vec<u64> {
    let n_blocks = keys.len() / KV_PAGE_TOKENS;
    let mut out = Vec::with_capacity(n_blocks);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in 0..n_blocks {
        let block = &keys[b * KV_PAGE_TOKENS..(b + 1) * KV_PAGE_TOKENS];
        for &k in block {
            h = mix64(h ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        }
        out.push(h);
    }
    out
}

/// Active speculative drafter backend paired with the target model.
pub enum Drafter {
    Dspark(DsparkModel),
    Dflash2(Dflash2Model),
}

/// Prefix KV snapshot for whichever drafter backend is active.
pub enum DrafterSnapshot {
    Dspark(DsparkSnapshot),
    Dflash2(Dflash2Snapshot),
}

impl Drafter {
    /// Short lowercase identifier for health endpoints and logs.
    pub fn name(&self) -> &'static str {
        match self {
            Drafter::Dspark(_) => "dspark",
            Drafter::Dflash2(_) => "dflash2",
        }
    }

    /// Total unified-RAM KV cache allocation of the active drafter in bytes.
    pub fn kv_cache_bytes(&self) -> usize {
        match self {
            Drafter::Dspark(m) => m.kv_cache_bytes(),
            Drafter::Dflash2(m) => m.kv_cache_bytes(),
        }
    }

    /// Prefill mixed text and vision segments on `target` while populating the drafter's context KV cache.
    pub fn prefill_pair_segments(
        &mut self,
        target: &mut InklingModel,
        segments: &[PromptSegment<'_>],
    ) -> Result<(u32, f64, f64), String> {
        match self {
            Drafter::Dspark(m) => m.prefill_pair_segments(target, segments),
            Drafter::Dflash2(m) => m.prefill_pair_segments(target, segments),
        }
    }

    /// Project and store `n_keep` committed target taps into the drafter's context KV cache.
    pub fn inject_context(
        &mut self,
        target: &InklingModel,
        pos0: usize,
        n_keep: usize,
        tap_stride: usize,
    ) -> Result<f64, String> {
        match self {
            Drafter::Dspark(m) => m.inject_context(target, pos0, n_keep, tap_stride),
            Drafter::Dflash2(m) => m.inject_context(target, pos0, n_keep, tap_stride),
        }
    }

    /// Capture a compact prefix checkpoint of the drafter's context state at `pos`.
    pub fn snapshot_prefix(&self, pos: usize) -> DrafterSnapshot {
        match self {
            Drafter::Dspark(m) => DrafterSnapshot::Dspark(m.snapshot_prefix(pos)),
            Drafter::Dflash2(m) => DrafterSnapshot::Dflash2(m.snapshot_prefix(pos)),
        }
    }

    /// Restore the drafter's context KV state from a matching snapshot.
    pub fn restore_prefix(
        &mut self,
        target: &InklingModel,
        snap: &DrafterSnapshot,
    ) -> Result<bool, String> {
        match (self, snap) {
            (Drafter::Dspark(m), DrafterSnapshot::Dspark(s)) => {
                m.restore_prefix(s);
                Ok(true)
            }
            (Drafter::Dflash2(m), DrafterSnapshot::Dflash2(s)) => {
                m.restore_prefix(target, s)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn matches_snapshot(&self, snap: &DrafterSnapshot) -> bool {
        matches!(
            (self, snap),
            (Drafter::Dspark(_), DrafterSnapshot::Dspark(_))
                | (Drafter::Dflash2(_), DrafterSnapshot::Dflash2(_))
        )
    }
}

struct CachedPrefix {
    keys: Vec<u64>,
    block_hashes: Vec<u64>,
    target_snap: TargetSnapshot,
    drafter_snap: Option<DrafterSnapshot>,
    last_used: u64,
}

/// Multi-checkpoint prefix cache with 32-token content-addressed block hashing and zero-copy shared global KV pages.
pub struct PrefixCache {
    live_keys: Vec<u64>,
    entries: Vec<CachedPrefix>,
    max_entries: usize,
    tick: u64,
}

impl PrefixCache {
    /// Create a prefix cache retaining up to `max_entries` saved checkpoints in unified RAM.
    pub fn new(max_entries: usize) -> Self {
        Self {
            live_keys: Vec::new(),
            entries: Vec::new(),
            max_entries: max_entries.max(1),
            tick: 0,
        }
    }

    /// Prepare `target` and optional `drafter` for `prompt_keys`, returning the number of cached positions reused.
    pub fn restore_longest_prefix(
        &mut self,
        target: &mut InklingModel,
        drafter: Option<&mut Drafter>,
        prompt_keys: &[u64],
    ) -> usize {
        if prompt_keys.len() <= 1 {
            target.reset();
            self.live_keys.clear();
            return 0;
        }
        let max_reuse = prompt_keys.len() - 1;
        if !self.live_keys.is_empty()
            && self.live_keys.len() <= max_reuse
            && self.live_keys.len() == target.pos()
            && prompt_keys.starts_with(&self.live_keys)
        {
            return self.live_keys.len();
        }

        let prompt_hashes = compute_block_hashes(&prompt_keys[..max_reuse]);
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.keys.len();
            if len <= best_len || len > max_reuse {
                continue;
            }
            if !entry.block_hashes.is_empty()
                && prompt_hashes.get(..entry.block_hashes.len()) != Some(entry.block_hashes.as_slice())
            {
                continue;
            }
            if !prompt_keys.starts_with(&entry.keys) {
                continue;
            }
            if let Some(ref d) = drafter {
                match &entry.drafter_snap {
                    Some(snap) if d.matches_snapshot(snap) => {}
                    _ => continue,
                }
            }
            best_len = len;
            best_idx = Some(idx);
        }

        if let Some(idx) = best_idx {
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            target.restore_prefix(&self.entries[idx].target_snap);
            if let (Some(d), Some(ref dsnap)) = (drafter, &self.entries[idx].drafter_snap) {
                if let Err(err) = d.restore_prefix(target, dsnap) {
                    eprintln!("drafter prefix restore error: {err}");
                    target.reset();
                    self.live_keys.clear();
                    return 0;
                }
            }
            self.live_keys = self.entries[idx].keys.clone();
            return best_len;
        }

        target.reset();
        self.live_keys.clear();
        0
    }

    /// Record the currently live key sequence committed in `target` (and optional `drafter`).
    pub fn set_live_keys(&mut self, keys: Vec<u64>) {
        self.live_keys = keys;
    }

    /// Save a checkpoint of the current live `target` + `drafter` state, releasing evicted page refs back to `target`.
    pub fn save_checkpoint(
        &mut self,
        keys: &[u64],
        target: &mut InklingModel,
        drafter: Option<&Drafter>,
    ) {
        if keys.is_empty() || keys.len() != target.pos() {
            return;
        }
        self.tick += 1;
        let now = self.tick;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.keys == keys) {
            existing.last_used = now;
            if existing.drafter_snap.is_none() {
                existing.drafter_snap = drafter.map(|d| d.snapshot_prefix(keys.len()));
            }
            return;
        }
        if self.entries.len() >= self.max_entries {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                let evicted = self.entries.remove(evict_idx);
                target.release_snapshot(evicted.target_snap);
            }
        }
        let target_snap = target.snapshot_prefix();
        self.entries.push(CachedPrefix {
            keys: keys.to_vec(),
            block_hashes: compute_block_hashes(keys),
            target_snap,
            drafter_snap: drafter.map(|d| d.snapshot_prefix(keys.len())),
            last_used: now,
        });
    }

    /// Evict all saved checkpoints and release their global KV page references back to `target`.
    pub fn clear(&mut self, target: &mut InklingModel) {
        for entry in self.entries.drain(..) {
            target.release_snapshot(entry.target_snap);
        }
        self.live_keys.clear();
    }

    /// Return `(cached_entries, total_host_bytes)` excluding zero-copy shared global KV pages.
    pub fn stats(&self) -> (usize, usize) {
        let bytes: usize = self
            .entries
            .iter()
            .map(|e| {
                let d_bytes = match &e.drafter_snap {
                    Some(DrafterSnapshot::Dflash2(s)) => s.host_bytes(),
                    _ => 0,
                };
                e.target_snap.host_bytes() + d_bytes
            })
            .sum();
        (self.entries.len(), bytes)
    }
}
