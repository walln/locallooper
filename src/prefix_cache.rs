use crate::dflash2::{Dflash2Model, Dflash2Snapshot};
use crate::dspark::{DsparkModel, DsparkSnapshot};
use crate::model::{InklingModel, PromptSegment, TargetSnapshot};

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
        &self,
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
        &self,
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

    /// Capture a prefix checkpoint of the drafter's context KV state at `pos`.
    pub fn snapshot_prefix(&self, pos: usize) -> DrafterSnapshot {
        match self {
            Drafter::Dspark(m) => DrafterSnapshot::Dspark(m.snapshot_prefix(pos)),
            Drafter::Dflash2(m) => DrafterSnapshot::Dflash2(m.snapshot_prefix(pos)),
        }
    }

    /// Restore the drafter's context KV state from a matching snapshot.
    pub fn restore_prefix(&mut self, snap: &DrafterSnapshot) -> bool {
        match (self, snap) {
            (Drafter::Dspark(m), DrafterSnapshot::Dspark(s)) => {
                m.restore_prefix(s);
                true
            }
            (Drafter::Dflash2(m), DrafterSnapshot::Dflash2(s)) => {
                m.restore_prefix(s);
                true
            }
            _ => false,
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
    target_snap: TargetSnapshot,
    drafter_snap: Option<DrafterSnapshot>,
    last_used: u64,
}

/// Multi-checkpoint prefix KV and recurrent-conv cache with zero-copy live-prefix reuse.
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

        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.keys.len();
            if len > best_len && len <= max_reuse && prompt_keys.starts_with(&entry.keys) {
                if let Some(ref d) = drafter {
                    match &entry.drafter_snap {
                        Some(snap) if d.matches_snapshot(snap) => {}
                        _ => continue,
                    }
                }
                best_len = len;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            target.restore_prefix(&self.entries[idx].target_snap);
            if let (Some(d), Some(ref dsnap)) = (drafter, &self.entries[idx].drafter_snap) {
                let _ = d.restore_prefix(dsnap);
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

    /// Save a checkpoint of the current live `target` + `drafter` state for future prefix hits.
    pub fn save_checkpoint(
        &mut self,
        keys: &[u64],
        target: &InklingModel,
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
                self.entries.remove(evict_idx);
            }
        }
        self.entries.push(CachedPrefix {
            keys: keys.to_vec(),
            target_snap: target.snapshot_prefix(),
            drafter_snap: drafter.map(|d| d.snapshot_prefix(keys.len())),
            last_used: now,
        });
    }
}
