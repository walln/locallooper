use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::dflash2::{Dflash2Model, Dflash2Snapshot};
use crate::dspark::{DsparkModel, DsparkSnapshot};
use crate::model::{
    InklingModel, KvMode, PromptSegment, TargetSnapshot, KV_PAGE_TOKENS, N_CACHE_SLOTS, SWA_WINDOW,
};

const DISK_MAGIC: &[u8; 8] = b"LLPCV01\0";
const DISK_VERSION: u32 = 1;
const DISK_HEADER_BYTES: usize = 96;
const MIN_PERSIST_TOKENS: usize = 64;
const SWEEP_INTERVAL_SECS: u64 = 60;

/// Default on-disk prefix cache TTL in seconds (~60 minutes).
pub const DEFAULT_PREFIX_CACHE_TTL_SECS: u64 = 3600;

/// Default hard upper bound on disk space consumed by cached prefix files (2 GiB).
pub const DEFAULT_PREFIX_CACHE_MAX_MIB: usize = 2048;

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

fn hash_bytes64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        h = mix64(h ^ w.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    for &b in chunks.remainder() {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    mix64(h ^ (data.len() as u64))
}

fn hash_keys64(keys: &[u64]) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95u64;
    for &k in keys {
        h = mix64(h ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    mix64(h ^ (keys.len() as u64))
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

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn file_identity_hash(path: &Path) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        h = mix64(h ^ hash_bytes64(name.as_bytes()));
    }
    if let Ok(meta) = fs::metadata(path) {
        h = mix64(h ^ meta.len());
        if let Ok(modified) = meta.modified() {
            if let Ok(dur) = modified.duration_since(UNIX_EPOCH) {
                h = mix64(h ^ dur.as_secs() ^ (dur.subsec_nanos() as u64));
            }
        }
    }
    h
}

/// Compute a 64-bit compatibility fingerprint tying on-disk KV checkpoints to model, KV mode, and drafter.
pub fn compute_cache_fingerprint(
    model_path: &Path,
    kv_mode: KvMode,
    drafter_name: &str,
    drafter_path: Option<&Path>,
) -> u64 {
    let mut h = hash_bytes64(DISK_MAGIC);
    h = mix64(h ^ (DISK_VERSION as u64));
    h = mix64(h ^ file_identity_hash(model_path));
    h = mix64(h ^ match kv_mode { KvMode::F16 => 1u64, KvMode::TurboQuant => 2u64 });
    h = mix64(h ^ (KV_PAGE_TOKENS as u64) ^ ((SWA_WINDOW as u64) << 16) ^ ((N_CACHE_SLOTS as u64) << 32));
    h = mix64(h ^ hash_bytes64(drafter_name.as_bytes()));
    if let Some(dp) = drafter_path {
        let resolved = if dp.is_dir() {
            dp.join("model.safetensors")
        } else {
            dp.to_path_buf()
        };
        h = mix64(h ^ file_identity_hash(&resolved));
    }
    h
}

/// Resolve the default persistent prefix cache directory (`$HOME/.cache/locallooper/prefix_cache`).
pub fn default_disk_cache_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("locallooper")
            .join("prefix_cache")
    } else {
        PathBuf::from(".locallooper_cache").join("prefix_cache")
    }
}

/// Configuration for TTL- and size-bounded on-disk prefix cache persistence.
#[derive(Debug, Clone)]
pub struct DiskCacheConfig {
    pub dir: PathBuf,
    pub ttl_secs: u64,
    pub max_bytes: u64,
    pub fingerprint: u64,
    pub kv_mode: KvMode,
    pub drafter_kind: u8,
}

/// Summary statistics for the on-disk prefix cache exposed by `/health` and logs.
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskCacheStats {
    pub enabled: bool,
    pub entries: usize,
    pub bytes: u64,
    pub ttl_secs: u64,
    pub max_bytes: u64,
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

    /// Numeric wire identifier stored in on-disk prefix cache headers.
    pub fn kind_id(&self) -> u8 {
        match self {
            Drafter::Dspark(_) => 1,
            Drafter::Dflash2(_) => 2,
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

#[derive(Clone, Copy)]
struct DiskHeader {
    kv_mode: u8,
    drafter_kind: u8,
    fingerprint: u64,
    created_unix_s: u64,
    last_accessed_unix_s: u64,
    pos: u32,
    n_keys: u32,
    n_global_pages: u32,
    k_page_bytes: u32,
    v_page_bytes: u32,
    vs_page_bytes: u32,
    conv_bytes: u32,
    swa_slots_count: u32,
    swa_half_bytes: u32,
    drafter_bytes: u32,
    payload_bytes: u64,
    payload_checksum: u64,
}

impl DiskHeader {
    fn encode(&self) -> [u8; DISK_HEADER_BYTES] {
        let mut b = [0u8; DISK_HEADER_BYTES];
        b[0..8].copy_from_slice(DISK_MAGIC);
        b[8..12].copy_from_slice(&DISK_VERSION.to_le_bytes());
        b[12] = self.kv_mode;
        b[13] = self.drafter_kind;
        b[16..24].copy_from_slice(&self.fingerprint.to_le_bytes());
        b[24..32].copy_from_slice(&self.created_unix_s.to_le_bytes());
        b[32..40].copy_from_slice(&self.last_accessed_unix_s.to_le_bytes());
        b[40..44].copy_from_slice(&self.pos.to_le_bytes());
        b[44..48].copy_from_slice(&self.n_keys.to_le_bytes());
        b[48..52].copy_from_slice(&self.n_global_pages.to_le_bytes());
        b[52..56].copy_from_slice(&self.k_page_bytes.to_le_bytes());
        b[56..60].copy_from_slice(&self.v_page_bytes.to_le_bytes());
        b[60..64].copy_from_slice(&self.vs_page_bytes.to_le_bytes());
        b[64..68].copy_from_slice(&self.conv_bytes.to_le_bytes());
        b[68..72].copy_from_slice(&self.swa_slots_count.to_le_bytes());
        b[72..76].copy_from_slice(&self.swa_half_bytes.to_le_bytes());
        b[76..80].copy_from_slice(&self.drafter_bytes.to_le_bytes());
        b[80..88].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[88..96].copy_from_slice(&self.payload_checksum.to_le_bytes());
        b
    }

    fn decode(b: &[u8; DISK_HEADER_BYTES]) -> Option<Self> {
        if &b[0..8] != DISK_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if ver != DISK_VERSION {
            return None;
        }
        Some(Self {
            kv_mode: b[12],
            drafter_kind: b[13],
            fingerprint: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            created_unix_s: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            last_accessed_unix_s: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            pos: u32::from_le_bytes(b[40..44].try_into().unwrap()),
            n_keys: u32::from_le_bytes(b[44..48].try_into().unwrap()),
            n_global_pages: u32::from_le_bytes(b[48..52].try_into().unwrap()),
            k_page_bytes: u32::from_le_bytes(b[52..56].try_into().unwrap()),
            v_page_bytes: u32::from_le_bytes(b[56..60].try_into().unwrap()),
            vs_page_bytes: u32::from_le_bytes(b[60..64].try_into().unwrap()),
            conv_bytes: u32::from_le_bytes(b[64..68].try_into().unwrap()),
            swa_slots_count: u32::from_le_bytes(b[68..72].try_into().unwrap()),
            swa_half_bytes: u32::from_le_bytes(b[72..76].try_into().unwrap()),
            drafter_bytes: u32::from_le_bytes(b[76..80].try_into().unwrap()),
            payload_bytes: u64::from_le_bytes(b[80..88].try_into().unwrap()),
            payload_checksum: u64::from_le_bytes(b[88..96].try_into().unwrap()),
        })
    }
}

struct DiskIndexEntry {
    path: PathBuf,
    keys: Vec<u64>,
    block_hashes: Vec<u64>,
    file_bytes: u64,
    last_accessed_unix_s: u64,
}

struct DiskStore {
    cfg: DiskCacheConfig,
    entries: Vec<DiskIndexEntry>,
    last_sweep_unix_s: u64,
    write_seq: u64,
}

impl DiskStore {
    fn open(cfg: DiskCacheConfig) -> Result<Self, String> {
        fs::create_dir_all(&cfg.dir)
            .map_err(|e| format!("failed to create prefix cache dir {}: {e}", cfg.dir.display()))?;
        let mut store = Self {
            cfg,
            entries: Vec::new(),
            last_sweep_unix_s: 0,
            write_seq: 0,
        };
        store.scan_and_sweep(true);
        Ok(store)
    }

    fn is_expired(&self, last_accessed: u64, now: u64) -> bool {
        self.cfg.ttl_secs == 0 || now.saturating_sub(last_accessed) >= self.cfg.ttl_secs
    }

    fn entry_path(&self, keys_hash: u64) -> PathBuf {
        self.cfg
            .dir
            .join(format!("{:016x}_{:016x}.llpc", self.cfg.fingerprint, keys_hash))
    }

    fn scan_and_sweep(&mut self, rebuild_index: bool) {
        let now = now_unix_secs();
        self.last_sweep_unix_s = now;
        let Ok(read_dir) = fs::read_dir(&self.cfg.dir) else {
            return;
        };

        let mut all_valid: Vec<(PathBuf, u64, u64)> = Vec::new();
        if rebuild_index {
            self.entries.clear();
        }
        let expected_kv = match self.cfg.kv_mode {
            KvMode::F16 => 0u8,
            KvMode::TurboQuant => 1u8,
        };

        for item in read_dir.flatten() {
            let path = item.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname.contains(".tmp.") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !fname.ends_with(".llpc") {
                continue;
            }
            let file_bytes = item.metadata().map(|m| m.len()).unwrap_or(0);
            let mut file = match File::open(&path) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let mut hdr_raw = [0u8; DISK_HEADER_BYTES];
            if file.read_exact(&mut hdr_raw).is_err() {
                let _ = fs::remove_file(&path);
                continue;
            }
            let Some(hdr) = DiskHeader::decode(&hdr_raw) else {
                let _ = fs::remove_file(&path);
                continue;
            };
            let expected_len =
                (DISK_HEADER_BYTES as u64) + (hdr.n_keys as u64) * 8 + hdr.payload_bytes;
            if hdr.pos != hdr.n_keys || file_bytes != expected_len {
                let _ = fs::remove_file(&path);
                continue;
            }
            if self.is_expired(hdr.last_accessed_unix_s, now) {
                let _ = fs::remove_file(&path);
                continue;
            }
            all_valid.push((path.clone(), file_bytes, hdr.last_accessed_unix_s));

            if rebuild_index
                && hdr.fingerprint == self.cfg.fingerprint
                && hdr.kv_mode == expected_kv
                && hdr.drafter_kind == self.cfg.drafter_kind
            {
                let mut key_bytes = vec![0u8; (hdr.n_keys as usize) * 8];
                if file.read_exact(&mut key_bytes).is_ok() {
                    let mut keys = Vec::with_capacity(hdr.n_keys as usize);
                    for chunk in key_bytes.chunks_exact(8) {
                        keys.push(u64::from_le_bytes(chunk.try_into().unwrap()));
                    }
                    let block_hashes = compute_block_hashes(&keys);
                    self.entries.push(DiskIndexEntry {
                        path,
                        keys,
                        block_hashes,
                        file_bytes,
                        last_accessed_unix_s: hdr.last_accessed_unix_s,
                    });
                }
            }
        }

        let mut total_bytes: u64 = all_valid.iter().map(|(_, b, _)| *b).sum();
        if total_bytes > self.cfg.max_bytes {
            all_valid.sort_by_key(|(_, _, ts)| *ts);
            let mut removed_paths: Vec<PathBuf> = Vec::new();
            for (path, bytes, _) in all_valid {
                if total_bytes <= self.cfg.max_bytes {
                    break;
                }
                let _ = fs::remove_file(&path);
                total_bytes = total_bytes.saturating_sub(bytes);
                removed_paths.push(path);
            }
            if !removed_paths.is_empty() {
                self.entries.retain(|e| !removed_paths.contains(&e.path));
            }
        }

        if !rebuild_index {
            let ttl_secs = self.cfg.ttl_secs;
            self.entries.retain(|e| {
                ttl_secs > 0
                    && now.saturating_sub(e.last_accessed_unix_s) < ttl_secs
                    && e.path.exists()
            });
        }
    }

    fn maybe_periodic_sweep(&mut self) {
        let now = now_unix_secs();
        if now.saturating_sub(self.last_sweep_unix_s) >= SWEEP_INTERVAL_SECS {
            self.scan_and_sweep(false);
        }
    }

    fn touch_last_accessed(&mut self, idx: usize, now: u64) {
        let path = &self.entries[idx].path;
        if let Ok(mut f) = OpenOptions::new().read(true).write(true).open(path) {
            if f.seek(SeekFrom::Start(32)).is_ok() {
                let _ = f.write_all(&now.to_le_bytes());
                let _ = f.flush();
            }
        }
        self.entries[idx].last_accessed_unix_s = now;
    }

    fn persist_entry(
        &mut self,
        keys: &[u64],
        target: &InklingModel,
        target_snap: &TargetSnapshot,
        drafter_snap: Option<&DrafterSnapshot>,
    ) {
        if self.cfg.ttl_secs == 0 || self.cfg.max_bytes == 0 || keys.len() < MIN_PERSIST_TOKENS {
            return;
        }
        let now = now_unix_secs();
        if let Some(idx) = self.entries.iter().position(|e| e.keys == keys) {
            self.touch_last_accessed(idx, now);
            self.maybe_periodic_sweep();
            return;
        }

        let (conv_bytes, swa_slots_count, swa_half_bytes, n_global_pages) =
            target.snapshot_layout_info(target_snap);
        let (k_page_bytes, v_page_bytes, vs_page_bytes) = target.kv_page_byte_sizes();
        let vs_eff = if target.kv_mode() == KvMode::TurboQuant {
            vs_page_bytes
        } else {
            0
        };
        let mut drafter_buf = Vec::new();
        let drafter_kind = match drafter_snap {
            None => 0u8,
            Some(DrafterSnapshot::Dspark(s)) => {
                s.encode_bytes(&mut drafter_buf);
                1u8
            }
            Some(DrafterSnapshot::Dflash2(s)) => {
                s.encode_bytes(&mut drafter_buf);
                2u8
            }
        };
        let target_payload_est = conv_bytes
            + swa_slots_count * 2 * swa_half_bytes
            + n_global_pages * (k_page_bytes + v_page_bytes + vs_eff);
        let total_file_est = (DISK_HEADER_BYTES + keys.len() * 8 + target_payload_est + drafter_buf.len()) as u64;
        if total_file_est > self.cfg.max_bytes {
            return;
        }

        let mut payload = Vec::with_capacity(target_payload_est + drafter_buf.len());
        target.encode_snapshot_payload(target_snap, &mut payload);
        payload.extend_from_slice(&drafter_buf);
        let payload_checksum = hash_bytes64(&payload);

        let hdr = DiskHeader {
            kv_mode: match target.kv_mode() {
                KvMode::F16 => 0,
                KvMode::TurboQuant => 1,
            },
            drafter_kind,
            fingerprint: self.cfg.fingerprint,
            created_unix_s: now,
            last_accessed_unix_s: now,
            pos: target_snap.pos as u32,
            n_keys: keys.len() as u32,
            n_global_pages: n_global_pages as u32,
            k_page_bytes: k_page_bytes as u32,
            v_page_bytes: v_page_bytes as u32,
            vs_page_bytes: vs_page_bytes as u32,
            conv_bytes: conv_bytes as u32,
            swa_slots_count: swa_slots_count as u32,
            swa_half_bytes: swa_half_bytes as u32,
            drafter_bytes: drafter_buf.len() as u32,
            payload_bytes: payload.len() as u64,
            payload_checksum,
        };

        let keys_hash = hash_keys64(keys);
        let final_path = self.entry_path(keys_hash);
        self.write_seq += 1;
        let tmp_path = self.cfg.dir.join(format!(
            "{:016x}_{:016x}.tmp.{}.{}",
            self.cfg.fingerprint,
            keys_hash,
            std::process::id(),
            self.write_seq
        ));

        let write_res: Result<(), String> = (|| {
            let mut f = File::create(&tmp_path).map_err(|e| e.to_string())?;
            f.write_all(&hdr.encode()).map_err(|e| e.to_string())?;
            let mut key_bytes = Vec::with_capacity(keys.len() * 8);
            for &k in keys {
                key_bytes.extend_from_slice(&k.to_le_bytes());
            }
            f.write_all(&key_bytes).map_err(|e| e.to_string())?;
            f.write_all(&payload).map_err(|e| e.to_string())?;
            f.flush().map_err(|e| e.to_string())?;
            drop(f);
            fs::rename(&tmp_path, &final_path).map_err(|e| e.to_string())?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            eprintln!("prefix disk cache write failed: {err}");
            return;
        }

        let file_bytes = (DISK_HEADER_BYTES + keys.len() * 8 + payload.len()) as u64;
        self.entries.retain(|e| e.path != final_path);
        self.entries.push(DiskIndexEntry {
            path: final_path,
            keys: keys.to_vec(),
            block_hashes: compute_block_hashes(keys),
            file_bytes,
            last_accessed_unix_s: now,
        });

        let cur_bytes: u64 = self.entries.iter().map(|e| e.file_bytes).sum();
        if cur_bytes > self.cfg.max_bytes {
            self.scan_and_sweep(false);
        } else {
            self.maybe_periodic_sweep();
        }
    }

    fn load_entry(
        &mut self,
        idx: usize,
        target: &mut InklingModel,
    ) -> Result<(TargetSnapshot, Option<DrafterSnapshot>), String> {
        let path = self.entries[idx].path.clone();
        let mut file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr_raw = [0u8; DISK_HEADER_BYTES];
        file.read_exact(&mut hdr_raw)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        let hdr = DiskHeader::decode(&hdr_raw)
            .ok_or_else(|| format!("corrupt header in {}", path.display()))?;

        let now = now_unix_secs();
        if self.is_expired(hdr.last_accessed_unix_s, now) {
            return Err("disk cache entry expired".to_string());
        }
        let expected_kv = match target.kv_mode() {
            KvMode::F16 => 0u8,
            KvMode::TurboQuant => 1u8,
        };
        if hdr.fingerprint != self.cfg.fingerprint || hdr.kv_mode != expected_kv {
            return Err("disk cache fingerprint mismatch".to_string());
        }
        let (kb, vb, sb) = target.kv_page_byte_sizes();
        if hdr.k_page_bytes as usize != kb
            || hdr.v_page_bytes as usize != vb
            || hdr.vs_page_bytes as usize != sb
        {
            return Err("disk cache page geometry mismatch".to_string());
        }

        let keys_len_bytes = (hdr.n_keys as u64) * 8;
        file.seek(SeekFrom::Start((DISK_HEADER_BYTES as u64) + keys_len_bytes))
            .map_err(|e| format!("seek payload {}: {e}", path.display()))?;
        let mut payload = vec![0u8; hdr.payload_bytes as usize];
        file.read_exact(&mut payload)
            .map_err(|e| format!("read payload {}: {e}", path.display()))?;
        if hash_bytes64(&payload) != hdr.payload_checksum {
            return Err("disk cache payload checksum mismatch".to_string());
        }

        let (target_snap, consumed) = target.decode_snapshot_payload(
            hdr.pos as usize,
            hdr.conv_bytes as usize,
            hdr.swa_slots_count as usize,
            hdr.swa_half_bytes as usize,
            hdr.n_global_pages as usize,
            &payload,
        )?;
        let drafter_slice = &payload[consumed..];
        if drafter_slice.len() != hdr.drafter_bytes as usize {
            target.release_snapshot(target_snap);
            return Err("disk cache drafter payload size mismatch".to_string());
        }
        let drafter_snap = match hdr.drafter_kind {
            0 => None,
            1 => match DsparkSnapshot::decode_bytes(drafter_slice) {
                Ok(s) => Some(DrafterSnapshot::Dspark(s)),
                Err(e) => {
                    target.release_snapshot(target_snap);
                    return Err(e);
                }
            },
            2 => match Dflash2Snapshot::decode_bytes(drafter_slice) {
                Ok(s) => Some(DrafterSnapshot::Dflash2(s)),
                Err(e) => {
                    target.release_snapshot(target_snap);
                    return Err(e);
                }
            },
            other => {
                target.release_snapshot(target_snap);
                return Err(format!("unknown drafter kind {other}"));
            }
        };

        self.touch_last_accessed(idx, now);
        Ok((target_snap, drafter_snap))
    }

    fn remove_entry(&mut self, idx: usize) {
        let entry = self.entries.remove(idx);
        let _ = fs::remove_file(&entry.path);
    }

    fn stats(&self) -> DiskCacheStats {
        let bytes: u64 = self.entries.iter().map(|e| e.file_bytes).sum();
        DiskCacheStats {
            enabled: true,
            entries: self.entries.len(),
            bytes,
            ttl_secs: self.cfg.ttl_secs,
            max_bytes: self.cfg.max_bytes,
        }
    }
}

struct CachedPrefix {
    keys: Vec<u64>,
    block_hashes: Vec<u64>,
    target_snap: TargetSnapshot,
    drafter_snap: Option<DrafterSnapshot>,
    last_used: u64,
}

/// Multi-checkpoint prefix cache with 32-token content-addressed block hashing, zero-copy shared KV pages, and optional TTL-bounded disk persistence.
pub struct PrefixCache {
    live_keys: Vec<u64>,
    entries: Vec<CachedPrefix>,
    max_entries: usize,
    tick: u64,
    disk: Option<DiskStore>,
}

impl PrefixCache {
    /// Create an in-RAM-only prefix cache retaining up to `max_entries` saved checkpoints.
    pub fn new(max_entries: usize) -> Self {
        Self {
            live_keys: Vec::new(),
            entries: Vec::new(),
            max_entries: max_entries.max(1),
            tick: 0,
            disk: None,
        }
    }

    /// Create a prefix cache backed by a TTL- and size-bounded on-disk store.
    pub fn with_disk(max_entries: usize, disk_cfg: DiskCacheConfig) -> Result<Self, String> {
        let disk = if disk_cfg.ttl_secs > 0 && disk_cfg.max_bytes > 0 {
            Some(DiskStore::open(disk_cfg)?)
        } else {
            None
        };
        Ok(Self {
            live_keys: Vec::new(),
            entries: Vec::new(),
            max_entries: max_entries.max(1),
            tick: 0,
            disk,
        })
    }

    /// Prepare `target` and optional `drafter` for `prompt_keys`, returning the number of cached positions reused.
    pub fn restore_longest_prefix(
        &mut self,
        target: &mut InklingModel,
        mut drafter: Option<&mut Drafter>,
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
        let mut best_ram_idx: Option<usize> = None;
        let mut best_ram_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.keys.len();
            if len <= best_ram_len || len > max_reuse {
                continue;
            }
            if !entry.block_hashes.is_empty()
                && prompt_hashes.get(..entry.block_hashes.len())
                    != Some(entry.block_hashes.as_slice())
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
            best_ram_len = len;
            best_ram_idx = Some(idx);
        }

        if let Some(ref mut disk) = self.disk {
            let now = now_unix_secs();
            let mut candidates: Vec<(usize, usize)> = Vec::new();
            let mut expired_indices: Vec<usize> = Vec::new();
            for (idx, entry) in disk.entries.iter().enumerate() {
                if disk.is_expired(entry.last_accessed_unix_s, now) {
                    expired_indices.push(idx);
                    continue;
                }
                let len = entry.keys.len();
                if len <= best_ram_len || len > max_reuse {
                    continue;
                }
                if !entry.block_hashes.is_empty()
                    && prompt_hashes.get(..entry.block_hashes.len())
                        != Some(entry.block_hashes.as_slice())
                {
                    continue;
                }
                if !prompt_keys.starts_with(&entry.keys) {
                    continue;
                }
                candidates.push((idx, len));
            }
            candidates.sort_by(|a, b| b.1.cmp(&a.1));

            let mut loaded: Option<(Vec<u64>, Vec<u64>, TargetSnapshot, Option<DrafterSnapshot>)> =
                None;
            for (d_idx, _) in candidates {
                match disk.load_entry(d_idx, target) {
                    Ok((tsnap, dsnap)) => {
                        let d_ok = match (&drafter, &dsnap) {
                            (Some(d), Some(s)) => d.matches_snapshot(s),
                            (None, _) => true,
                            (Some(_), None) => false,
                        };
                        if !d_ok {
                            target.release_snapshot(tsnap);
                            continue;
                        }
                        let keys = disk.entries[d_idx].keys.clone();
                        let bhashes = disk.entries[d_idx].block_hashes.clone();
                        loaded = Some((keys, bhashes, tsnap, dsnap));
                        break;
                    }
                    Err(_) => {
                        expired_indices.push(d_idx);
                    }
                }
            }

            if !expired_indices.is_empty() {
                expired_indices.sort_unstable();
                expired_indices.dedup();
                for idx in expired_indices.into_iter().rev() {
                    if idx < disk.entries.len() {
                        disk.remove_entry(idx);
                    }
                }
            }

            if let Some((keys, block_hashes, target_snap, drafter_snap)) = loaded {
                let reused_len = keys.len();
                target.restore_prefix(&target_snap);
                if let (Some(d), Some(ref dsnap)) = (drafter.as_deref_mut(), &drafter_snap) {
                    if let Err(err) = d.restore_prefix(target, dsnap) {
                        eprintln!("drafter disk prefix restore error: {err}");
                        target.release_snapshot(target_snap);
                        target.reset();
                        self.live_keys.clear();
                        return 0;
                    }
                }
                self.promote_ram_entry(keys.clone(), block_hashes, target_snap, drafter_snap, target);
                self.live_keys = keys;
                return reused_len;
            }
        }

        if let Some(idx) = best_ram_idx {
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            if let Some(ref mut disk) = self.disk {
                let ram_keys = &self.entries[idx].keys;
                if let Some(d_idx) = disk.entries.iter().position(|e| e.keys == *ram_keys) {
                    let now = now_unix_secs();
                    if now.saturating_sub(disk.entries[d_idx].last_accessed_unix_s) >= 1 {
                        disk.touch_last_accessed(d_idx, now);
                    }
                }
            }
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
            return best_ram_len;
        }

        target.reset();
        self.live_keys.clear();
        0
    }

    fn promote_ram_entry(
        &mut self,
        keys: Vec<u64>,
        block_hashes: Vec<u64>,
        target_snap: TargetSnapshot,
        drafter_snap: Option<DrafterSnapshot>,
        target: &mut InklingModel,
    ) {
        self.tick += 1;
        let now = self.tick;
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
        self.entries.push(CachedPrefix {
            keys,
            block_hashes,
            target_snap,
            drafter_snap,
            last_used: now,
        });
    }

    /// Record the currently live key sequence committed in `target` (and optional `drafter`).
    pub fn set_live_keys(&mut self, keys: Vec<u64>) {
        self.live_keys = keys;
    }

    /// Save a checkpoint of the current live `target` + `drafter` state in RAM and (when enabled) on disk.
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
        if let Some(existing_idx) = self.entries.iter().position(|e| e.keys == keys) {
            self.entries[existing_idx].last_used = now;
            if self.entries[existing_idx].drafter_snap.is_none() {
                self.entries[existing_idx].drafter_snap =
                    drafter.map(|d| d.snapshot_prefix(keys.len()));
            }
            if let Some(ref mut disk) = self.disk {
                let e = &self.entries[existing_idx];
                disk.persist_entry(keys, target, &e.target_snap, e.drafter_snap.as_ref());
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
        let drafter_snap = drafter.map(|d| d.snapshot_prefix(keys.len()));
        if let Some(ref mut disk) = self.disk {
            disk.persist_entry(keys, target, &target_snap, drafter_snap.as_ref());
        }
        self.entries.push(CachedPrefix {
            keys: keys.to_vec(),
            block_hashes: compute_block_hashes(keys),
            target_snap,
            drafter_snap,
            last_used: now,
        });
    }

    /// Trigger an immediate TTL expiry and disk-cap sweep on the persistent cache directory.
    pub fn sweep_disk(&mut self) {
        if let Some(ref mut disk) = self.disk {
            disk.scan_and_sweep(false);
        }
    }

    /// Evict all saved in-RAM checkpoints and release their global KV page references back to `target`.
    pub fn clear(&mut self, target: &mut InklingModel) {
        for entry in self.entries.drain(..) {
            target.release_snapshot(entry.target_snap);
        }
        self.live_keys.clear();
    }

    /// Return `(cached_ram_entries, total_host_bytes)` excluding zero-copy shared global KV pages.
    pub fn stats(&self) -> (usize, usize) {
        let bytes: usize = self
            .entries
            .iter()
            .map(|e| {
                let d_bytes = match &e.drafter_snap {
                    Some(DrafterSnapshot::Dflash2(s)) => s.host_bytes(),
                    Some(DrafterSnapshot::Dspark(s)) => s.host_bytes(),
                    None => 0,
                };
                e.target_snap.host_bytes() + d_bytes
            })
            .sum();
        (self.entries.len(), bytes)
    }

    /// Return on-disk prefix cache statistics (`enabled`, `entries`, `bytes`, `ttl_secs`, `max_bytes`).
    pub fn disk_stats(&self) -> DiskCacheStats {
        match &self.disk {
            Some(d) => d.stats(),
            None => DiskCacheStats::default(),
        }
    }
}
