use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

use crate::gguf::GgufFile;
use crate::metal::{MetalBuffer, MetalContext};

const PACK_MAGIC: &[u8; 8] = b"LLXP0001";
const PAGE_SIZE: usize = 16384;
const N_LAYERS: usize = 24;
const N_EXPERTS: usize = 128;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn enable_nocache(file: &File) {
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

fn pread_exact(fd: i32, mut dst: *mut u8, mut len: usize, mut off: u64) -> Result<(), String> {
    while len > 0 {
        let n = unsafe { libc::pread(fd, dst as *mut libc::c_void, len, off as libc::off_t) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("pread failed at offset {off}: {err}"));
        }
        if n == 0 {
            return Err(format!("unexpected EOF in pread at offset {off}"));
        }
        let read = n as usize;
        unsafe {
            dst = dst.add(read);
        }
        len -= read;
        off += read as u64;
    }
    Ok(())
}

/// Summary statistics returned by `pack_experts`.
#[derive(Debug, Clone, Copy)]
pub struct PackStats {
    pub total_bytes: u64,
    pub experts_written: usize,
    pub elapsed_seconds: f64,
}

/// Write a 16 KiB-page-aligned sidecar file packing each `(layer, expert)` pair contiguously.
pub fn pack_experts(gguf_path: &Path, out_path: &Path) -> Result<PackStats, String> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(gguf_path)?;

    let mut entries = Vec::with_capacity(N_LAYERS);
    let mut cur_off = PAGE_SIZE as u64;
    for ip in 0..N_LAYERS {
        let t_gu = gguf.tensor(&format!("blk.{ip}.ffn_gate_up_exps.weight"))?;
        let t_dn = gguf.tensor(&format!("blk.{ip}.ffn_down_exps.weight"))?;
        let gu_bytes = t_gu.expert_bytes();
        let dn_bytes = t_dn.expert_bytes();
        let slot_bytes = align_up(gu_bytes + dn_bytes, PAGE_SIZE);
        entries.push((t_gu.abs_offset, t_dn.abs_offset, gu_bytes, dn_bytes, slot_bytes, cur_off));
        cur_off += (slot_bytes as u64) * (N_EXPERTS as u64);
    }

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

    let mut header = vec![0u8; PAGE_SIZE];
    header[0..8].copy_from_slice(PACK_MAGIC);
    header[8..12].copy_from_slice(&(N_LAYERS as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(N_EXPERTS as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
    for (ip, &(_, _, gu_b, dn_b, slot_b, layer_off)) in entries.iter().enumerate() {
        let base = 32 + ip * 32;
        header[base..base + 8].copy_from_slice(&(gu_b as u64).to_le_bytes());
        header[base + 8..base + 16].copy_from_slice(&(dn_b as u64).to_le_bytes());
        header[base + 16..base + 24].copy_from_slice(&(slot_b as u64).to_le_bytes());
        header[base + 24..base + 32].copy_from_slice(&layer_off.to_le_bytes());
    }
    writer
        .write_all(&header)
        .map_err(|e| format!("failed to write pack header: {e}"))?;

    let mmap = gguf.mmap();
    let pad_buf = vec![0u8; PAGE_SIZE];
    for &(gu_off, dn_off, gu_b, dn_b, slot_b, _) in &entries {
        let pad = slot_b - (gu_b + dn_b);
        for e in 0..N_EXPERTS {
            let g0 = gu_off + e * gu_b;
            let d0 = dn_off + e * dn_b;
            writer
                .write_all(&mmap[g0..g0 + gu_b])
                .map_err(|err| format!("failed to write gate_up expert {e}: {err}"))?;
            writer
                .write_all(&mmap[d0..d0 + dn_b])
                .map_err(|err| format!("failed to write down expert {e}: {err}"))?;
            if pad > 0 {
                writer
                    .write_all(&pad_buf[..pad])
                    .map_err(|err| format!("failed to write padding: {err}"))?;
            }
        }
    }
    writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {e}", out_path.display()))?;

    Ok(PackStats {
        total_bytes: cur_off,
        experts_written: N_LAYERS * N_EXPERTS,
        elapsed_seconds: t0.elapsed().as_secs_f64(),
    })
}

#[derive(Clone, Copy)]
struct LayerDiskLayout {
    gu_bytes: usize,
    dn_bytes: usize,
    gguf_gu_off: u64,
    gguf_dn_off: u64,
    pack_layer_off: u64,
    pack_slot_bytes: usize,
}

/// Live cache counters and memory geometry for budgeted SSD expert streaming.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertStoreStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub pinned_layers: usize,
    pub dynamic_slots: usize,
    pub slab_bytes: usize,
    pub packed: bool,
}

#[derive(Clone, Copy)]
struct RawPtrSend(*mut u8);

unsafe impl Send for RawPtrSend {}
unsafe impl Sync for RawPtrSend {}

impl RawPtrSend {
    fn ptr(self) -> *mut u8 {
        self.0
    }
}

/// Fixed-budget GPU slab and `F_NOCACHE` `pread` LRU cache for Inkling-2 MoE experts.
pub struct ExpertStore {
    file: File,
    is_packed: bool,
    layouts: Vec<LayerDiskLayout>,
    slab_buf: MetalBuffer,
    slot_stride: usize,
    down_offset: usize,
    pinned_base_slot: [Option<usize>; N_LAYERS],
    dyn_start_slot: usize,
    slot_of: Vec<[i32; N_EXPERTS]>,
    slot_owner: Vec<Option<(u8, u8)>>,
    slot_stamp: Vec<u64>,
    tick: u64,
    stats: ExpertStoreStats,
}

impl ExpertStore {
    /// Allocate a budgeted GPU expert slab, pin looped core layers first, and open `F_NOCACHE` storage.
    pub fn open(
        ctx: &MetalContext,
        gguf: &GgufFile,
        gguf_path: &Path,
        pack_path: Option<&Path>,
        expert_budget_bytes: usize,
    ) -> Result<Self, String> {
        let mut layouts = Vec::with_capacity(N_LAYERS);
        let mut max_gu = 0usize;
        let mut max_dn = 0usize;
        for ip in 0..N_LAYERS {
            let t_gu = gguf.tensor(&format!("blk.{ip}.ffn_gate_up_exps.weight"))?;
            let t_dn = gguf.tensor(&format!("blk.{ip}.ffn_down_exps.weight"))?;
            let gu_bytes = t_gu.expert_bytes();
            let dn_bytes = t_dn.expert_bytes();
            max_gu = max_gu.max(gu_bytes);
            max_dn = max_dn.max(dn_bytes);
            layouts.push(LayerDiskLayout {
                gu_bytes,
                dn_bytes,
                gguf_gu_off: t_gu.abs_offset as u64,
                gguf_dn_off: t_dn.abs_offset as u64,
                pack_layer_off: 0,
                pack_slot_bytes: 0,
            });
        }

        let (file, is_packed) = if let Some(pp) = pack_path {
            let mut f = File::open(pp)
                .map_err(|e| format!("failed to open pack file {}: {e}", pp.display()))?;
            let mut hdr = vec![0u8; PAGE_SIZE];
            f.read_exact(&mut hdr)
                .map_err(|e| format!("failed to read pack header: {e}"))?;
            if &hdr[0..8] != PACK_MAGIC {
                return Err(format!("invalid pack magic in {}", pp.display()));
            }
            let nl = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let ne = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            if nl != N_LAYERS || ne != N_EXPERTS {
                return Err(format!("pack geometry mismatch ({nl}x{ne})"));
            }
            for (ip, lay) in layouts.iter_mut().enumerate() {
                let base = 32 + ip * 32;
                let gu_b = u64::from_le_bytes(hdr[base..base + 8].try_into().unwrap()) as usize;
                let dn_b = u64::from_le_bytes(hdr[base + 8..base + 16].try_into().unwrap()) as usize;
                let slot_b = u64::from_le_bytes(hdr[base + 16..base + 24].try_into().unwrap()) as usize;
                let l_off = u64::from_le_bytes(hdr[base + 24..base + 32].try_into().unwrap());
                if gu_b != lay.gu_bytes || dn_b != lay.dn_bytes {
                    return Err(format!("pack tensor size mismatch at layer {ip}"));
                }
                lay.pack_slot_bytes = slot_b;
                lay.pack_layer_off = l_off;
            }
            let _ = f.seek(SeekFrom::Start(0));
            enable_nocache(&f);
            (f, true)
        } else {
            let f = File::open(gguf_path)
                .map_err(|e| format!("failed to open {}: {e}", gguf_path.display()))?;
            enable_nocache(&f);
            (f, false)
        };

        let down_offset = align_up(max_gu, 64);
        let slot_stride = align_up(down_offset + max_dn, PAGE_SIZE);
        let total_experts = N_LAYERS * N_EXPERTS;
        let max_slots = (expert_budget_bytes / slot_stride).clamp(16, total_experts);
        let slab_bytes = max_slots * slot_stride;
        let slab_buf = ctx.alloc_shared(slab_bytes)?;

        let pin_order: [usize; N_LAYERS] = [
            6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23,
        ];
        let mut pinned_base_slot = [None; N_LAYERS];
        let mut used_slots = 0usize;
        let mut pinned_layers = 0usize;
        for &ip in &pin_order {
            let remaining_after = max_slots.saturating_sub(used_slots + N_EXPERTS);
            let is_last_layer = pinned_layers + 1 == N_LAYERS;
            if used_slots + N_EXPERTS <= max_slots && (is_last_layer || remaining_after >= 32) {
                pinned_base_slot[ip] = Some(used_slots);
                used_slots += N_EXPERTS;
                pinned_layers += 1;
            }
        }
        let dyn_start_slot = used_slots;
        let dyn_count = max_slots - dyn_start_slot;

        let mut store = Self {
            file,
            is_packed,
            layouts,
            slab_buf,
            slot_stride,
            down_offset,
            pinned_base_slot,
            dyn_start_slot,
            slot_of: vec![[-1i32; N_EXPERTS]; N_LAYERS],
            slot_owner: vec![None; dyn_count],
            slot_stamp: vec![0u64; dyn_count],
            tick: 1,
            stats: ExpertStoreStats {
                hits: 0,
                misses: 0,
                bytes_read: 0,
                pinned_layers,
                dynamic_slots: dyn_count,
                slab_bytes,
                packed: is_packed,
            },
        };

        for ip in 0..N_LAYERS {
            if let Some(base) = store.pinned_base_slot[ip] {
                store.preload_pinned_layer(ip, base)?;
            }
        }
        Ok(store)
    }

    fn preload_pinned_layer(&mut self, ip: usize, base_slot: usize) -> Result<(), String> {
        let fd = self.file.as_raw_fd();
        let lay = self.layouts[ip];
        let is_packed = self.is_packed;
        let slot_stride = self.slot_stride;
        let down_offset = self.down_offset;
        let base_ptr = RawPtrSend(self.slab_buf.as_mut_slice::<u8>().as_mut_ptr());

        let n_threads = 4usize;
        let per = (N_EXPERTS + n_threads - 1) / n_threads;
        let mut results: Vec<Result<(), String>> = vec![Ok(()); n_threads];
        std::thread::scope(|scope| {
            for (tid, res_slot) in results.iter_mut().enumerate() {
                let e0 = tid * per;
                let e1 = (e0 + per).min(N_EXPERTS);
                let ptr_wrap = base_ptr;
                scope.spawn(move || {
                    for e in e0..e1 {
                        let dst = unsafe { ptr_wrap.ptr().add((base_slot + e) * slot_stride) };
                        if let Err(err) = read_expert_into(fd, is_packed, lay, e, dst, down_offset) {
                            *res_slot = Err(err);
                            return;
                        }
                    }
                });
            }
        });
        for r in results {
            r?;
        }
        for e in 0..N_EXPERTS {
            self.slot_of[ip][e] = (base_slot + e) as i32;
        }
        Ok(())
    }

    /// Return the GPU byte offset of a fully pinned layer inside `slab_buf()`, or `None` if streamed.
    pub fn pinned_layer_offset(&self, ip: usize) -> Option<usize> {
        self.pinned_base_slot[ip].map(|base| base * self.slot_stride)
    }

    /// Ensure the 8 selected experts for layer `ip` are resident in `slab_buf()`, returning their slot indices.
    pub fn ensure_experts(&mut self, ip: usize, expert_ids: &[u32; 8]) -> Result<[u32; 8], String> {
        if let Some(base) = self.pinned_base_slot[ip] {
            let mut out = [0u32; 8];
            for i in 0..8 {
                out[i] = (base + expert_ids[i] as usize) as u32;
            }
            self.stats.hits += 8;
            return Ok(out);
        }

        self.tick += 1;
        let cur_tick = self.tick;
        let mut out = [0u32; 8];
        let mut misses: Vec<(usize, usize, usize)> = Vec::with_capacity(8);

        for i in 0..8 {
            let e = expert_ids[i] as usize;
            let s = self.slot_of[ip][e];
            if s >= 0 {
                let slot = s as usize;
                self.slot_stamp[slot - self.dyn_start_slot] = cur_tick;
                out[i] = slot as u32;
                self.stats.hits += 1;
            }
        }

        for i in 0..8 {
            let e = expert_ids[i] as usize;
            let s = self.slot_of[ip][e];
            if s >= 0 {
                out[i] = s as u32;
                continue;
            }
            let dyn_idx = self.pick_lru_slot(cur_tick);
            if let Some((old_ip, old_e)) = self.slot_owner[dyn_idx] {
                self.slot_of[old_ip as usize][old_e as usize] = -1;
            }
            let abs_slot = self.dyn_start_slot + dyn_idx;
            self.slot_owner[dyn_idx] = Some((ip as u8, e as u8));
            self.slot_stamp[dyn_idx] = cur_tick;
            self.slot_of[ip][e] = abs_slot as i32;
            out[i] = abs_slot as u32;
            misses.push((i, e, abs_slot));
            self.stats.misses += 1;
        }

        if !misses.is_empty() {
            let fd = self.file.as_raw_fd();
            let lay = self.layouts[ip];
            let is_packed = self.is_packed;
            let slot_stride = self.slot_stride;
            let down_offset = self.down_offset;
            let base_ptr = RawPtrSend(self.slab_buf.as_mut_slice::<u8>().as_mut_ptr());

            let per_read = (lay.gu_bytes + lay.dn_bytes) as u64;
            self.stats.bytes_read += per_read * (misses.len() as u64);

            if misses.len() == 1 {
                let (_, e, abs_slot) = misses[0];
                let dst = unsafe { base_ptr.0.add(abs_slot * slot_stride) };
                read_expert_into(fd, is_packed, lay, e, dst, down_offset)?;
            } else {
                let mut errs: Vec<Result<(), String>> = vec![Ok(()); misses.len()];
                std::thread::scope(|scope| {
                    for (&(_, e, abs_slot), err_slot) in misses.iter().zip(errs.iter_mut()) {
                        let ptr_wrap = base_ptr;
                        scope.spawn(move || {
                            let dst = unsafe { ptr_wrap.ptr().add(abs_slot * slot_stride) };
                            *err_slot = read_expert_into(fd, is_packed, lay, e, dst, down_offset);
                        });
                    }
                });
                for r in errs {
                    r?;
                }
            }
        }
        Ok(out)
    }

    fn pick_lru_slot(&self, protected_tick: u64) -> usize {
        let mut best_idx = 0usize;
        let mut best_stamp = u64::MAX;
        for (idx, &stamp) in self.slot_stamp.iter().enumerate() {
            if stamp == protected_tick {
                continue;
            }
            if stamp == 0 {
                return idx;
            }
            if stamp < best_stamp {
                best_stamp = stamp;
                best_idx = idx;
            }
        }
        best_idx
    }

    /// Return the GPU slab buffer holding all pinned and dynamic expert slots.
    pub fn slab_buf(&self) -> &MetalBuffer {
        &self.slab_buf
    }

    /// Return the byte stride between consecutive slots in `slab_buf()`.
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    /// Return the byte offset of `ffn_down` inside each slot.
    pub fn down_offset(&self) -> usize {
        self.down_offset
    }

    /// Return current hit/miss counters and memory geometry.
    pub fn stats(&self) -> ExpertStoreStats {
        self.stats
    }

    /// Reset runtime hit/miss/byte counters while keeping cached experts resident.
    #[allow(dead_code)]
    pub fn reset_stats(&mut self) {
        self.stats.hits = 0;
        self.stats.misses = 0;
        self.stats.bytes_read = 0;
    }
}

fn read_expert_into(
    fd: i32,
    is_packed: bool,
    lay: LayerDiskLayout,
    expert: usize,
    dst: *mut u8,
    down_offset: usize,
) -> Result<(), String> {
    if is_packed {
        let file_off = lay.pack_layer_off + (expert as u64) * (lay.pack_slot_bytes as u64);
        if down_offset == lay.gu_bytes {
            pread_exact(fd, dst, lay.gu_bytes + lay.dn_bytes, file_off)
        } else {
            pread_exact(fd, dst, lay.gu_bytes, file_off)?;
            pread_exact(
                fd,
                unsafe { dst.add(down_offset) },
                lay.dn_bytes,
                file_off + (lay.gu_bytes as u64),
            )
        }
    } else {
        let gu_off = lay.gguf_gu_off + (expert as u64) * (lay.gu_bytes as u64);
        let dn_off = lay.gguf_dn_off + (expert as u64) * (lay.dn_bytes as u64);
        pread_exact(fd, dst, lay.gu_bytes, gu_off)?;
        pread_exact(fd, unsafe { dst.add(down_offset) }, lay.dn_bytes, dn_off)
    }
}
