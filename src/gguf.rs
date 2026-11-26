use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8E4M3 = 43,
}

impl GgmlType {
    /// Convert a raw GGML type identifier from a GGUF tensor header.
    pub fn from_u32(id: u32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            39 => Ok(Self::Mxfp4),
            40 => Ok(Self::Nvfp4),
            41 => Ok(Self::Q1_0),
            42 => Ok(Self::Q2_0),
            43 => Ok(Self::F8E4M3),
            other => Err(format!("unsupported GGML type id {other}")),
        }
    }

    /// Return `(elements_per_block, bytes_per_block)` for this quantization format.
    pub fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::Bf16 | Self::I16 => (1, 2),
            Self::I8 | Self::F8E4M3 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq4Nl => (32, 18),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::Iq1M => (256, 56),
            Self::Tq1_0 => (256, 54),
            Self::Tq2_0 => (256, 66),
            Self::Mxfp4 => (32, 17),
            Self::Nvfp4 => (64, 36),
            Self::Q1_0 => (128, 18),
            Self::Q2_0 => (64, 18),
        }
    }

    /// Compute the exact byte size of a contiguous tensor with GGML dimensions `dims`.
    pub fn tensor_bytes(self, dims: &[usize]) -> Result<usize, String> {
        let (block_elems, block_bytes) = self.block_layout();
        let row_width = *dims.first().ok_or_else(|| "empty tensor dims".to_string())?;
        if row_width % block_elems != 0 {
            return Err(format!(
                "row width {row_width} not divisible by block size {block_elems} for {self:?}"
            ));
        }
        let total_elems = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| "tensor element count overflow".to_string())?;
        (total_elems / block_elems)
            .checked_mul(block_bytes)
            .ok_or_else(|| "tensor byte size overflow".to_string())
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
    SkippedArray { elem_type: u32, count: usize, data_pos: usize },
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dims: [usize; 4],
    pub ndims: usize,
    pub ggml_type: GgmlType,
    pub rel_offset: usize,
    pub abs_offset: usize,
    pub nbytes: usize,
}

impl TensorMeta {
    /// Return the row stride in bytes along dimension 0.
    pub fn row_bytes(&self) -> usize {
        let (block_elems, block_bytes) = self.ggml_type.block_layout();
        (self.dims[0] / block_elems) * block_bytes
    }

    /// Return the stride in bytes for one expert slice along dimension 2.
    pub fn expert_bytes(&self) -> usize {
        self.row_bytes() * self.dims[1]
    }
}

/// Memory-mapped GGUF v2/v3 file with parsed metadata and validated tensor index.
#[allow(dead_code)]
pub struct GgufFile {
    mmap: Arc<Mmap>,
    pub version: u32,
    pub data_offset: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorMeta>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "cursor overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "unexpected EOF at offset {} reading {len} bytes (file len {})",
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, value_type: u32) -> Result<GgufValue, String> {
        match value_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                if count > 1024 {
                    let data_pos = self.pos;
                    self.skip_array(elem_type, count)?;
                    return Ok(GgufValue::SkippedArray {
                        elem_type,
                        count,
                        data_pos,
                    });
                }
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
            other => Err(format!("unsupported GGUF metadata type {other}")),
        }
    }

    fn skip_array(&mut self, elem_type: u32, count: usize) -> Result<(), String> {
        let fixed_size = match elem_type {
            0 | 1 | 7 => Some(1usize),
            2 | 3 => Some(2usize),
            4 | 5 | 6 => Some(4usize),
            10 | 11 | 12 => Some(8usize),
            _ => None,
        };
        if let Some(item_bytes) = fixed_size {
            let skip = count
                .checked_mul(item_bytes)
                .ok_or_else(|| "array skip overflow".to_string())?;
            self.read_bytes(skip)?;
            return Ok(());
        }
        if elem_type == 8 {
            for _ in 0..count {
                let len = self.read_u64()? as usize;
                self.read_bytes(len)?;
            }
            return Ok(());
        }
        Err(format!("cannot skip nested array of elem_type {elem_type}"))
    }
}

impl GgufFile {
    /// Memory-map a GGUF file and parse its header, metadata, and tensor table.
    pub fn open(path: &Path) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("failed to mmap {}: {e}", path.display()))?
        };
        let mut cursor = Cursor {
            data: &mmap,
            pos: 0,
        };

        let magic = cursor.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(format!("invalid GGUF magic in {}", path.display()));
        }
        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let tensor_count = cursor.read_u64()? as usize;
        let kv_count = cursor.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let value_type = cursor.read_u32()?;
            let value = cursor.read_value(value_type)?;
            metadata.insert(key, value);
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let ndims = cursor.read_u32()? as usize;
            if ndims == 0 || ndims > 4 {
                return Err(format!("invalid ndims {ndims} for tensor {name}"));
            }
            let mut dims = [1usize; 4];
            for d in dims.iter_mut().take(ndims) {
                *d = cursor.read_u64()? as usize;
            }
            let ggml_type = GgmlType::from_u32(cursor.read_u32()?)?;
            let rel_offset = cursor.read_u64()? as usize;
            let nbytes = ggml_type.tensor_bytes(&dims[..ndims])?;
            raw_tensors.push((name, dims, ndims, ggml_type, rel_offset, nbytes));
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::U32(a)) => *a as usize,
            Some(GgufValue::U64(a)) => *a as usize,
            _ => 32usize,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(format!("invalid GGUF alignment {alignment}"));
        }
        let data_offset = (cursor.pos + alignment - 1) & !(alignment - 1);

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for (name, dims, ndims, ggml_type, rel_offset, nbytes) in raw_tensors {
            let abs_offset = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| format!("offset overflow for tensor {name}"))?;
            let end = abs_offset
                .checked_add(nbytes)
                .ok_or_else(|| format!("end overflow for tensor {name}"))?;
            if end > mmap.len() {
                return Err(format!(
                    "tensor {name} end {end} exceeds file size {}",
                    mmap.len()
                ));
            }
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name,
                    dims,
                    ndims,
                    ggml_type,
                    rel_offset,
                    abs_offset,
                    nbytes,
                },
            );
        }

        Ok(Self {
            mmap: Arc::new(mmap),
            version,
            data_offset,
            metadata,
            tensors,
            tensor_order,
        })
    }

    /// Return a shared handle to the underlying memory-mapped file.
    pub fn mmap(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    /// Look up tensor metadata by exact GGUF tensor name.
    pub fn tensor(&self, name: &str) -> Result<&TensorMeta, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    /// Return the raw byte slice for a tensor inside the memory-mapped file.
    pub fn tensor_bytes(&self, meta: &TensorMeta) -> &[u8] {
        &self.mmap[meta.abs_offset..meta.abs_offset + meta.nbytes]
    }

    /// Decode a metadata string array (including large deferred arrays like tokenizer vocab).
    pub fn load_string_array(&self, key: &str) -> Result<Vec<String>, String> {
        let val = self
            .metadata
            .get(key)
            .ok_or_else(|| format!("missing GGUF metadata key {key}"))?;
        match val {
            GgufValue::Array(items) => items
                .iter()
                .map(|v| match v {
                    GgufValue::String(s) => Ok(s.clone()),
                    _ => Err(format!("non-string element in metadata array {key}")),
                })
                .collect(),
            GgufValue::SkippedArray {
                elem_type: 8,
                count,
                data_pos,
            } => {
                let mut cursor = Cursor {
                    data: &self.mmap,
                    pos: *data_pos,
                };
                let mut out = Vec::with_capacity(*count);
                for _ in 0..*count {
                    out.push(cursor.read_string()?);
                }
                Ok(out)
            }
            _ => Err(format!("metadata key {key} is not a string array")),
        }
    }
}
