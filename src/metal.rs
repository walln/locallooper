use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;

use memmap2::Mmap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLSize,
};

const APPLE_PAGE_SIZE: usize = 16384;

/// Holds the active Metal device, command queue, and compiled shader library.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// GPU buffer backed either by Metal shared storage or a zero-copy memory-mapped file.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    _mmap_guard: Option<Arc<Mmap>>,
}

/// Compiled Metal shader library that can create compute pipelines on its owning device.
pub struct MetalLibrary {
    raw: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// Compiled Metal compute pipeline state ready for dispatch.
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// Hardware execution timing returned from a committed Metal command buffer.
#[derive(Debug, Clone, Copy)]
pub struct GpuTiming {
    pub gpu_seconds: f64,
}

/// Single Metal command buffer and compute encoder for batching dispatches without CPU sync.
pub struct CommandBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
}

impl MetalContext {
    /// Initialize the default Apple Silicon Metal device and compile MSL shader source at runtime.
    pub fn new(msl_source: &str) -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "no Metal GPU device available".to_string())?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| "failed to create MTLCommandQueue".to_string())?;
        let source_ns = NSString::from_str(msl_source);
        let library = device
            .newLibraryWithSource_options_error(&source_ns, None)
            .map_err(|err| format!("Metal shader compilation failed: {err:?}"))?;
        Ok(Self {
            device,
            queue,
            library,
        })
    }

    /// Return the Metal device display name.
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Return the recommended GPU working-set limit in bytes.
    pub fn recommended_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Return the maximum single Metal buffer length in bytes.
    pub fn max_buffer_bytes(&self) -> usize {
        self.device.maxBufferLength()
    }

    /// Compile a compute pipeline for a kernel function name in the loaded library.
    pub fn pipeline(&self, function_name: &str) -> Result<ComputePipeline, String> {
        let name_ns = NSString::from_str(function_name);
        let func = self
            .library
            .newFunctionWithName(&name_ns)
            .ok_or_else(|| format!("missing Metal kernel function {function_name}"))?;
        let raw = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|err| format!("failed to build pipeline {function_name}: {err:?}"))?;
        Ok(ComputePipeline { raw })
    }

    /// Compile an additional MSL shader source string into a reusable library on this device.
    pub fn compile_library(&self, msl_source: &str) -> Result<MetalLibrary, String> {
        let source_ns = NSString::from_str(msl_source);
        let raw = self
            .device
            .newLibraryWithSource_options_error(&source_ns, None)
            .map_err(|err| format!("Metal shader compilation failed: {err:?}"))?;
        Ok(MetalLibrary { raw })
    }

    /// Compile a compute pipeline from an additional library created on this device.
    pub fn pipeline_from(
        &self,
        lib: &MetalLibrary,
        function_name: &str,
    ) -> Result<ComputePipeline, String> {
        let name_ns = NSString::from_str(function_name);
        let func = lib
            .raw
            .newFunctionWithName(&name_ns)
            .ok_or_else(|| format!("missing Metal kernel function {function_name}"))?;
        let raw = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|err| format!("failed to build pipeline {function_name}: {err:?}"))?;
        Ok(ComputePipeline { raw })
    }

    /// Allocate a zero-initialized shared unified-memory buffer of `byte_len` bytes.
    pub fn alloc_shared(&self, byte_len: usize) -> Result<MetalBuffer, String> {
        let alloc_len = byte_len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("failed to allocate {alloc_len} byte Metal buffer"))?;
        Ok(MetalBuffer {
            raw,
            len: byte_len,
            _mmap_guard: None,
        })
    }

    /// Allocate a shared unified-memory buffer initialized from a typed slice.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer, String> {
        let byte_len = std::mem::size_of_val(data);
        let buf = self.alloc_shared(byte_len)?;
        if byte_len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.raw.contents().as_ptr() as *mut u8,
                    byte_len,
                );
            }
        }
        Ok(buf)
    }

    /// Wrap an existing page-aligned memory-mapped file as a zero-copy GPU buffer.
    pub fn buffer_from_mmap_no_copy(&self, mmap: Arc<Mmap>) -> Result<MetalBuffer, String> {
        let ptr = mmap.as_ptr() as usize;
        if ptr % APPLE_PAGE_SIZE != 0 {
            return Err(format!(
                "mmap base {ptr:#x} is not aligned to {APPLE_PAGE_SIZE}"
            ));
        }
        let aligned_len = (mmap.len() + APPLE_PAGE_SIZE - 1) & !(APPLE_PAGE_SIZE - 1);
        let max_len = self.device.maxBufferLength();
        if aligned_len > max_len {
            return Err(format!(
                "mmap size {aligned_len} exceeds Metal maxBufferLength {max_len}"
            ));
        }
        let nn_ptr = NonNull::new(mmap.as_ptr() as *mut c_void)
            .ok_or_else(|| "mmap pointer was null".to_string())?;
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    nn_ptr,
                    aligned_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or_else(|| format!("newBufferWithBytesNoCopy failed for {aligned_len} bytes"))?;
        Ok(MetalBuffer {
            raw,
            len: mmap.len(),
            _mmap_guard: Some(mmap),
        })
    }

    /// Begin a command batch using a single Metal command buffer and compute encoder.
    pub fn begin_batch(&self) -> Result<CommandBatch, String> {
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "failed to allocate MTLCommandBuffer".to_string())?;
        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or_else(|| "failed to create MTLComputeCommandEncoder".to_string())?;
        Ok(CommandBatch {
            cmd_buf,
            encoder: Some(encoder),
        })
    }
}

impl MetalBuffer {
    /// Return the logical byte length of the buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// View the buffer contents as a slice of `T` (requires prior GPU completion).
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        assert!(self.len % size_of::<T>() == 0);
        let count = self.len / size_of::<T>();
        unsafe { slice::from_raw_parts(self.raw.contents().as_ptr() as *const T, count) }
    }

    /// View the buffer contents as a mutable slice of `T` (requires no in-flight GPU work).
    #[allow(dead_code)]
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        assert!(self.len % size_of::<T>() == 0);
        let count = self.len / size_of::<T>();
        unsafe { slice::from_raw_parts_mut(self.raw.contents().as_ptr() as *mut T, count) }
    }
}

/// In-flight committed Metal command buffer whose completion can be awaited after CPU work.
pub struct PendingBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl PendingBatch {
    /// Wait for the in-flight command buffer to finish and return hardware GPU elapsed time.
    pub fn wait(self) -> GpuTiming {
        self.cmd_buf.waitUntilCompleted();
        let start = self.cmd_buf.GPUStartTime();
        let end = self.cmd_buf.GPUEndTime();
        GpuTiming {
            gpu_seconds: (end - start).max(0.0),
        }
    }
}

impl CommandBatch {
    /// End encoding and commit the command buffer asynchronously so host work overlaps GPU execution.
    pub fn commit_async(mut self) -> PendingBatch {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        self.cmd_buf.commit();
        PendingBatch {
            cmd_buf: self.cmd_buf,
        }
    }

    /// Bind the active compute pipeline for subsequent dispatches.
    pub fn set_pipeline(&self, pipeline: &ComputePipeline) {
        self.enc().setComputePipelineState(&pipeline.raw);
    }

    /// Bind a Metal buffer with a byte offset at argument index `index`.
    pub fn set_buffer(&self, index: usize, buffer: &MetalBuffer, offset: usize) {
        unsafe {
            self.enc()
                .setBuffer_offset_atIndex(Some(buffer.raw.as_ref()), offset, index);
        }
    }

    /// Bind small inline constant bytes at argument index `index`.
    pub fn set_bytes<T: Copy>(&self, index: usize, value: &T) {
        let nn = NonNull::from(value).cast::<c_void>();
        unsafe {
            self.enc().setBytes_length_atIndex(nn, size_of::<T>(), index);
        }
    }

    /// Reserve threadgroup memory of `byte_len` bytes at slot `index`.
    #[allow(dead_code)]
    pub fn set_threadgroup_memory(&self, index: usize, byte_len: usize) {
        unsafe {
            self.enc().setThreadgroupMemoryLength_atIndex(byte_len, index);
        }
    }

    /// Dispatch a 3D grid of threadgroups.
    pub fn dispatch(&self, threadgroups: (usize, usize, usize), threads_per_tg: (usize, usize, usize)) {
        let grid = MTLSize {
            width: threadgroups.0,
            height: threadgroups.1,
            depth: threadgroups.2,
        };
        let tg = MTLSize {
            width: threads_per_tg.0,
            height: threads_per_tg.1,
            depth: threads_per_tg.2,
        };
        self.enc()
            .dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    /// Commit the command buffer, wait for completion, and return hardware GPU elapsed time.
    pub fn commit_and_wait(mut self) -> GpuTiming {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
        let start = self.cmd_buf.GPUStartTime();
        let end = self.cmd_buf.GPUEndTime();
        GpuTiming {
            gpu_seconds: (end - start).max(0.0),
        }
    }

    fn enc(&self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        self.encoder
            .as_deref()
            .expect("command encoder already ended")
    }
}
