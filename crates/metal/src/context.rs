//! Apple Metal 3.1 device, command queue, embedded AOT library, compute pipeline cache, and
//! single-encoder [`CommandBatch`] recorder (`clade:RFC-66`).

use std::{collections::HashMap, fmt, ptr::NonNull, sync::RwLock};

use dispatch2::DispatchData;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLSize,
};

use crate::{
    buffer::{BufferView, MetalBuffer, ScratchArena, StorageMode},
    error::{MetalError, Result},
};

/// Embedded AOT-compiled Metal 3.1 shader library (`build.rs` -> `xcrun metal -std=metal3.1`).
const AOT_METALLIB_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/chime_metal31.metallib"));

/// Cached compute pipeline handle.
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputePipeline").finish_non_exhaustive()
    }
}

// SAFETY: `MTLComputePipelineState` is immutable after creation and safe to share across threads.
#[allow(unsafe_code)]
unsafe impl Send for ComputePipeline {}
#[allow(unsafe_code)]
unsafe impl Sync for ComputePipeline {}

impl ComputePipeline {
    /// Raw Objective-C pipeline reference.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }
}

/// Top-level native Metal 3.1 context owning device, queue, AOT library, and pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    device_name: String,
    pipelines: RwLock<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

impl fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name)
            .field("aot_metallib_kb", &(AOT_METALLIB_BYTES.len() / 1024))
            .finish_non_exhaustive()
    }
}

// SAFETY: Metal device, command queue, and library are thread-safe runtime objects.
#[allow(unsafe_code)]
unsafe impl Send for MetalContext {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Returns `true` when a Metal GPU device is available on this host (false on headless CI VMs
    /// without a virtual GPU).
    #[must_use]
    pub fn is_available() -> bool {
        MTLCreateSystemDefaultDevice().is_some()
    }

    /// Initializes the default Apple Silicon GPU device, command queue, and embedded AOT Metal 3.1
    /// shader library.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if no Metal GPU exists or loading the embedded library fails.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let device_name = device.name().to_string();
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| MetalError::CreationFailed("newCommandQueue returned nil".to_owned()))?;
        let data = DispatchData::from_bytes(AOT_METALLIB_BYTES);
        let library =
            device
                .newLibraryWithData_error(&data)
                .map_err(|err| MetalError::Pipeline {
                    name: "chime_metal31.metallib".to_owned(),
                    reason: err.localizedDescription().to_string(),
                })?;
        Ok(Self {
            device,
            queue,
            library,
            device_name,
            pipelines: RwLock::new(HashMap::new()),
        })
    }

    /// Returns the Apple GPU device name (e.g., `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Size in bytes of the embedded AOT Metal 3.1 library.
    #[must_use]
    pub const fn aot_metallib_bytes() -> usize {
        AOT_METALLIB_BYTES.len()
    }

    /// Allocates a [`MetalBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] on failure.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        MetalBuffer::alloc(&self.device, len_bytes, mode)
    }

    /// Allocates a shared buffer initialized from raw bytes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] on failure.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer> {
        MetalBuffer::from_bytes(&self.device, bytes)
    }

    /// Allocates a static `Private` [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] on failure.
    pub fn alloc_arena(&self, capacity_bytes: usize) -> Result<ScratchArena> {
        ScratchArena::new(&self.device, capacity_bytes)
    }

    /// Loads (or fetches cached) compute pipeline `name` from the embedded AOT library.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Pipeline`] if the function is missing or pipeline creation fails.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        if let Ok(cache) = self.pipelines.read()
            && let Some(existing) = cache.get(name)
        {
            return Ok(ComputePipeline {
                raw: existing.clone(),
            });
        }
        let ns_name = NSString::from_str(name);
        let func =
            self.library
                .newFunctionWithName(&ns_name)
                .ok_or_else(|| MetalError::Pipeline {
                    name: name.to_owned(),
                    reason: "kernel function not found in chime_metal31.metallib".to_owned(),
                })?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|err| MetalError::Pipeline {
                name: name.to_owned(),
                reason: err.localizedDescription().to_string(),
            })?;
        if let Ok(mut cache) = self.pipelines.write() {
            cache.insert(name.to_owned(), state.clone());
        }
        Ok(ComputePipeline { raw: state })
    }

    /// Begins a single-encoder [`CommandBatch`] on this context's command queue.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if Metal cannot create a command buffer/encoder.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        CommandBatch::new(&self.queue)
    }
}

/// One `MTLCommandBuffer` + single open `MTLComputeCommandEncoder` recording an entire forward
/// pass with zero intermediate CPU/GPU sync barriers.
pub struct CommandBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    dispatch_count: usize,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch")
            .field("dispatch_count", &self.dispatch_count)
            .field("open", &self.encoder.is_some())
            .finish_non_exhaustive()
    }
}

impl CommandBatch {
    fn new(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<Self> {
        autoreleasepool(|_| {
            let cmd_buf = queue.commandBuffer().ok_or_else(|| {
                MetalError::CreationFailed("commandBuffer returned nil".to_owned())
            })?;
            let encoder = cmd_buf.computeCommandEncoder().ok_or_else(|| {
                MetalError::CreationFailed("computeCommandEncoder returned nil".to_owned())
            })?;
            Ok(Self {
                cmd_buf,
                encoder: Some(encoder),
                dispatch_count: 0,
            })
        })
    }

    fn enc(&self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.encoder
            .as_deref()
            .ok_or_else(|| MetalError::Execution("compute encoder already ended".to_owned()))
    }

    /// Binds the active compute pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if already committed.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) -> Result<()> {
        self.enc()?.setComputePipelineState(pipeline.raw());
        Ok(())
    }

    /// Binds a bounds-checked [`BufferView`] at shader buffer slot `index`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if already committed.
    pub fn set_buffer(&mut self, index: usize, view: BufferView<'_>) -> Result<()> {
        let enc = self.enc()?;
        // SAFETY: `view.raw()` is a live `MTLBuffer` and `view.offset()` is bounds-checked.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBuffer_offset_atIndex(Some(view.raw()), view.offset(), index);
        }
        Ok(())
    }

    /// Copies a small `Copy` uniform struct (`<= 4 KiB`) inline into the command stream.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `size_of::<T>() > 4096`.
    pub fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = std::mem::size_of::<T>();
        if len > 4096 {
            return Err(MetalError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("inline struct {len}B exceeds 4096B Metal limit"),
            });
        }
        let enc = self.enc()?;
        let ptr = NonNull::from(value).cast::<std::ffi::c_void>();
        // SAFETY: `value` is a valid `Copy` reference of `len` bytes.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBytes_length_atIndex(ptr, len, index);
        }
        Ok(())
    }

    /// Dispatches a non-uniform thread grid.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if already committed.
    pub fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        self.enc()?.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count += 1;
        Ok(())
    }

    /// Dispatches `tgs` threadgroups of size `tg`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if already committed.
    pub fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        self.enc()?.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: tgs.0,
                height: tgs.1,
                depth: tgs.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count += 1;
        Ok(())
    }

    /// Ends the compute encoder, commits the command buffer, and waits for GPU completion.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if Metal reports a GPU execution error.
    pub fn commit_and_wait(mut self) -> Result<()> {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
        let status = self.cmd_buf.status();
        if status == MTLCommandBufferStatus::Error {
            let reason = self.cmd_buf.error().map_or_else(
                || "unknown GPU error".to_owned(),
                |e| e.localizedDescription().to_string(),
            );
            return Err(MetalError::Execution(reason));
        }
        Ok(())
    }
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;

    #[test]
    fn aot_metallib_embedded_and_pipeline_cache_works() {
        assert!(MetalContext::aot_metallib_bytes() > 0);
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        assert!(!ctx.device_name().is_empty());

        let p1 = ctx.pipeline("rms_norm_f16").expect("rms_norm_f16 pipeline");
        let p2 = ctx
            .pipeline("rms_norm_f16")
            .expect("cached rms_norm_f16 pipeline");
        assert!(std::ptr::eq(p1.raw(), p2.raw()));

        assert!(ctx.pipeline("nonexistent_chime_kernel_xyz").is_err());
    }

    #[test]
    fn command_batch_copy_f16_roundtrip_and_inline_limit() {
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        let copy_pipe = ctx.pipeline("copy_f16").expect("copy_f16 pipeline");

        let input: Vec<f16> = [0.0f32, 1.5, -2.25, 3.75, 42.0, -0.5, 8.0, 16.0]
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let mut src = ctx
            .alloc_buffer(input.len() * 2, StorageMode::Shared)
            .expect("src buf");
        src.write_slice(&input).expect("write src");
        let dst = ctx
            .alloc_buffer(input.len() * 2, StorageMode::Shared)
            .expect("dst buf");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        // Inline uniform > 4096 bytes must be rejected before encoding.
        let oversized = [0u8; 4097];
        assert!(batch.set_bytes(0, &oversized).is_err());

        let count = u32::try_from(input.len()).expect("len fits u32");
        batch.set_pipeline(&copy_pipe).expect("set_pipeline");
        batch.set_buffer(0, src.view()).expect("set_buffer src");
        batch.set_buffer(1, dst.view()).expect("set_buffer dst");
        batch.set_bytes(2, &count).expect("set_bytes count");
        batch
            .dispatch_threads((input.len(), 1, 1), (input.len(), 1, 1))
            .expect("dispatch_threads");
        batch.commit_and_wait().expect("commit_and_wait");

        let out: Vec<f16> = dst.read_vec(input.len()).expect("read dst");
        assert_eq!(out, input);
    }
}
