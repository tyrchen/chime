//! Managed Metal GPU buffers (`Shared` / `Private`), bounds-checked [`BufferView`] slices, and
//! static [`ScratchArena`] bump allocator backed by `tensa-metal` (`clade:RFC-66`,
//! `clade:DES-509`).

use std::fmt;

use tensa_core::{Backend, DeviceBuffer, DeviceView, Placement};
use tensa_metal::{BufferView as TensaView, MetalBuffer as TensaBuffer, MetalContext as TensaCtx};

use crate::error::{MetalError, Result};

/// Hardware alignment for Metal buffer sub-allocations (`256` bytes on Apple Silicon).
pub const ARENA_ALIGN: usize = tensa_core::ARENA_ALIGN;

/// Storage placement for a [`MetalBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// Unified CPU+GPU shared memory (zero-copy host read/write on Apple Silicon).
    Shared,
    /// GPU-private memory (highest hardware compression & bandwidth for KV pools / scratchpad).
    Private,
}

impl StorageMode {
    const fn to_placement(self) -> Placement {
        match self {
            Self::Shared => Placement::Host,
            Self::Private => Placement::Device,
        }
    }
}

/// Owned Metal GPU memory buffer backed by [`tensa_metal::MetalBuffer`].
pub struct MetalBuffer {
    inner: TensaBuffer,
    mode: StorageMode,
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("len_bytes", &self.inner.len_bytes())
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl MetalBuffer {
    /// Wraps an already-allocated [`tensa_metal::MetalBuffer`].
    #[must_use]
    pub(crate) const fn from_tensa(inner: TensaBuffer, mode: StorageMode) -> Self {
        Self { inner, mode }
    }

    /// Allocates a GPU buffer of at least `len_bytes` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub(crate) fn alloc(dev: &TensaCtx, len_bytes: usize, mode: StorageMode) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let inner = dev.alloc_buffer(alloc_len, mode.to_placement())?;
        Ok(Self { inner, mode })
    }

    /// Allocates a [`StorageMode::Shared`] buffer initialized from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub(crate) fn from_bytes(dev: &TensaCtx, bytes: &[u8]) -> Result<Self> {
        let mut buf = Self::alloc(dev, bytes.len(), StorageMode::Shared)?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Writes `bytes` at `offset` inside a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or out of bounds.
    pub fn write_bytes(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_bytes",
                reason: "cannot write host bytes to StorageModePrivate buffer".to_owned(),
            });
        }
        let cap = self.inner.len_bytes();
        let Some(end) = offset.checked_add(bytes.len()) else {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_bytes",
                reason: format!("write offset {offset} + {} overflows", bytes.len()),
            });
        };
        if end > cap {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_bytes",
                reason: format!(
                    "write [{offset}..+{len}] exceeds buffer size {cap}",
                    len = bytes.len()
                ),
            });
        }
        if !bytes.is_empty() {
            let dst = self.inner.as_mut_bytes()?;
            dst[offset..end].copy_from_slice(bytes);
        }
        Ok(())
    }

    /// Writes a typed `Copy` slice at byte offset `0` inside a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or too small.
    pub fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_slice",
                reason: "cannot write host slice to StorageModePrivate buffer".to_owned(),
            });
        }
        self.inner.write_slice(data)?;
        Ok(())
    }

    /// Reads `count` elements of `T` from offset `0` of a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if private or out of bounds.
    pub fn read_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let nbytes =
            count
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "MetalBuffer::read_vec",
                    reason: "byte length overflow".to_owned(),
                })?;
        if self.mode != StorageMode::Shared || nbytes > self.inner.len_bytes() {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_vec",
                reason: format!(
                    "read_vec {}B failed (mode={:?}, cap={})",
                    nbytes,
                    self.mode,
                    self.inner.len_bytes()
                ),
            });
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        Ok(self.inner.slice_owned(0, nbytes)?.to_vec::<T>()?)
    }

    /// Total allocated bytes.
    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.inner.len_bytes()
    }

    /// Borrows the full buffer as a [`BufferView`].
    #[must_use]
    pub fn view(&self) -> BufferView<'_> {
        BufferView {
            inner: self.inner.view(),
        }
    }

    /// Borrows a bounds-checked sub-slice `[offset..offset + len_bytes]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if out of bounds.
    pub fn slice(&self, offset: usize, len_bytes: usize) -> Result<BufferView<'_>> {
        Ok(BufferView {
            inner: self.inner.slice(offset, len_bytes)?,
        })
    }
}

/// Zero-allocation borrowed slice into a [`MetalBuffer`].
#[derive(Clone, Copy)]
pub struct BufferView<'a> {
    inner: TensaView<'a>,
}

impl fmt::Debug for BufferView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferView")
            .field("offset", &self.offset())
            .field("len_bytes", &self.len_bytes())
            .finish_non_exhaustive()
    }
}

impl<'a> BufferView<'a> {
    /// Converts this view into its underlying [`tensa_metal::BufferView`].
    #[must_use]
    #[inline]
    pub(crate) const fn into_tensa(self) -> TensaView<'a> {
        self.inner
    }

    /// Byte offset inside the underlying Metal buffer.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.inner.offset()
    }

    /// View byte length.
    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.inner.len_bytes()
    }
}

/// Static GPU bump allocator eliminating per-step Metal buffer allocation churn.
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: usize,
}

impl ScratchArena {
    /// Allocates a static `Private` scratchpad arena of `capacity_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal fails to allocate the backing buffer.
    pub(crate) fn new(dev: &TensaCtx, capacity_bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: MetalBuffer::alloc(dev, capacity_bytes, StorageMode::Private)?,
            cursor: 0,
        })
    }

    /// Resets the bump cursor to byte `0` for the next forward pass (O(1), zero GPU allocation).
    pub const fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Reserves an aligned slice of `len_bytes` from the arena.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if capacity would be exceeded.
    pub fn alloc_slot(&mut self, len_bytes: usize) -> Result<(usize, usize)> {
        let aligned = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let end =
            aligned
                .checked_add(len_bytes.max(16))
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "ScratchArena::alloc_slot",
                    reason: "arena offset overflow".to_owned(),
                })?;
        if end > self.buf.len_bytes() {
            return Err(MetalError::InvalidArgs {
                kernel: "ScratchArena::alloc_slot",
                reason: format!(
                    "arena exhausted: need {end} bytes, capacity {}",
                    self.buf.len_bytes()
                ),
            });
        }
        self.cursor = end;
        Ok((aligned, len_bytes))
    }

    /// Borrows a previously reserved `(offset, len)` slot as a [`BufferView`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the slot is out of bounds.
    pub fn view_slot(&self, slot: (usize, usize)) -> Result<BufferView<'_>> {
        self.buf.slice(slot.0, slot.1)
    }

    /// Total capacity in bytes.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.buf.len_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::MetalContext;

    #[test]
    fn shared_buffer_write_read_and_bounds_checks() {
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");

        let seed = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut buf = ctx.buffer_from_bytes(&seed).expect("buffer_from_bytes");
        assert!(buf.len_bytes() >= 16);
        assert_eq!(buf.read_vec::<u8>(seed.len()).expect("read_vec"), seed);

        let ints = [10u32, 20, 30, 40];
        buf.write_slice(&ints).expect("write_slice");
        assert_eq!(buf.read_vec::<u32>(4).expect("read_vec u32"), ints);

        assert!(buf.write_bytes(buf.len_bytes(), &[1]).is_err());
        assert!(buf.write_bytes(usize::MAX, &[1]).is_err());
        assert!(buf.slice(buf.len_bytes() - 4, 8).is_err());
        assert!(buf.slice(usize::MAX, 4).is_err());
        assert!(buf.read_vec::<u32>(buf.len_bytes()).is_err());

        let sub = buf.slice(4, 8).expect("valid slice");
        assert_eq!(sub.offset(), 4);
        assert_eq!(sub.len_bytes(), 8);
    }

    #[test]
    fn private_buffer_rejects_host_access() {
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        let mut buf = ctx
            .alloc_buffer(512, StorageMode::Private)
            .expect("alloc private");
        assert!(buf.write_bytes(0, &[1, 2, 3, 4]).is_err());
        assert!(buf.write_slice(&[1u32, 2]).is_err());
        assert!(buf.read_vec::<u8>(4).is_err());

        let view = buf.slice(256, 128).expect("private slice");
        assert_eq!(view.offset(), 256);
        assert_eq!(view.len_bytes(), 128);
    }

    #[test]
    fn scratch_arena_alignment_reset_and_exhaustion() {
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        let mut arena = ctx.alloc_arena(1024).expect("alloc_arena");
        assert_eq!(arena.capacity_bytes(), 1024);

        let s0 = arena.alloc_slot(1).expect("slot 0");
        let s1 = arena.alloc_slot(17).expect("slot 1");
        let s2 = arena.alloc_slot(256).expect("slot 2");
        assert_eq!(s0, (0, 1));
        assert_eq!(s1, (ARENA_ALIGN, 17));
        assert_eq!(s2, (ARENA_ALIGN * 2, 256));
        assert_eq!(s1.0 % ARENA_ALIGN, 0);
        assert_eq!(s2.0 % ARENA_ALIGN, 0);

        let v1 = arena.view_slot(s1).expect("view_slot");
        assert_eq!(v1.offset(), ARENA_ALIGN);
        assert_eq!(v1.len_bytes(), 17);

        assert!(arena.alloc_slot(300).is_err());
        assert!(arena.alloc_slot(usize::MAX).is_err());

        arena.reset();
        let s_after = arena.alloc_slot(1024).expect("full capacity after reset");
        assert_eq!(s_after, (0, 1024));
    }
}
