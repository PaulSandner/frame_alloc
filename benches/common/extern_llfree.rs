//! External baseline: an adapter exposing **LLFree** — the scalable,
//! optionally-persistent page-frame allocator of Wrenger, Rommel, Halbuer,
//! Dietrich and Lohmann (USENIX ATC 2023) — through this crate's
//! [`PhysicalAllocator`] trait, so the state-of-the-art *concurrent frame*
//! allocator can be dropped into the same workloads as a reference.
//!
//! `llfree` is a **dev-dependency only** (the `core` crate of the
//! [`llfree-rs`](https://github.com/luhsra/llfree-rs) artifact, pinned by revision
//! in `Cargo.toml`). This file lives under `benches/common/` and is
//! `#[path = "common/extern_llfree.rs"]`-included by the benchmark binaries; it
//! never touches `src/`, which stays `no_std` + dependency-free + alloc-free.
//!
//! # Why it is the right peer, not just an anchor
//!
//! Unlike the two structural anchors — the `BTreeSet` buddy
//! ([`LockedExternBuddy`](super::extern_buddy::LockedExternBuddy)) and the O(1)
//! TLSF heap ([`LockedExternTlsf`](super::extern_tlsf::LockedExternTlsf)), both
//! of which serialise every operation behind a single lock — LLFree is a
//! *lock-free, cache-friendly, multicore* page-frame allocator: exactly the
//! design point this crate's [`DepotAllocator`](frame_alloc) magazine/depot tier
//! targets. It is therefore the honest rival for the concurrency story, and the
//! sweep labels it `llfree`/`lf` (lock-free) to set it apart from the `lk`
//! (locked) anchors.
//!
//! # Structural fit
//!
//!   * **Out-of-band metadata.** LLFree keeps its per-CPU locals, tree array and
//!     lower bitfields in three separately-allocated buffers (sized by
//!     [`LLFree::metadata_size`]); it never writes into the frames it hands out.
//!     Like `bitmap`/`summary`/`ext-buddy` — and unlike the intrusive
//!     `list`/`freelist`/`tlsf` candidates — it is therefore sound in the sparse
//!     `MAP_NORESERVE` regime and runs at every pool size, including those larger
//!     than host RAM.
//!   * **Order-based, huge-page aware.** `get`/`put` take a buddy *order*
//!     (`#frames = 1 << order`) and a class (small vs. huge). We map a
//!     `(PageSize, count)` request to `base_frames = count · ps/base`, rounded up
//!     to the next power of two exactly as [`ExternBuddy`](super::extern_buddy)
//!     does, and pick the huge class at [`HUGE_ORDER`] (2 MiB). The returned
//!     `FrameId` is a base-frame index, mapped to `base_phys + i · base_bytes`
//!     and reversed on free.
//!   * **Per-core reservations.** LLFree reserves a local subtree per core. The
//!     bench harness's [`BenchCpuId`](super::harness) reports each worker's `tid`
//!     (`0..threads`), which we pass straight through as the local index (with
//!     `cores = available_parallelism()` reservation slots), so the per-core
//!     locality LLFree is built around is actually exercised.
//!
//! # Address ↔ frame mapping
//!
//! As with the other adapters the bench "physical" pool is real heap memory
//! exposed through [`Provenance`](frame_alloc) identity, so a `FrameId` `i`
//! becomes the exposed-provenance address `base_phys + i · base_bytes`, and the
//! inverse on dealloc. With the pool base aligned to the max block size (as every
//! buddy arm already requires), a naturally order-aligned block yields an address
//! aligned to the requested page size, satisfying the [`PhysicalAllocator`]
//! contract.

#![allow(dead_code)]

use core::num::NonZeroUsize;
use core::sync::atomic::{AtomicUsize, Ordering};
use frame_alloc::{AllocError, PageSize, PhysicalAllocator};
use llfree::{Alloc, Class, Classing, FrameId, HUGE_ORDER, Init, LLFree, MetaData, Request};
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::slice;

use super::harness::BenchCpuId;
use frame_alloc::CpuId;

/// Alignment LLFree requires for each metadata buffer (its `Align` newtype is a
/// cache line). `MetaData::valid` rejects anything less.
const META_ALIGN: usize = 64;

/// A single 64-byte-aligned, zeroed metadata buffer plus the `Layout` it was
/// allocated with, so [`ExternLlfree::drop`] can reclaim it.
struct MetaBuf {
    ptr: *mut u8,
    layout: Layout,
}

impl MetaBuf {
    /// Allocate `size` zeroed bytes aligned for LLFree. `size` is rounded up to a
    /// non-zero allocation so the pointer is always valid and aligned even for a
    /// (degenerate) zero-sized region.
    fn new(size: usize) -> Self {
        let layout = Layout::from_size_align(size.max(1), META_ALIGN).expect("valid meta layout");
        // SAFETY: `layout` has non-zero size and a valid power-of-two alignment.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        Self { ptr, layout }
    }

    /// The exact-length `&'static mut [u8]` LLFree borrows. The slice lives until
    /// [`ExternLlfree::drop`] frees the backing allocation, after the `LLFree` that
    /// borrows it is gone, so treating it as `'static` for the adapter's lifetime
    /// is sound.
    ///
    /// # Safety
    /// Must be called at most once per buffer (the returned slice is exclusive).
    unsafe fn as_slice(&self, len: usize) -> &'static mut [u8] {
        // SAFETY: `ptr` points to `self.layout.size() >= len` zeroed, aligned,
        // exclusively-owned bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr, len) }
    }
}

/// Adapter over a bare [`LLFree`] managing the bench pool.
///
/// `LLFree` is itself `Send + Sync` (its shared state is atomic), so no lock is
/// needed — that is the whole point of the comparison.
pub struct ExternLlfree {
    inner: LLFree<'static>,
    base_phys: usize,
    base_bytes: usize,
    /// Number of local reservation slots configured in [`Classing::simple`]; the
    /// local index passed to `get`/`put` is taken modulo this.
    cores: usize,
    /// Total base frames registered; fixed after construction.
    total_frames: usize,
    /// Base frames currently handed out, counting each request's power-of-two
    /// order rounding — so [`free_bytes`](Self::free_bytes) reflects internal
    /// fragmentation the same way our allocators' `free_bytes()` does.
    allocated_frames: AtomicUsize,
    /// Total out-of-band metadata bytes (local + trees + lower).
    meta_bytes: usize,
    /// The three metadata buffers, freed on drop.
    meta: [MetaBuf; 3],
}

// SAFETY: every field is `Sync` except the raw `*mut u8` inside each `MetaBuf`.
// Those pointers are only read at construction (to build the borrowed slices) and
// at drop (to free them) — both single-threaded — and the memory they address is
// LLFree's exclusively-owned metadata, mutated only through LLFree's own atomics.
unsafe impl Sync for ExternLlfree {}
// SAFETY: as above; the adapter owns its metadata and can move between threads.
unsafe impl Send for ExternLlfree {}

impl ExternLlfree {
    /// Build an allocator over the physical region starting at `base_phys`,
    /// managing `frames` base frames of size `base`. Mirrors the other adapters'
    /// single-region init, but folds `add_frames` into construction because
    /// LLFree sizes its metadata from the frame count up front.
    pub fn new(base_phys: usize, base: PageSize, frames: usize) -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        // `simple` gives two classes (small / huge) with `cores` local
        // reservations each; we build `Request`s by hand (see `request`).
        let (classing, _mk) = Classing::simple(cores);

        let ms = LLFree::metadata_size(&classing, frames);
        let meta_bytes = ms.local + ms.trees + ms.lower;
        let meta = [
            MetaBuf::new(ms.local),
            MetaBuf::new(ms.trees),
            MetaBuf::new(ms.lower),
        ];
        // SAFETY: each buffer is used for exactly one slice, non-overlapping
        // (distinct allocations), 64-byte aligned and long enough for its size.
        let md = MetaData {
            local: unsafe { meta[0].as_slice(ms.local) },
            trees: unsafe { meta[1].as_slice(ms.trees) },
            lower: unsafe { meta[2].as_slice(ms.lower) },
        };
        let inner = LLFree::new(frames, Init::FreeAll, &classing, md).expect("LLFree::new");

        Self {
            inner,
            base_phys,
            base_bytes: base.bytes(),
            cores,
            total_frames: frames,
            allocated_frames: AtomicUsize::new(0),
            meta_bytes,
            meta,
        }
    }

    /// LLFree's fixed out-of-band metadata footprint (local + trees + lower). This
    /// is its complete persistent state, so it is a fair byte count against our
    /// allocators' `struct_bytes()`.
    pub fn struct_bytes(&self) -> usize {
        self.meta_bytes
    }

    /// Bytes currently free, including the power-of-two order rounding on each live
    /// block — the analogue of our allocators' `free_bytes()`.
    pub fn free_bytes(&self) -> usize {
        (self.total_frames - self.allocated_frames.load(Ordering::Relaxed)) * self.base_bytes
    }

    /// Base frames backing a `(PageSize, count)` request.
    #[inline]
    fn frames_for(&self, ps: PageSize, count: NonZeroUsize) -> usize {
        (ps.bytes() / self.base_bytes) * count.get()
    }

    /// The LLFree [`Request`] for `base_frames`: the next-power-of-two order, the
    /// huge class at/above [`HUGE_ORDER`], and the calling worker's core as the
    /// local reservation index — reproducing [`Classing::simple`]'s request rule.
    #[inline]
    fn request(&self, base_frames: usize) -> (usize, Request) {
        let order = base_frames.next_power_of_two().trailing_zeros() as usize;
        let class = Class((order >= HUGE_ORDER) as u8);
        let local = BenchCpuId::current_cpu() % self.cores;
        (order, Request::new(order, class, Some(local)))
    }
}

unsafe impl PhysicalAllocator for ExternLlfree {
    fn allocate_physical(&self, ps: PageSize, count: NonZeroUsize) -> Result<usize, AllocError> {
        let (order, req) = self.request(self.frames_for(ps, count));
        match self.inner.get(None, req) {
            Ok((frame, _class)) => {
                self.allocated_frames
                    .fetch_add(1 << order, Ordering::Relaxed);
                Ok(self.base_phys + frame.0 * self.base_bytes)
            }
            Err(_) => Err(AllocError::OutOfMemory),
        }
    }

    unsafe fn deallocate_physical(&self, ps: PageSize, count: NonZeroUsize, phys: usize) {
        let (order, req) = self.request(self.frames_for(ps, count));
        let idx = (phys - self.base_phys) / self.base_bytes;
        // SAFETY (contract): `phys` was returned by `allocate_physical` with this
        // same `ps`/`count`, so `order`/`idx` match the live block.
        self.inner
            .put(FrameId(idx), req)
            .expect("LLFree::put of a live frame");
        self.allocated_frames
            .fetch_sub(1 << order, Ordering::Relaxed);
    }
}

impl Drop for ExternLlfree {
    fn drop(&mut self) {
        // Runs before the fields are dropped; `inner` (which borrows the buffers)
        // has no destructor and is not touched here, so freeing the metadata is
        // sound.
        for b in &self.meta {
            // SAFETY: each `ptr`/`layout` pair is exactly what `alloc_zeroed`
            // returned in `MetaBuf::new`, freed once.
            unsafe { dealloc(b.ptr, b.layout) };
        }
    }
}
