#![no_std]

// Modules:

extern crate alloc;

mod allocator;
mod lock;
mod page_size;
mod provenance;

pub(crate) mod implementations {
    pub(crate) mod bitmap_buddy;
    pub(crate) mod free_list;
    pub(crate) mod list_buddy;
}

// Public API:

pub use allocator::AllocError;
#[cfg(any(feature = "stats", test))]
pub use allocator::AllocatorStats;
pub use allocator::PhysRange;
pub use allocator::PhysicalAllocator;
pub use allocator::RegionInit;
pub use implementations::bitmap_buddy::BitmapBuddyAllocator;
pub use implementations::free_list::FreeListAllocator;
pub use implementations::list_buddy::ListBuddyAllocator;
pub use page_size::PageSize;
pub use provenance::Provenance;

// Tests:

// Allocator-agnostic API conformance and the randomised occupancy oracle live in
// the external black-box suite under `tests/`; only white-box, implementation-
// specific tests remain here.
#[cfg(test)]
mod tests {
    mod bitmap_buddy;
    mod common;
    mod free_list;
    mod list_buddy;
    mod page_size;
}
