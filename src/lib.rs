#![no_std]

// Modules:

extern crate alloc;

mod allocator;
mod cache;
mod lock;
mod page_size;
mod strategies {
    pub(crate) mod cpu_id;
    pub(crate) mod interrupt;
    pub(crate) mod provenance;
}

mod implementations {
    pub(crate) mod bitmap_buddy;
    pub(crate) mod free_list;
    pub(crate) mod list_buddy;
    pub(crate) mod summary_buddy;
    pub(crate) mod wrappers {
        pub(crate) mod depot;
        pub(crate) mod magazine;
        pub(crate) mod regioned;
    }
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
pub use implementations::summary_buddy::SummaryBuddyAllocator;
pub use implementations::wrappers::depot::{DepotAllocator, FullFlush, LazyFlush};
pub use implementations::wrappers::magazine::MagazineAllocator;
pub use implementations::wrappers::regioned::RegionedAllocator;
pub use page_size::PageSize;
pub use strategies::cpu_id::{CpuId, NoCpuId};
pub use strategies::interrupt::{InterruptControl, NoInterruptControl};
pub use strategies::provenance::Provenance;

// Tests:

#[cfg(test)]
mod tests {
    mod bitmap_buddy;
    mod common;
    mod depot;
    mod free_list;
    mod list_buddy;
    mod lock;
    mod magazine;
    mod page_size;
    mod regioned;
    mod spurious_oom;
    mod summary_buddy;
}
