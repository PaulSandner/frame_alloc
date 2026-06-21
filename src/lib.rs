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
    pub(crate) mod summary_buddy;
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
pub use page_size::PageSize;
pub use provenance::Provenance;

// Tests:

#[cfg(test)]
mod tests {
    mod bitmap_buddy;
    mod common;
    mod free_list;
    mod list_buddy;
    mod page_size;
    mod spurious_oom;
    mod summary_buddy;
}
