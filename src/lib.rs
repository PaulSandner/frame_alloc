#![no_std]

mod allocator;
mod lock;
mod page_size;
mod provenance;

pub(crate) mod implementations {
    pub(crate) mod free_list;
}

// Public API ======================================================================================

pub use allocator::AllocError;
pub use allocator::PhysicalAllocator;
pub use allocator::RegionInit;
pub use implementations::free_list::FreeListAllocator;
pub use page_size::PageSize;
pub use provenance::Provenance;
