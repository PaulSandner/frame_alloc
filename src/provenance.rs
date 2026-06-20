use core::ptr::NonNull;

/// Strategy for attaching and stripping compiler provenance on physical
/// frame pointers.
///
/// Implement this trait to tell the allocator how to manage provenance
/// when frames enter or leave its internal free structure.
///
/// # Safety
///
/// * `create` must return a pointer whose provenance covers the entire frame.
/// * `destroy` must be called exactly once per pointer returned by `create`,
///   after which the pointer must not be used.
pub unsafe trait Provenance {
    /// Attach compiler provenance to a bare physical address before the
    /// allocator writes into the frame.
    ///
    /// The correct implementation for a kernel depends on how physical memory
    /// is mapped:
    ///
    /// * Convert `phys` to a virtual address.
    /// * Establish fresh compiler provenance.
    ///
    /// # Safety
    ///
    /// `phys` must be a physical address whose memory is exclusively owned and
    /// accessible through the virtual address this function returns.
    unsafe fn create(phys: usize) -> NonNull<u8>;

    /// Strip provenance from a frame pointer and return the raw physical
    /// address when ownership is transferred back to the caller.
    ///
    /// The implementation must tell the compiler that the "allocation"
    /// created by [`create`](Self::create) has ended, preventing it from
    /// eliminating writes to the frame as dead stores.
    ///
    /// # Safety
    ///
    /// `ptr` must have been returned by [`Self::create`] and must not be used
    /// again after this call.
    unsafe fn destroy<T>(ptr: NonNull<T>) -> usize;
}
