/// Strategy for mapping the *calling CPU* to a slot index.
///
/// Implement this trait to tell the allocator on which CPU he
/// is on (the returned value is viewed a *hint*).
pub trait CpuId {
    /// A stable per-CPU index for the calling CPU.
    fn current_cpu() -> usize;
}

/// Default implementation: routes everything to index 0.
pub struct NoCpuId;

impl CpuId for NoCpuId {
    fn current_cpu() -> usize {
        0
    }
}
