use core::sync::atomic::{AtomicBool, Ordering};

/// Maximum number of `spin_loop` iterations in a single backoff step.
const MAX_BACKOFF: usize = 32;

/// A test-and-test-and-set (TATAS) spinlock with exponential backoff.
pub(crate) struct Lock {
    locked: AtomicBool,
}

impl Lock {
    pub(crate) const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
        }
    }

    #[inline(always)]
    pub(crate) fn acquire(&self) {
        let mut backoff = 1usize;
        loop {
            if self
                .locked
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
            for _ in 0..backoff {
                core::hint::spin_loop();
            }
            backoff = (backoff * 2).min(MAX_BACKOFF);
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }

    #[inline(always)]
    pub(crate) fn release(&self) {
        self.locked.store(false, Ordering::Release);
    }
}
