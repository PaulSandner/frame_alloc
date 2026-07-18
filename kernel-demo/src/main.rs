//! A toy x86-64 kernel that boots `frame-alloc`'s production allocator on
//! QEMU-emulated hardware and exercises the real boot path:
//!
//! * a genuine BIOS/E820 memory map (from the bootloader),
//! * a higher-half direct map (HHDM) over which allocations are created and
//!   destroyed to give the compiler a story for the memory it does not know about,
//! * a concurrency-safe `static SummaryBuddyAllocator`,
//! * allocation, freeing, and `DepotAllocator` composition,
//! * the `InterruptControl` arch-hook (x86 `pushfq`/`cli`) wired into the
//!   depot's lock.
//!
//! Output goes to COM1; `cargo run` pipes that to your terminal. See `README.md`
//! for prerequisites and the run command.
#![no_std]
#![no_main]

use core::fmt::{self, Write};
use core::num::NonZeroUsize;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use bootloader::bootinfo::MemoryRegionType;
use bootloader::{BootInfo, entry_point};
use frame_alloc::{
    AllocatorStats, CpuId, DepotAllocator, InterruptControl, PageSize, PhysRange,
    PhysicalAllocator, Provenance, RegionInit, SummaryBuddyAllocator,
};

// COM1 serial + `kprintln!` macro:
// Defined first so it is in scope for `kmain` below.

const COM1: u16 = 0x3F8;

#[inline]
unsafe fn outb(port: u16, val: u8) {
    unsafe {
        core::arch::asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        core::arch::asm!("in al, dx", out("al") val, in("dx") port, options(nomem, nostack, preserves_flags));
    }
    val
}

fn serial_init() {
    // Standard 16550 UART bring-up: 38400 baud, 8N1, FIFO on.
    unsafe {
        outb(COM1 + 1, 0x00); // disable interrupts
        outb(COM1 + 3, 0x80); // enable DLAB
        outb(COM1 + 0, 0x03); // divisor low
        outb(COM1 + 1, 0x00); // divisor high
        outb(COM1 + 3, 0x03); // 8 bits, no parity, one stop, DLAB off
        outb(COM1 + 2, 0xC7); // enable + clear FIFO, 14-byte threshold
        outb(COM1 + 4, 0x0B); // IRQs enabled, RTS/DSR set
    }
}

struct Serial;

impl Write for Serial {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for byte in s.bytes() {
            unsafe {
                // Wait for the transmit-holding register to drain (LSR bit 5).
                while inb(COM1 + 5) & 0x20 == 0 {}
                outb(COM1, byte);
            }
        }
        Ok(())
    }
}

macro_rules! kprintln {
    ($($arg:tt)*) => {{
        let mut s = $crate::Serial;
        let _ = ::core::writeln!(s, $($arg)*);
    }};
}

// Allocator configuration:

/// Base frame: 4 KiB.
const BASE: PageSize = PageSize::from_log2(12);
/// Order ceiling: order `k` is a `BASE << k` block, so 9 orders -> 1 MiB max block.
const ORDERS: usize = 9;
const MAX_BLOCK: usize = BASE.bytes() << (ORDERS - 1);

/// The one boot-time `static`: no runtime initialiser, nothing on a heap.
/// `init` runs once in `kmain`; thereafter it is shared, lock-free on the fast
/// path, across every CPU.
static PHYS: SummaryBuddyAllocator<ORDERS, HhdmProv> = SummaryBuddyAllocator::new(BASE);

/// Uniprocessor selector for the depot wrapper: every CPU maps to slot 0. A
/// real SMP kernel returns an APIC id / `TPIDR_EL1` here.
struct OneCpu;
impl CpuId for OneCpu {
    fn current_cpu() -> usize {
        0
    }
}

// Interrupt control for the locked depot:
//
// `DepotAllocator` guards its per-CPU cache with a spinlock. A kernel that allocates
// from an interrupt handler must hold that lock with local interrupts disabled, or a
// handler re-entering on the *same* CPU spins on a lock it can never release - a
// self-deadlock. So `frame-alloc` pushes "how do I disable/restore interrupts?" out
// to the caller via the `InterruptControl` trait. The x86-64 answer is two instructions
// each way: save `RFLAGS` and `cli` going in, restore `RFLAGS` coming out.
//
// SCOPE: this toy kernel installs no IDT and never executes `sti`, so it runs with
// interrupts masked throughout and *no interrupt is ever delivered*. Wiring `X86Irq`
// here proves the hook compiles and runs in a real `no_std` boot path - every magazine
// and depot lock acquire now performs a genuine `pushfq; cli` - but it does **not**
// exercise interrupt reentrancy. A live timer-ISR-allocates-without-deadlock demonstration
// is left as future work; the reentrancy properties are argued and unit-tested in the
// library itself (`src/test/lock.rs`).
struct X86Irq;
// SAFETY: `disable` saves RFLAGS then clears IF; `restore` writes the saved RFLAGS
// back. They are faithful inverses, so a held lock leaves the interrupt-enable bit
// exactly as the caller found it once released.
unsafe impl InterruptControl for X86Irq {
    type State = u64; // saved RFLAGS

    const INIT: u64 = 0; // seed for `const fn new`; overwritten before any restore

    #[inline]
    fn disable() -> u64 {
        let flags: u64;
        // SAFETY: reads RFLAGS through the stack and clears IF; `cli` touches no
        // condition flag, so `preserves_flags` holds.
        unsafe {
            core::arch::asm!(
                "pushfq",
                "pop {flags}",
                "cli",
                flags = out(reg) flags,
                options(nomem, preserves_flags),
            );
        }
        flags
    }

    #[inline]
    unsafe fn restore(flags: u64) {
        // SAFETY: writes the previously-saved RFLAGS back, restoring IF. `popfq`
        // overwrites the condition flags, so this is deliberately *not*
        // `preserves_flags`.
        unsafe {
            core::arch::asm!(
                "push {flags}",
                "popfq",
                flags = in(reg) flags,
                options(nomem),
            );
        }
    }
}

// Provenance over the direct map:
//
// Every backend reaches physical memory through a `Provenance` strategy that
// obtains a pointer for a bare physical address. `SummaryBuddyAllocator` calls it
// exactly once, at `init`, to reach the bitmap it carves from the pool; the
// intrusive free-list backends would call it per frame in `create`/`destroy`.
//
// A bare `addr as *mut u8` is unsound — a physical frame was never the subject of
// a Rust allocation — so the story told here is that `create` *creates* an
// allocation at the direct-mapped address and `destroy` ends it again before the
// frame is handed out. Both are no-ops at runtime but opaque to the compiler.
// Ending the allocation is not optional: the caller will establish its own
// allocation over the same frame, and two live allocations covering one range
// would let the compiler assume they cannot alias.
//
// The bitmap this demo reaches is accessed atomically, so the volatile alternative
// to an allocation is unavailable — there are no volatile atomic accesses.
//
// The HHDM offset is a boot-time runtime value, so we stash it in a global set
// once in `kmain` before the first `create` call.

/// Bootloader's `map_physical_memory` offset (`phys -> virt`). Set once in
/// `kmain` before any allocator init; read by [`HhdmProv`].
static HHDM_OFFSET: AtomicUsize = AtomicUsize::new(0);

/// Create an allocation at direct-mapped `virt`, returning a pointer carrying
/// its fresh provenance. A runtime no-op that the compiler cannot see through.
///
/// No `nomem`: the story this block tells is that it allocates, which is a memory
/// effect. `assert_unchecked` gives the address back to the compiler, which the
/// laundering deliberately took away, so alignment reasoning still works.
#[inline]
fn create_allocation(virt: usize) -> *mut u8 {
    let mut p = core::ptr::without_provenance_mut::<u8>(virt);
    // SAFETY: empty asm; the pointer round-trips through a register unchanged.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) p, options(nostack, preserves_flags));
        core::hint::assert_unchecked(p.addr() == virt);
    }
    p
}

/// End the allocation `ptr` belongs to, so the frame can be handed out and the
/// recipient can establish its own allocation over it without the two aliasing.
#[inline]
fn destroy_allocation<T>(ptr: NonNull<T>) -> usize {
    let addr = ptr.addr().get();
    let raw = ptr.as_ptr();
    // SAFETY: empty asm; consumes the pointer so the compiler cannot carry
    // provenance past this point.
    unsafe {
        core::arch::asm!("/* {0} */", in(reg) raw, options(nostack, preserves_flags));
    }
    addr
}

/// Higher-half direct-map provenance: `phys` maps to `phys + HHDM_OFFSET`, with a
/// fresh allocation created over the contiguous direct map for each `create`.
struct HhdmProv;

// SAFETY: the bootloader's `map_physical_memory` maps all RAM contiguously at
// `HHDM_OFFSET`, so the created allocation is valid over the whole run at `phys`;
// `destroy` ends it and reverses the offset exactly.
unsafe impl Provenance for HhdmProv {
    unsafe fn create(phys: usize) -> NonNull<u8> {
        let virt = phys + HHDM_OFFSET.load(Relaxed);
        // SAFETY: `virt` is a live direct-map address, hence non-null.
        unsafe { NonNull::new_unchecked(create_allocation(virt)) }
    }

    unsafe fn destroy<T>(ptr: NonNull<T>) -> usize {
        destroy_allocation(ptr) - HHDM_OFFSET.load(Relaxed)
    }
}

// Entry point:

entry_point!(kmain);

fn kmain(boot_info: &'static BootInfo) -> ! {
    serial_init();
    kprintln!("\n=== frame-alloc toy kernel ===");

    // The bootloader's `map_physical_memory` feature maps all RAM at this offset.
    // Publish it before any allocator init so `HhdmProv::create` can read it.
    let hhdm = boot_info.physical_memory_offset as usize;
    HHDM_OFFSET.store(hhdm, Relaxed);
    kprintln!("HHDM (direct map) offset: {:#x}", hhdm);

    // Translate the boot memory map into [PhysRange]:
    //
    // Collect the *usable* regions at or above 1 MiB (skip the low BIOS area).
    // The bootloader yields them sorted, frame-aligned, and non-overlapping —
    // exactly `RegionInit`'s preconditions. Holes between them (kernel image,
    // ACPI, MMIO) are simply absent from the slice and stay reserved forever.
    let mut ranges = [PhysRange { base: 0, len: 0 }; 64];
    let mut n = 0usize;
    for region in boot_info.memory_map.iter() {
        if region.region_type != MemoryRegionType::Usable {
            continue;
        }
        let end = region.range.end_addr() as usize;
        if end <= 0x10_0000 || n == ranges.len() {
            continue;
        }
        let base = (region.range.start_addr() as usize).max(0x10_0000);
        ranges[n] = PhysRange {
            base,
            len: end - base,
        };
        n += 1;
    }
    assert!(n > 0, "no usable RAM above 1 MiB in the memory map");
    let usable = &ranges[..n];

    // `phys_base` is the XOR-buddy coordinate origin: align the lowest usable base
    // *down* to MAX_BLOCK. It need not itself be usable RAM - the phantom prefix
    // below the first real frame is simply never freed.
    let phys_base = usable[0].base & !(MAX_BLOCK - 1);
    let top = usable[n - 1].base + usable[n - 1].len;
    let span_len = top - phys_base;

    kprintln!(
        "managing [{:#x} .. {:#x})  ({} MiB span, {} usable region(s))",
        phys_base,
        top,
        span_len / (1024 * 1024),
        n
    );

    // SAFETY: called once, single-threaded, before any allocation. `phys_base` is
    // MAX_BLOCK-aligned; the usable ranges are sorted, non-overlapping,
    // frame-aligned, and in-span; the bitmap host range is exclusively owned and
    // reachable through `HhdmProv::create` (HHDM_OFFSET is published above).
    unsafe { PHYS.init(phys_base, span_len, usable) };
    report("after init", &PHYS);

    // Allocate / free against the static buddy:
    let single = PHYS
        .allocate_physical(BASE, nz(1))
        .expect("single-frame alloc");
    let block = PHYS
        .allocate_physical(BASE, nz(4))
        .expect("4-frame contiguous alloc");
    kprintln!("\nallocate_physical(1 frame)  -> {:#x}", single);
    kprintln!("allocate_physical(4 frames) -> {:#x}", block);
    assert_eq!(
        block & (4 * BASE.bytes() - 1),
        0,
        "order-2 block is aligned"
    );
    report("with 5 frames out", &PHYS);

    // Prove the frame is actually backed: write a pattern through the direct map
    // and read it back. This is the real test that mapping + provenance are sound.
    // SAFETY: `single` is a live, exclusively-owned frame, so a freshly forged
    // direct-map pointer to it is uniquely ours for the round-trip.
    unsafe {
        let p = HhdmProv::create(single).cast::<u64>().as_ptr();
        p.write_volatile(0xDEAD_BEEF_CAFE_F00D);
        assert_eq!(p.read_volatile(), 0xDEAD_BEEF_CAFE_F00D);
    }
    kprintln!("read/write through the frame's direct map: OK");

    // SAFETY: each address came from `allocate_physical` with the same size/count
    // and is not used again.
    unsafe {
        PHYS.deallocate_physical(BASE, nz(1), single);
        PHYS.deallocate_physical(BASE, nz(4), block);
    }
    kprintln!("\nfreed both — buddies coalesce back.");
    report("after free", &PHYS);

    // Composition: `DepotAllocator`:
    //
    // We give it the upper half of the span (a disjoint sub-window) so the two live
    // allocators never alias.
    const SLOTS: usize = 4;
    const CAP: usize = 8;
    const DEPOT_CAP: usize = 16;
    // The trailing `X86Irq` selects the interrupt-safe lock: every acquire now does
    // a real `pushfq; cli`. (Default would be `NoInterruptControl` — a plain
    // spinlock. See the `X86Irq` note for what this does and does not prove here.)
    let dep: DepotAllocator<
        SummaryBuddyAllocator<ORDERS, HhdmProv>,
        OneCpu,
        SLOTS,
        CAP,
        DEPOT_CAP,
        X86Irq,
    > = DepotAllocator::new(BASE, SummaryBuddyAllocator::new(BASE));
    let dep_base = (phys_base + span_len / 2) & !(MAX_BLOCK - 1);
    let dep_len = top - dep_base;
    if dep_len >= MAX_BLOCK {
        // SAFETY: disjoint sub-window from PHYS's live allocations; single-threaded
        // init; `dep_base` MAX_BLOCK-aligned; the backend reaches its bitmap through
        // `HhdmProv::create`.
        unsafe { dep.init_region(dep_base, dep_len) };
        kprintln!("\n── DepotAllocator<SummaryBuddyAllocator, …, X86Irq> ──");
        let a = dep.allocate_physical(BASE, nz(1)).expect("depot alloc");
        // SAFETY: `a` came from `dep`; freed once, not reused by us.
        unsafe { dep.deallocate_physical(BASE, nz(1), a) };
        let b = dep.allocate_physical(BASE, nz(1)).expect("depot re-alloc");
        kprintln!("alloc {:#x} -> free -> alloc {:#x}", a, b);
        assert_eq!(a, b, "depot returns the just-freed frame");
        kprintln!("re-alloc hit the per-CPU cache (lock taken with interrupts off).");
        // SAFETY: final free of a live frame.
        unsafe { dep.deallocate_physical(BASE, nz(1), b) };
    }

    kprintln!("\n=== all checks passed — halting ===");
    halt()
}

// Diagnostics:

fn report(label: &str, a: &impl AllocatorStats) {
    let kib = |b: usize| b / 1024;
    kprintln!(
        "  [{}] total {} KiB · free {} KiB · largest run {} KiB",
        label,
        kib(a.total_bytes()),
        kib(a.free_bytes()),
        kib(a.largest_free_bytes()),
    );
}

#[inline]
fn nz(x: usize) -> NonZeroUsize {
    NonZeroUsize::new(x).expect("count is non-zero")
}

// Halt + panic:

fn halt() -> ! {
    loop {
        unsafe { core::arch::asm!("hlt", options(nomem, nostack, preserves_flags)) };
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    let mut s = Serial;
    let _ = writeln!(s, "\n*** KERNEL PANIC ***\n{}", info);
    halt()
}
