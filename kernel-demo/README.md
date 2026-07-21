# `kernel-demo` - booting `frame-alloc` on real hardware

A minimal x86-64 kernel that boots the library's production allocator under QEMU
and exercises the actual boot path: a real BIOS memory map, a higher-half direct
map with allocations created and destroyed over it, a `static SummaryBuddyAllocator`, 
and a `DepotAllocator` composed over it. It allocates, writes through a frame, 
frees, and prints utilisation over the serial port.

## What it demonstrates

The library is `no_std`, zero-dependency, and `const`-constructible, so it drops
into a kernel unchanged. A kernel only supplies glue, all of it visible in
`src/main.rs`:

1. **`RegionInit::init`** - translate the bootloader memory map into a
   `&[PhysRange]` of usable RAM (holes stay reserved) and configure a `static`
   allocator over the span.
2. **A `Provenance` strategy for the direct map** - `SummaryBuddyAllocator` keeps
   metadata in-pool, so it needs a pointer to reach it. It carries a `Provenance`
   generic (`HhdmProv` here) and obtains that pointer itself: `create(phys)` adds
   the HHDM offset and *creates an allocation* at the result, via an asm block
   that is a runtime no-op but opaque to the compiler, rather than an unsound bare
   `addr as *mut u8`. `destroy` ends that allocation before the frame is handed
   out, so the recipient's own allocation over the same memory cannot alias it.
3. **`CpuId`** - `current_cpu()`, here `0` for a uniprocessor toy.
4. **`InterruptControl`** - the magazine's lock is made interrupt-safe with an
   `X86Irq` strategy (`pushfq; cli` to enter, `popfq` to leave). *Scope:* this toy
   installs no IDT and never runs `sti`, so it runs with interrupts masked and
   never takes one - wiring `X86Irq` shows the hook compiling and running in the
   boot path (every lock acquire really does `pushfq; cli`), not deadlock-avoidance
   under a live ISR (left as future work; the reentrancy properties are
   unit-tested in the library's `src/test/lock.rs`).
5. **`PhysicalAllocator`** - just call `allocate_physical` / `deallocate_physical`.

## Prerequisites

Nightly Rust with `rust-src` plus:

```bash
rustup component add llvm-tools-preview   # objcopy used by bootimage
cargo install bootimage                   # wraps the kernel ELF into a disk image
# and a system QEMU:
#   Debian/Ubuntu:  sudo apt install qemu-system-x86
#   Arch:           sudo pacman -S qemu-system-x86
#   macOS:          brew install qemu
```

## Run

```bash
cd kernel-demo
cargo run
```

`cargo run` builds the kernel for the built-in bare-metal target
`x86_64-unknown-none` (via `build-std`), hands the ELF to `bootimage` to produce a
bootable BIOS image, and launches QEMU with `-serial stdio`. Real captured output
from a 128 MiB QEMU guest:

```
=== frame-alloc toy kernel ===
HHDM (direct map) offset: 0x18000000000
managing [0x200000 .. 0x7fe0000)  (125 MiB span, 2 usable region(s))
  [after init] total 124028 KiB · free 124028 KiB · largest run 1024 KiB

allocate_physical(1 frame)  -> 0x27b000
allocate_physical(4 frames) -> 0x27c000
  [with 5 frames out] total 124028 KiB · free 124008 KiB · largest run 1024 KiB
read/write through the frame's direct map: OK

freed both — buddies coalesce back.
  [after free] total 124028 KiB · free 124028 KiB · largest run 1024 KiB

── DepotAllocator<SummaryBuddyAllocator, …, X86Irq> ──
alloc 0x4005000 -> free -> alloc 0x4005000
re-alloc hit the per-CPU cache (lock taken with interrupts off).

=== all checks passed — halting ===
```

Note the free-bytes round-trip (`124028 -> 124008 -> 124028`): the buddy coalesces
exactly back to baseline. The 4-frame block at `0x27c000` is order-2 aligned, and
the magazine returns the just-freed frame (`0x4005000`) on re-alloc - a per-CPU
cache hit with no backend round-trip.

QEMU keeps running after the halt (`-no-shutdown`); quit with `Ctrl-A` then `X`,
or `Ctrl-C`. Give the VM more RAM with `cargo run -- -m 512M` if you like.

### Headless / scripted boot

The kernel ends in a `hlt` loop rather than powering off, so when capturing
output non-interactively, run QEMU directly under a timeout (exit code 124 is the
expected "killed at the halt loop", *after* all output has printed):

```bash
cargo bootimage
timeout 20 qemu-system-x86_64 \
  -drive format=raw,file=target/x86_64-unknown-none/debug/bootimage-kernel-demo.bin \
  -serial stdio -display none --no-reboot
```

## Build requirements

Three toolchain details are important - all configured in `.cargo/config.toml`:

- **Non-PIE link.** Modern `x86_64-unknown-none` defaults to a
  position-independent executable (every segment based at vaddr 0). The
  `bootloader` 0.9 ELF loader can't relocate a PIE kernel. We force a fixed, non-PIE load base with
  `rustflags = ["-C", "relocation-model=static", "-C", "link-arg=-no-pie"]`. 
- **Built-in target, not a `.json` spec.** Recent nightlies gate custom JSON target
  specs behind `-Zjson-target-spec`, so we use the built-in `x86_64-unknown-none`
  (already soft-float, no-SSE, no red zone - no custom spec needed).
- **Headless QEMU needs `-display none`** or it fails trying to open a window.

## Notes

- **Bootloader 0.9** is used for minimal friction (single crate, `cargo run`
  boots). The glue is near-identical on 0.11; only the `BootInfo`/build wiring
  differs.
- **Single core.** The allocator is concurrency-safe; this demo just doesn't
  bring up other CPUs. `OneCpu` is where you'd plug a real per-CPU id for SMP.
- The kernel image itself is marked reserved by the bootloader, so it never
  appears in the usable ranges - no risk of the allocator handing out its own code.

## External references

- <https://os.phil-opp.com/minimal-rust-kernel/>
- <https://wiki.osdev.org/UART>
- <https://wiki.osdev.org/Serial_Ports>