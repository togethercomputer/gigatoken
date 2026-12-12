//! Pretokenization: split documents into pretokens following a tokenizer's
//! pretokenization regex.
//!
//! The production implementations live in `fast` (one submodule per scheme:
//! `fast::r50k` for GPT-2, `fast::cl100k` for GPT-4, ...), selected via
//! [`PretokenizerType`]. Superseded designs (state machine, combinator,
//! SIMD prototypes) live in [`reference`] as benchmark baselines and test
//! oracles — nothing there runs in the encode path.
//!
//! The main entry points are:
//! - `pretokenize_as_iter`: iterate pretokens of a `&[u8]` (r50k scheme)
//! - `PretokenizerType::pretokenize`: iterate pretokens of any scheme
//! - `Pretokenize` trait: `doc.pretokens()` on any `&[u8]`
//! - `pretokenize_par_bytes`: parallel pretokenization with document splitting and counting

pub(crate) use crate::pretokenize::pretoken::Pretoken;
use crate::pretokenize::pretokenize_traits::{
    ParallelMergeCounts, PretokenCountable,
};
use crate::input::Resource;
use rayon::prelude::*;
use std::collections::HashMap;

pub mod fast;
mod options;
mod pretoken;
pub(crate) mod pretokenize_traits;
pub mod reference;
mod unicode;

pub use fast::{
    FastCl100kPretokenizer, FastDeepSeekV3Pretokenizer, FastOlmo3Pretokenizer,
    FastQwen2Pretokenizer, FastQwen35Pretokenizer, FastR50kPretokenizer,
};
pub use options::{FastPretokenizerDispatch, PretokenizerType};
pub use reference::state_machine::PretokenizerIter;

/// Default document separator used in common training corpora.
pub const DEFAULT_SEPARATOR: &[u8] = b"<|endoftext|>";

/// Iterate the pretokens of `bytes` using the production (r50k) pretokenizer.
#[inline]
pub fn pretokenize_as_iter(bytes: &[u8]) -> FastR50kPretokenizer<'_> {
    FastR50kPretokenizer::new(bytes)
}

// ---------------------------------------------------------------------------
// Batched pretoken pulling (the encode loop's input interface)
// ---------------------------------------------------------------------------

/// Chunk size of [`PretokenSpans::fill_spans_keyed`] — the live entries of
/// one [`SpanBatch`] fill.
pub const PRETOKEN_CHUNK: usize = 256;

/// Both 64-bit halves of the per-length pack mask, in scalar ALU ops. A
/// u128 `MAX >> s` lowers to a multi-instruction sequence and the 16-entry
/// table this replaces put a dependent L1 load (2.43% of process) on the
/// `n → key → store` chain; per-half variable shifts are single 1-cycle
/// ops, so the halves cost two independent 3-deep chains and no load port.
/// The length tag (`n << 120`) touches only the high half and is OR'd in
/// by the caller. `const`: the phase-B emission loop's `PACK_MASK_TABLE`
/// (see `fast::mask`) is built from this at compile time, so the ALU and
/// table forms cannot drift apart.
#[inline(always)]
pub(crate) const fn pack_mask_halves(n: usize) -> (u64, u64) {
    debug_assert!(n >= 1 && n <= 15);
    let s = (n * 8) as u32;
    let lo = if n < 8 { u64::MAX >> (64u32.wrapping_sub(s) & 63) } else { u64::MAX };
    let hi = if n > 8 { u64::MAX >> (128u32.wrapping_sub(s) & 63) } else { 0 };
    (lo, hi)
}

// The key packers below (`pack_pretoken_key`, `fill_spans_keyed_with_buf`,
// phase B of the two-phase walker) read span bytes as native-endian words
// and mask, and the emit loop stores packed token lanes as one native-endian
// word — all little-endian layouts. A big-endian build would silently
// produce wrong keys and swapped tokens, so refuse to compile instead.
#[cfg(target_endian = "big")]
compile_error!("gigatoken's key packing and token-lane stores assume little-endian byte order");

/// Pack a pretoken of ≤ 15 bytes into a `u128` cache key: bytes in the low
/// 15 lanes, length in the top byte (so keys of different lengths never
/// collide, and a real key is never 0). Returns `None` for longer
/// pretokens, which use the slice-keyed fallback map.
///
/// Gathers with a copy. A pretoken that sits in a larger buffer packs
/// faster through [`pack_pretoken_key_in`].
#[inline(always)]
pub(crate) fn pack_pretoken_key(bytes: &[u8]) -> Option<u128> {
    pack_pretoken_key_in(bytes, bytes.len())
}

/// [`pack_pretoken_key`] of `rest[..n]`, where `rest` runs from the
/// pretoken's first byte to the end of its buffer. While 16 bytes remain in
/// `rest` this is one unaligned 16-byte load and a mask, with neither a
/// variable-length `memcpy` nor per-byte branching; closer to the end it
/// copies, since a wider load would read past the allocation (undefined
/// behavior even when masked off). Both produce the identical key.
#[inline(always)]
pub(crate) fn pack_pretoken_key_in(rest: &[u8], n: usize) -> Option<u128> {
    debug_assert!(n <= rest.len());
    if n > 15 {
        return None;
    }
    if n == 0 {
        // Empty pretokens (possible through the public API, never from a
        // pretokenizer) pack to key 0, which the short table reserves as
        // its empty sentinel — the encode loop routes key 0 to the long
        // map.
        return Some(0);
    }
    let low = if let Some(w) = rest.first_chunk::<16>() {
        let v = u128::from_le_bytes(*w);
        let (mask_lo, mask_hi) = pack_mask_halves(n);
        ((v as u64 & mask_lo) as u128) | ((((v >> 64) as u64 & mask_hi) as u128) << 64)
    } else {
        // Within 16 bytes of the buffer end: gather with a plain copy
        // (≤ 15 bytes). Lanes past `n` stay zero, so no mask is needed.
        let mut lanes = [0u8; 16];
        lanes[..n].copy_from_slice(&rest[..n]);
        u128::from_le_bytes(lanes)
    };
    Some(low | ((n as u128) << 120))
}

/// Hash of a packed pretoken key. Quality is noncritical for correctness
/// (the table compares full keys), but every consumer — the fill loops
/// (`fill_spans_keyed_with{,_buf}`, `fill_spans_two_phase`),
/// `ShortPretokenCache::grow`'s rehash, and the vocab-seeding paths
/// (`seeded_pretoken_cache`, `add_special_token`, `fork_sized`) — must
/// compute the same function of the key: the arms below produce different
/// values and may never mix in one process image. On aarch64 the arm is
/// picked at compile time; on x86_64 it is picked per process by
/// [`crc_hash_selected`], an immutable pure function of the CPU — this
/// entry point branches on that bit (cheap at the cold/slow sites that
/// use it, including the test-only [`fill_spans_keyed_with`]), and the
/// two hot fill loops instead embed one arm per monomorphization,
/// dispatched once per fill on the same bit (see [`fill_span_hash`]), so
/// the same key always hashes the same way. All
/// arms map key 0 to hash 0, which the fill loops' long-pretoken route
/// stores.
#[inline(always)]
pub(crate) fn pretoken_key_hash(key: u128) -> u64 {
    // Note: `crc` is in the default feature set for aarch64-apple-darwin
    // but NOT for aarch64-unknown-linux-gnu — generic aarch64 Linux builds
    // need `-C target-feature=+crc` (e.g. via RUSTFLAGS) to get this fast
    // hash; without it they silently take the multiply fold below.
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        // Hardware CRC32: two 3-cycle ops replace the 5-op multiply fold.
        // Linear over GF(2), so the low bits (the table index) see every
        // key bit; 32 bits suffice for any table under 2^32 slots.
        use core::arch::aarch64::__crc32d;
        // SAFETY: gated on the `crc` target feature at compile time.
        unsafe { __crc32d(__crc32d(0, key as u64), (key >> 64) as u64) as u64 }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crc_hash_selected() {
            // SAFETY: `crc_hash_selected` verified SSE4.2 support (or the
            // build enables it statically, folding this branch away).
            unsafe { pretoken_key_hash_crc32c(key) }
        } else {
            pretoken_key_hash_fold(key)
        }
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "crc"), target_arch = "x86_64")))]
    {
        pretoken_key_hash_fold(key)
    }
}

/// The multiply-fold arm of [`pretoken_key_hash`]: one folded multiply,
/// the cheapest mix whose low bits still see every key bit. Every target
/// can execute it; it is the process's hash wherever no hardware CRC arm
/// applies. Maps key 0 to hash 0 (0 · M = 0).
#[allow(dead_code)] // no cfg arm references it under aarch64 + crc
#[inline(always)]
fn pretoken_key_hash_fold(key: u128) -> u64 {
    let lo = key as u64;
    let hi = (key >> 64) as u64;
    let mut h = (lo ^ hi.rotate_right(25)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 32;
    h
}

/// The hardware CRC32C (SSE4.2) arm of [`pretoken_key_hash`]: same shape
/// and rationale as the aarch64 CRC32 arm — linear over GF(2) so the low
/// bits (the table index) see every key bit, 3-cycle latency and one µop
/// per `crc32` on Zen 2 (two chained ops vs the 5-op multiply fold), and
/// `_mm_crc32_u64(0, 0) == 0` preserves the key 0 -> hash 0 property the
/// fill loops' long-pretoken route stores.
///
/// `sse4.2` is NOT in baseline x86-64, so distributed wheels cannot gate
/// this arm at compile time; it is instead selected per process by
/// [`crc_hash_selected`] and reached only through call sites guarded by
/// that bit. Builds with `sse4.2` statically enabled (`-C
/// target-cpu=znver2`, any x86-64-v2+ setting) fold the guards away and
/// keep the pure-CRC codegen of a compile-time arm.
///
/// # Safety
///
/// The CPU must support SSE4.2: callers reach this only after
/// [`crc_hash_selected`] returned true (directly, or structurally via a
/// `fill_span_hash::<true>` monomorphization — see its contract), or from
/// a build with `sse4.2` statically enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline]
unsafe fn pretoken_key_hash_crc32c(key: u128) -> u64 {
    use core::arch::x86_64::_mm_crc32_u64;
    // SAFETY: SSE4.2 is enabled on this function; the caller (per the
    // contract above) only reaches it on a CPU that has it.
    unsafe { _mm_crc32_u64(_mm_crc32_u64(0, key as u64), (key >> 64) as u64) }
}

/// Does this process hash pretoken keys with CRC32C (x86_64)? A pure
/// function of the CPU, so one immutable answer for the process lifetime:
/// [`pretoken_key_hash`] and every fill-loop dispatch branch on this same
/// bit, which is what keeps the one-hash-per-process invariant airtight
/// without a per-key runtime check in the hot loops. std caches the
/// CPUID result, so after the first call this is a relaxed atomic load +
/// bit test; builds with `sse4.2` statically enabled const-fold it to
/// `true`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn crc_hash_selected() -> bool {
    std::arch::is_x86_feature_detected!("sse4.2")
}

/// Per-span hash for the monomorphized fill-loop bodies:
/// [`pretoken_key_hash`] with the x86_64 per-process selection hoisted
/// out of the per-span path. On x86_64 the two instantiations embed one
/// arm each, and each is reachable only under the matching value of
/// [`crc_hash_selected`]:
///
/// - `X86_CRC = true` bodies are called exclusively from the
///   `#[target_feature(enable = "sse4.2")]` fill wrappers, which their
///   dispatchers enter only when `crc_hash_selected()` is true;
/// - `X86_CRC = false` bodies are called exclusively from the dispatchers'
///   other arm, i.e. only when `crc_hash_selected()` is false (with
///   `sse4.2` statically enabled that arm is statically dead).
///
/// So every instantiation agrees with what [`pretoken_key_hash`] returns
/// for the same key in the same process. Off x86_64 the parameter is
/// ignored and this IS [`pretoken_key_hash`].
#[inline(always)]
pub(crate) fn fill_span_hash<const X86_CRC: bool>(key: u128) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if X86_CRC {
            // Reachability contract: only the sse4.2-gated fill wrappers
            // instantiate `X86_CRC = true`, so the selection bit must hold.
            debug_assert!(crc_hash_selected());
            // SAFETY: the `true` instantiation is only reachable from the
            // sse4.2-gated fill wrappers (see the contract above), so the
            // CPU has SSE4.2.
            unsafe { pretoken_key_hash_crc32c(key) }
        } else {
            pretoken_key_hash_fold(key)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pretoken_key_hash(key)
    }
}

/// One batch slot: a pretoken span with its packed cache key and key hash,
/// as one 32-byte record (half a cache line, never straddling one thanks
/// to the alignment).
///
/// AoS instead of the previous three parallel arrays for dataflow on both
/// sides: the fill loops store one record with two `stp`s on a single
/// store stream (the parallel arrays cost 4 store µops across 3 streams —
/// the split u128 key store alone was two), and the probe loop's per-`i`
/// `(key, hash)` read touches one cache line instead of three.
///
/// `meta` carries the field the consumer needs next, keyed on `key`:
/// - `key != 0` (short pretoken, ≤ 15 bytes): `meta` is the full 64-bit
///   key hash. The span length rides in the key's top byte, so `ptr` +
///   `key >> 120` reconstructs the span on the (rare) slow path.
/// - `key == 0` (long pretoken, or an empty span through the public
///   adapter): `meta` is the span length in bytes. The hash is not stored:
///   the long route never probes the short table, and
///   `pretoken_key_hash(0) == 0` is what the old layout recorded anyway.
///   Prefetching `meta` as if it were a hash touches an arbitrary
///   (masked, in-bounds) table line — harmless, long pretokens are rare.
///
/// Fields are `pub(crate)`: only the in-crate fill loops may write entries
/// (safe external writes of an arbitrary `ptr`/`key` would let safe code
/// drive [`SpanBatch::span`]'s `from_raw_parts` with garbage — see the
/// [`PretokenSpans`] safety contract).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(crate) struct BatchEntry {
    pub(crate) key: u128,
    pub(crate) ptr: *const u8,
    pub(crate) meta: u64,
}

const _: () = assert!(std::mem::size_of::<BatchEntry>() == 32);

impl BatchEntry {
    /// Span length, independent of the short/long route.
    #[inline(always)]
    pub(crate) fn span_len(&self) -> usize {
        if self.key != 0 { (self.key >> 120) as usize } else { self.meta as usize }
    }
}

/// Readable slack entries past a full chunk, so the emit loop's
/// prefetch-ahead `entries[i + D].meta` load needs no index clamp (a
/// per-pretoken `add + cmp + csel` in the hottest loop). Slack entries
/// are never written by a fill; prefetching a stale or zero `meta`
/// requests an arbitrary masked (in-bounds) table line — harmless.
pub(crate) const SPAN_BATCH_SLACK: usize = 16;

/// One chunk of pretoken spans with their packed cache keys (0 = longer
/// than 15 bytes, routed to the slice-keyed fallback map) and key hashes,
/// filled by [`PretokenSpans::fill_spans_keyed`]. See [`BatchEntry`] for
/// the record layout. Fills only ever write the first [`PRETOKEN_CHUNK`]
/// entries; the tail is prefetch slack (see [`SPAN_BATCH_SLACK`]).
pub struct SpanBatch<'a> {
    /// `pub(crate)`: writable only by the in-crate fill loops, which uphold
    /// the [`PretokenSpans`] safety contract on every entry they write.
    pub(crate) entries: [BatchEntry; PRETOKEN_CHUNK + SPAN_BATCH_SLACK],
    /// The entries' `ptr`s borrow the spans' backing storage.
    _spans: std::marker::PhantomData<&'a [u8]>,
}

impl<'a> SpanBatch<'a> {
    pub fn new() -> Self {
        SpanBatch {
            entries: [BatchEntry { key: 0, ptr: std::ptr::null(), meta: 0 };
                PRETOKEN_CHUNK + SPAN_BATCH_SLACK],
            _spans: std::marker::PhantomData,
        }
    }

    /// Reconstruct entry `i`'s span.
    ///
    /// # Safety
    /// Entry `i` must have been written by the most recent fill (`i` below
    /// its returned count), so `ptr` still points at a live span of `'a`.
    #[inline(always)]
    pub unsafe fn span(&self, i: usize) -> &'a [u8] {
        let e = &self.entries[i];
        // SAFETY: per the contract, `ptr` points at `span_len()` live bytes.
        unsafe { std::slice::from_raw_parts(e.ptr, e.span_len()) }
    }
}

impl Default for SpanBatch<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// A source of pretoken spans, pulled a chunk at a time with their cache
/// keys derived on the way out.
///
/// `Tokenizer::memoized_encode` consumes pretokens through this instead of
/// `Iterator` for codegen reasons: pulling happens in a dedicated
/// out-of-line loop, so the pretokenizer state is register-allocated
/// across the whole chunk (inlined into the register-starved encode loop
/// it lives in stack slots, ~9 cycles/pretoken of spill traffic on Zen 2).
/// Key packing, hashing, and the cache-line prefetch ride along in the
/// same loop because the span walker is a serial dependency chain (IPC
/// ~1.7 standalone): the independent per-span key math fills its idle
/// issue slots nearly for free, where a separate pass paid for it in full.
///
/// # Safety
///
/// The consumer trusts every fill unconditionally: after
/// [`Self::fill_spans_keyed`] returns `n`, the emit loop calls
/// [`SpanBatch::span`] (a raw `from_raw_parts`) on any entry `i < n`.
/// Implementations must therefore uphold, for every call returning `n`:
///
/// - `batch.entries[0..n]` were all written by THIS call (no stale entries
///   counted), and
/// - each written entry holds a valid `(ptr, len)` into caller-live input
///   bytes of lifetime `'a`: `ptr` non-null and readable for
///   [`BatchEntry::span_len`] bytes, with `key`/`meta` derived from exactly
///   those bytes via `pack_pretoken_key`/`pretoken_key_hash` semantics.
///
/// The entry fields are `pub(crate)`, so implementations outside this
/// crate cannot write entries at all and can only soundly return 0; the
/// in-crate fill helpers (`fill_spans_keyed_with{,_buf}`,
/// `fill_spans_two_phase`) uphold the contract.
pub unsafe trait PretokenSpans<'a> {
    /// Fill `batch` from the front with the next pretoken spans, calling
    /// `prefetch(hash)` for each. Returns how many were written; a short
    /// count (including 0) means the input is exhausted. (Recomputing the
    /// hash at the consumer instead of storing it here measured 4% slower
    /// end to end: the extra multiply sits on the probe loop's critical
    /// path, while this loop has store slots to spare.)
    fn fill_spans_keyed(&mut self, batch: &mut SpanBatch<'a>, prefetch: &impl Fn(u64)) -> usize;
}

/// Shared body of the iterator-backed [`PretokenSpans`] implementations
/// (spans with no single backing buffer): pull spans from `next` and derive
/// each one's key, hash, and prefetch on the way out. `#[inline(always)]`
/// so each `#[inline(never)]` implementation fuses it with its span walker
/// into a single out-of-line loop (see the trait docs for why that fusion
/// matters). Sources that walk one backing slice use
/// [`fill_spans_keyed_with_buf`] instead.
///
/// No production caller walks this path — the concrete pretokenizers and
/// the dispatch enum all fill through [`fill_spans_keyed_with_buf`] or
/// `fast::fill_spans_two_phase` — so unlike those two, it takes no
/// CRC-monomorphized wrapper: [`pretoken_key_hash`]'s per-span dispatch
/// branch (same process-immutable [`crc_hash_selected`] bit, so hash
/// values agree with every other site) is irrelevant off the hot path.
#[inline(always)]
pub(crate) fn fill_spans_keyed_with<'a>(
    mut next: impl FnMut() -> Option<&'a [u8]>,
    batch: &mut SpanBatch<'a>,
    prefetch: &impl Fn(u64),
) -> usize {
    let mut n = 0;
    while n < PRETOKEN_CHUNK {
        let Some(span) = next() else { break };
        let (key, h) = match pack_pretoken_key(span) {
            Some(key) => (key, pretoken_key_hash(key)),
            None => (0, 0),
        };
        prefetch(h);
        // Long (and empty) spans record their length; short spans their
        // hash (see `BatchEntry::meta`).
        let meta = if key != 0 { h } else { span.len() as u64 };
        batch.entries[n] = BatchEntry { key, ptr: span.as_ptr(), meta };
        n += 1;
    }
    n
}

/// [`fill_spans_keyed_with`] for span sources that walk a single backing
/// slice, with `next` yielding `(start, end)` byte offsets into `bytes`.
/// Knowing the buffer removes the two data-dependent branches of
/// [`pack_pretoken_key`] from the per-span path:
///
/// - the `> 15` long-pretoken route becomes a select — for a long span the
///   16-byte load sits entirely inside the span, so it needs no guard, and
///   the select (not the mask clamp) provides the key-0 routing;
/// - the per-span remaining-length check becomes one buffer-end bound,
///   hoisted per fill and false only for short spans starting in the last
///   15 bytes of `bytes` — once per input, so the branch predicts
///   ~perfectly.
///
/// Empty spans cannot occur (`next` contract: `start < end`), so the key-0
/// route is exactly "longer than 15 bytes", as in the fallible packer.
#[inline(always)]
pub(crate) fn fill_spans_keyed_with_buf<'a>(
    bytes: &'a [u8],
    next: impl FnMut() -> Option<(usize, usize)>,
    batch: &mut SpanBatch<'a>,
    prefetch: &impl Fn(u64),
) -> usize {
    // Hash-arm dispatch, once per fill — see [`fill_spans_keyed_with`].
    #[cfg(target_arch = "x86_64")]
    if crc_hash_selected() {
        // SAFETY: `crc_hash_selected` verified SSE4.2 support.
        return unsafe { fill_spans_keyed_with_buf_crc(bytes, next, batch, prefetch) };
    }
    fill_spans_keyed_with_buf_impl::<false>(bytes, next, batch, prefetch)
}

/// The SSE4.2 (CRC-hash) monomorphization of [`fill_spans_keyed_with_buf`].
///
/// # Safety
///
/// The CPU must support SSE4.2 ([`crc_hash_selected`] must have returned
/// true).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn fill_spans_keyed_with_buf_crc<'a>(
    bytes: &'a [u8],
    next: impl FnMut() -> Option<(usize, usize)>,
    batch: &mut SpanBatch<'a>,
    prefetch: &impl Fn(u64),
) -> usize {
    fill_spans_keyed_with_buf_impl::<true>(bytes, next, batch, prefetch)
}

/// [`fill_spans_keyed_with_buf`]'s loop body, monomorphized on the hash
/// arm (`X86_CRC` — see [`fill_span_hash`]'s reachability contract).
#[inline(always)]
fn fill_spans_keyed_with_buf_impl<'a, const X86_CRC: bool>(
    bytes: &'a [u8],
    mut next: impl FnMut() -> Option<(usize, usize)>,
    batch: &mut SpanBatch<'a>,
    prefetch: &impl Fn(u64),
) -> usize {
    // A 16-byte load at `start` is in bounds iff `start < tail_lim`.
    let tail_lim = bytes.len().saturating_sub(15);
    let mut n = 0;
    while n < PRETOKEN_CHUNK {
        let Some((start, end)) = next() else { break };
        debug_assert!(start < end && end <= bytes.len());
        // SAFETY: `next` returns in-bounds span boundaries.
        let span = unsafe { bytes.get_unchecked(start..end) };
        let len = end - start;
        let long = len > 15;
        // `|` not `||`: one combined test, taken for all but the tail spans.
        let key = if long | (start < tail_lim) {
            // SAFETY: `start < tail_lim` puts `start + 16` within `bytes`;
            // a long span (len ≥ 16) contains its own first 16 bytes.
            let v = unsafe { (bytes.as_ptr().add(start) as *const u128).read_unaligned() };
            let m = len.min(15);
            let (mask_lo, mask_hi) = pack_mask_halves(m);
            let lo = (v as u64) & mask_lo;
            let hi = ((v >> 64) as u64 & mask_hi) | ((m as u64) << 56);
            let packed = (lo as u128) | ((hi as u128) << 64);
            if long { 0 } else { packed }
        } else {
            // Short span starting in the buffer's last 15 bytes: gather
            // with a plain copy, once per input. Lanes past `len` stay
            // zero, so no mask is needed.
            let mut lanes = [0u8; 16];
            lanes[..len].copy_from_slice(span);
            u128::from_le_bytes(lanes) | ((len as u128) << 120)
        };
        let h = fill_span_hash::<X86_CRC>(key);
        prefetch(h);
        // Long spans record their length instead of the (unused) hash —
        // see `BatchEntry::meta`.
        let meta = if long { len as u64 } else { h };
        batch.entries[n] = BatchEntry { key, ptr: span.as_ptr(), meta };
        n += 1;
    }
    n
}

/// Adapter giving any pretoken iterator (reference pretokenizers, tests,
/// custom sources) the [`PretokenSpans`] interface. The `Fast*`
/// pretokenizers implement the trait directly over their walker state
/// instead (see `fast::fill_spans_keyed_mask`): routing them through
/// `Iterator::next` left the (large, `#[inline(always)]`) `next_span`
/// un-inlined behind a real call — measured cost in
/// `fast::fill_spans_keyed_mask`'s docs.
pub struct SpanIter<I>(pub I);

// SAFETY: delegates to `fill_spans_keyed_with`, which writes exactly the
// first `n` entries from the iterator's live `'a` spans.
unsafe impl<'a, I: Iterator<Item = Pretoken<'a>>> PretokenSpans<'a> for SpanIter<I> {
    #[inline(never)]
    fn fill_spans_keyed(&mut self, batch: &mut SpanBatch<'a>, prefetch: &impl Fn(u64)) -> usize {
        fill_spans_keyed_with(|| self.0.next().map(|p| p.0), batch, prefetch)
    }
}

// ---------------------------------------------------------------------------
// Pretokenize trait — Layer 3
// ---------------------------------------------------------------------------

/// Anything that can be split into a stream of pretokens.
pub trait Pretokenize {
    fn pretokens(&self) -> FastR50kPretokenizer<'_>;
}

impl Pretokenize for [u8] {
    fn pretokens(&self) -> FastR50kPretokenizer<'_> {
        pretokenize_as_iter(self)
    }
}

// ---------------------------------------------------------------------------
// Pretoken-safe document splitting
// ---------------------------------------------------------------------------

/// Split `bytes` into ranges of roughly `target` bytes whose boundaries are
/// pretoken boundaries under every supported pretokenization scheme, so
/// encoding the ranges independently and concatenating the token streams is
/// identical to encoding `bytes` in one pass.
///
/// A boundary sits on a space that is preceded by an ASCII alphanumeric and
/// followed by an ASCII letter ("…word word…"). No scheme's pretoken can
/// cross such a point: whitespace only attaches to adjacent pretokens as a
/// single *leading* space of a following word (` ?\p{L}+` and friends), and
/// the only trailing attachments are `[\r\n]*`, which cannot contain a
/// space. Letter/digit runs cannot contain a space either, and the
/// all-whitespace rules (`\s+(?!\S)`, `\s*[\r\n]+`, …) never see a run that
/// crosses the boundary because the preceding byte is alphanumeric. The
/// three ASCII bytes also cannot sit inside a multi-byte UTF-8 character.
///
/// `added_tokens` are the byte sequences matched atomically *before*
/// pretokenization (see `Tokenizer::encode_with_added_tokens`), each paired
/// with its `rstrip` flag; a candidate boundary is rejected when an
/// occurrence of one straddles it, since the halves would otherwise be
/// BPE-encoded as plain text. Only tokens that contain a space can ever
/// straddle a boundary (every boundary sits on a space byte), so for typical
/// vocabularies the check costs nothing. If no occurrence crosses a
/// boundary, greedy leftmost-longest matching restarted there reproduces the
/// single-pass matches: the matcher's only state is its scan position, and
/// no match can carry it across the boundary.
///
/// An `rstrip` token absorbs the whitespace after its match, so a boundary
/// is also rejected when such an occurrence ends exactly at it — the space
/// opening the next chunk would encode as plain text instead of being
/// absorbed. (`lstrip` needs no counterpart: a boundary space preceding a
/// match lands at the start of the next chunk and is trimmed identically
/// there, and a boundary can never sit inside a longer whitespace run
/// because the byte before it must be alphanumeric.)
pub fn safe_split_ranges(
    bytes: &[u8],
    target: usize,
    added_tokens: &[(&[u8], bool)],
) -> Vec<std::ops::Range<usize>> {
    let blockers: Vec<memchr::memmem::Finder> = added_tokens
        .iter()
        .filter(|(t, _)| t.contains(&b' '))
        .map(|(t, _)| memchr::memmem::Finder::new(t))
        .collect();
    let max_blocker = blockers.iter().map(|f| f.needle().len()).max().unwrap_or(0);
    // rstrip tokens can only end at a boundary when their last byte is the
    // alphanumeric byte before the boundary space.
    let end_blockers: Vec<&[u8]> = added_tokens
        .iter()
        .filter(|(t, rstrip)| *rstrip && t.last().is_some_and(u8::is_ascii_alphanumeric))
        .map(|&(t, _)| t)
        .collect();
    // Whether an added-token occurrence spans the cut between `p - 1` and
    // `p`. Such an occurrence must start within `max_blocker - 1` bytes
    // before `p`, so searching a window of that radius is exhaustive.
    let cuts_added_token = |p: usize| -> bool {
        let lo = p.saturating_sub(max_blocker.saturating_sub(1));
        let hi = (p + max_blocker.saturating_sub(1)).min(bytes.len());
        blockers.iter().any(|f| {
            f.find_iter(&bytes[lo..hi])
                .any(|s| lo + s < p && lo + s + f.needle().len() > p)
        })
    };
    // Whether an rstrip added-token occurrence ends exactly at `p`.
    let ends_rstrip_token = |p: usize| end_blockers.iter().any(|t| bytes[..p].ends_with(t));
    let len = bytes.len();
    let target = target.max(1);
    let mut out = Vec::new();
    let mut start = 0;
    'chunks: while start < len {
        let mut probe = start + target;
        while probe + 1 < len {
            if bytes[probe] == b' '
                && bytes[probe - 1].is_ascii_alphanumeric()
                && bytes[probe + 1].is_ascii_alphabetic()
                && !(max_blocker > 0 && cuts_added_token(probe))
                && !(!end_blockers.is_empty() && ends_rstrip_token(probe))
            {
                out.push(start..probe);
                start = probe;
                continue 'chunks;
            }
            probe += 1;
        }
        out.push(start..len);
        break;
    }
    if out.is_empty() {
        out.push(0..0);
    }
    out
}

// ---------------------------------------------------------------------------
// Parallel pretokenization with document splitting
// ---------------------------------------------------------------------------

/// Pretokenize `bytes` in parallel, splitting documents on `separator`.
/// Returns a map of pretoken → count.
pub fn pretokenize_par_bytes<'a>(
    bytes: &'a [u8],
    separator: &'a [u8],
) -> HashMap<Pretoken<'a>, usize, rustc_hash::FxBuildHasher> {
    let start_time = std::time::Instant::now();
    let n_threads = rayon::current_num_threads();
    eprintln!("Using {n_threads} threads for pretokenization");

    let chunks = bytes.par_document_chunks(separator, n_threads);

    let merged_counts = chunks
        .into_par_iter()
        .map(|doc_iter| {
            doc_iter
                .flat_map(|doc| doc.pretokens())
                .pretoken_count()
        })
        .par_merge_counts();

    let time_elapsed = start_time.elapsed();
    eprintln!("Pretokenization took {time_elapsed:?}");

    merged_counts
}


#[cfg(test)]
mod test {
    use itertools::Itertools;
    use std::fs;

    use super::*;

    const GPT2_REGEX: &str =
        r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

    /// Load the first `max_bytes` of ~/data/owt_train.txt, truncated to a UTF-8 boundary.
    fn load_owt(max_bytes: usize) -> Vec<u8> {
        let data_dir = std::env::home_dir().unwrap().join("data");
        let all_bytes =
            fs::read(data_dir.join("owt_train.txt")).expect("Could not read ~/data/owt_train.txt");
        let mut end = max_bytes.min(all_bytes.len());
        while end > 0 && std::str::from_utf8(&all_bytes[..end]).is_err() {
            end -= 1;
        }
        all_bytes[..end].to_vec()
    }

    /// `safe_split_ranges` must produce boundaries that no pretoken crosses,
    /// for every supported scheme: pretokenizing the ranges independently and
    /// concatenating must equal pretokenizing the whole input in one pass.
    #[test]
    fn test_safe_split_ranges_pretoken_equivalent() {
        let input = load_owt(2_000_000);

        let ranges = safe_split_ranges(&input, 10_000, &[]);
        assert!(ranges.len() > 100, "expected many splits, got {}", ranges.len());
        // Ranges must cover the input contiguously.
        assert_eq!(ranges.first().unwrap().start, 0);
        assert_eq!(ranges.last().unwrap().end, input.len());
        for w in ranges.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }

        fn collect<'a, I: Iterator<Item = Pretoken<'a>>>(it: I) -> Vec<&'a [u8]> {
            it.map(|p| p.0).collect()
        }

        macro_rules! check_scheme {
            ($name:literal, $ctor:path) => {
                let whole = collect($ctor(&input));
                let split: Vec<&[u8]> = ranges
                    .iter()
                    .flat_map(|r| collect($ctor(&input[r.clone()])))
                    .collect();
                assert_eq!(whole, split, "scheme {} differs across safe splits", $name);
            };
        }
        check_scheme!("r50k", FastR50kPretokenizer::new);
        check_scheme!("cl100k", FastCl100kPretokenizer::new);
        check_scheme!("qwen2", FastQwen2Pretokenizer::new);
        check_scheme!("qwen3_5", FastQwen35Pretokenizer::new);
        check_scheme!("olmo3", FastOlmo3Pretokenizer::new);
        check_scheme!("deepseek_v3", FastDeepSeekV3Pretokenizer::new);
    }

    /// Deterministic LCG word soup so word lengths vary and split probes
    /// hit `special` (followed by `sep`) at every possible phase.
    fn lcg_words(special: &[u8], sep: &[u8], period: usize) -> Vec<u8> {
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as usize
        };
        let words: [&[u8]; 5] = [b"alpha ", b"be ", b"gamma7 ", b"x ", b"delta "];
        let mut input = Vec::new();
        for _ in 0..4000 {
            input.extend_from_slice(words[next() % words.len()]);
            if next() % period == 0 {
                input.extend_from_slice(special);
                input.extend_from_slice(sep);
            }
        }
        input
    }

    /// Boundaries must never cut an occurrence of a space-containing added
    /// token, while splitting still proceeds elsewhere in the document.
    #[test]
    fn test_safe_split_ranges_avoids_added_tokens() {
        let special: &[u8] = b"<|multi word special|>";
        let input = lcg_words(special, b"", 9);

        let ranges = safe_split_ranges(&input, 300, &[(special, false)]);
        assert!(ranges.len() > 50, "expected many splits, got {}", ranges.len());
        assert_eq!(ranges.first().unwrap().start, 0);
        assert_eq!(ranges.last().unwrap().end, input.len());
        for w in ranges.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }

        let occurrences: Vec<usize> =
            memchr::memmem::find_iter(&input, special).collect();
        assert!(!occurrences.is_empty());
        let cuts_occurrence = |p: usize| {
            occurrences.iter().any(|&s| s < p && s + special.len() > p)
        };
        for r in &ranges[1..] {
            assert!(!cuts_occurrence(r.start), "boundary {} cuts an occurrence", r.start);
        }

        // The input must actually tempt the splitter: without the
        // added-token check, some boundary lands inside an occurrence.
        let unaware = safe_split_ranges(&input, 300, &[]);
        assert!(
            unaware[1..].iter().any(|r| cuts_occurrence(r.start)),
            "test input never places a naive boundary inside the special token"
        );
    }

    /// A boundary must never sit right after an rstrip added-token
    /// occurrence: the boundary space would open the next chunk as plain
    /// text instead of being absorbed by the token's rstrip.
    #[test]
    fn test_safe_split_ranges_avoids_rstrip_token_ends() {
        let special: &[u8] = b"TOK1";
        let input = lcg_words(special, b" ", 6);
        let ends_at = |p: usize| p >= special.len() && &input[p - special.len()..p] == special;

        let ranges = safe_split_ranges(&input, 200, &[(special, true)]);
        assert!(ranges.len() > 50, "expected many splits, got {}", ranges.len());
        for r in &ranges[1..] {
            assert!(!ends_at(r.start), "boundary {} follows an rstrip token", r.start);
        }

        // The input must actually tempt the splitter: without the rstrip
        // flag, some boundary lands right after an occurrence.
        let unaware = safe_split_ranges(&input, 200, &[(special, false)]);
        assert!(
            unaware[1..].iter().any(|r| ends_at(r.start)),
            "test input never places a naive boundary after the rstrip token"
        );
    }

    /// Compare the production (fast r50k) pretokenizer against the GPT-2
    /// reference regex on ~5 MB of OWT data, token by token.
    #[test]
    fn test_pretokenizer_matches_regex_owt() {
        const SIZE: usize = 5_000_000;
        let input = load_owt(SIZE);
        eprintln!(
            "Testing pretokenizer vs regex on {:.1} MB of OWT",
            input.len() as f64 / 1e6
        );

        let re = fancy_regex::Regex::new(GPT2_REGEX).unwrap();
        let text = std::str::from_utf8(&input).unwrap();

        let mut fast_iter = pretokenize_as_iter(&input);
        let mut re_iter = re.find_iter(text);
        let mut token_idx: usize = 0;
        let mut recent: Vec<(String, String)> = Vec::new();

        loop {
            match (fast_iter.next(), re_iter.next()) {
                (Some(fast_tok), Some(re_match)) => {
                    let re_match = re_match.expect("regex match error");
                    let fast_str = String::from_utf8_lossy(fast_tok.0);
                    let re_str = &text[re_match.start()..re_match.end()];
                    recent.push((fast_str.to_string(), re_str.to_string()));
                    if recent.len() > 10 {
                        recent.remove(0);
                    }
                    assert_eq!(
                        fast_str, re_str,
                        "Mismatch at token {token_idx} (byte ~{}).\n  fast:  {:?}\n  regex: {:?}\n  recent tokens: {:?}",
                        re_match.start(), fast_str, re_str, recent
                    );
                }
                (None, None) => break,
                (Some(fast_tok), None) => {
                    panic!(
                        "Fast pretokenizer produced extra token at index {token_idx}: {:?}\n  recent: {:?}",
                        String::from_utf8_lossy(fast_tok.0),
                        recent
                    );
                }
                (None, Some(re_match)) => {
                    let re_match = re_match.expect("regex match error");
                    panic!(
                        "Regex produced extra token at index {token_idx}: {:?}\n  recent: {:?}",
                        &text[re_match.start()..re_match.end()],
                        recent
                    );
                }
            }
            token_idx += 1;
        }
        eprintln!("All {token_idx} tokens match.");
    }

    #[test]
    fn test_pretokenizer_ts() {
        let data_dir = std::env::home_dir().unwrap().join("data");
        let file_bytes = fs::read(data_dir.join("TinyStoriesV2-GPT4-train.txt")).unwrap();

        let pretokenized_counts = pretokenize_as_iter(&file_bytes).counts();
        eprintln!("Pretokenized {} unique tokens", pretokenized_counts.len());

        let mut sorted_counts: Vec<_> = pretokenized_counts.iter().collect();
        sorted_counts.sort_by_key(|&(_, &v)| v);
        sorted_counts.reverse();
        for &(&token, &count) in sorted_counts.iter().take(100) {
            eprintln!("{1}: {0}", String::from_utf8_lossy(&token), count);
        }
    }

    #[test]
    fn test_pretokenizer_owt_length() {
        let data_dir = std::env::home_dir().unwrap().join("data");
        let file_bytes = fs::read(data_dir.join("owt_train.txt")).unwrap();

        let pretokens_count = pretokenize_as_iter(&file_bytes).count();
        eprintln!("Pretokenized {pretokens_count} tokens");
    }
}

#[cfg(test)]
mod span_source_tests {
    use super::*;

    fn check_source<'a>(
        mut src: impl PretokenSpans<'a>,
        reference: impl Iterator<Item = Pretoken<'a>>,
        scheme: &str,
    ) {
        let expected: Vec<&[u8]> = reference.map(|p| p.0).collect();
        let mut got: Vec<&[u8]> = Vec::new();
        let mut batch = SpanBatch::new();
        let prefetched = std::cell::Cell::new(0usize);
        loop {
            let n = src.fill_spans_keyed(&mut batch, &|_h| {
                prefetched.set(prefetched.get() + 1)
            });
            for i in 0..n {
                // SAFETY: i < n, the count just returned by the fill.
                let span = unsafe { batch.span(i) };
                let (want_key, want_hash) = match pack_pretoken_key(span) {
                    Some(key) => (key, pretoken_key_hash(key)),
                    None => (0, 0),
                };
                let e = &batch.entries[i];
                assert_eq!(e.key, want_key, "{scheme}: bad key for {span:?}");
                let want_meta = if want_key != 0 {
                    want_hash
                } else {
                    span.len() as u64
                };
                assert_eq!(e.meta, want_meta, "{scheme}: bad meta for {span:?}");
                got.push(span);
            }
            if n < PRETOKEN_CHUNK {
                break;
            }
        }
        assert_eq!(prefetched.get(), got.len(), "{scheme}: one prefetch per span");
        assert_eq!(
            got.len(),
            expected.len(),
            "{scheme}: span count mismatch"
        );
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                g, e,
                "{scheme}: span {i} diverged: {:?} vs {:?}",
                String::from_utf8_lossy(g),
                String::from_utf8_lossy(e)
            );
        }
    }

    /// [`check_source`] for every mask-scanner scheme on `b`.
    fn check_all_mask_schemes(b: &[u8]) {
        check_source(FastR50kPretokenizer::new(b), FastR50kPretokenizer::new(b), "r50k");
        check_source(
            FastCl100kPretokenizer::new(b),
            FastCl100kPretokenizer::new(b),
            "cl100k",
        );
        check_source(FastQwen2Pretokenizer::new(b), FastQwen2Pretokenizer::new(b), "qwen2");
        check_source(
            FastQwen35Pretokenizer::new(b),
            FastQwen35Pretokenizer::new(b),
            "qwen3_5",
        );
        check_source(FastOlmo3Pretokenizer::new(b), FastOlmo3Pretokenizer::new(b), "olmo3");
        check_source(
            FastDeepSeekV3Pretokenizer::new(b),
            FastDeepSeekV3Pretokenizer::new(b),
            "deepseek_v3",
        );
    }

    /// Every scheme's chunked `fill_spans_keyed` must reproduce its
    /// iterator's spans exactly, with keys/hashes derived per the shared
    /// helpers, one prefetch per span — including chunk-boundary and
    /// end-of-input handling (buffer sizes straddle multiples of
    /// PRETOKEN_CHUNK spans).
    #[test]
    fn fill_spans_keyed_matches_iterator_all_schemes() {
        let pieces: &[&str] = &[
            "word", " word", "12", " 345678", "'ll", "'s", " ", "  ", "\n", "\r\n", "\t",
            "!", " ?!", "(", "caf\u{e9}", "\u{65e5}\u{672c}", "\u{1F389}", "\u{00A0}",
            "\u{2003}", "a", " I", "don't", "one two three four five", "\u{4e2d}\u{6587}",
            "\u{30ab}\u{30bf}", "123456", " longpretokenword", "supercalifragilistic",
        ];
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut rng = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..60 {
            // Vary length so end-of-input lands at many chunk offsets.
            let target = 40 + round * 97;
            let mut buf = Vec::new();
            while buf.len() < target {
                buf.extend_from_slice(pieces[(rng() % pieces.len() as u64) as usize].as_bytes());
            }
            let b: &[u8] = &buf;
            check_all_mask_schemes(b);
            check_source(
                SpanIter(PretokenizerIter::new(b)),
                PretokenizerIter::new(b),
                "state_machine",
            );
            for pt in [
                PretokenizerType::GPT2,
                PretokenizerType::GPT4,
                PretokenizerType::Qwen2,
                PretokenizerType::Qwen35,
                PretokenizerType::Olmo3,
                PretokenizerType::DeepSeekV3,
                PretokenizerType::Kimi,
            ] {
                check_source(pt.pretokenize(b), pt.pretokenize(b), "dispatch");
            }
        }
    }

    /// Long runs hit the two-phase walker's rare paths: a pretoken longer
    /// than its u16 offset window (direct single-span emit, both the
    /// clean-batch and bad-zone variants), a scalar overrun whose end
    /// leaves the window mid-fill (dropped and re-derived next fill), and
    /// maximum-density boundary batches straddling fill boundaries.
    #[test]
    fn fill_spans_keyed_long_runs_all_schemes() {
        let mut cases: Vec<Vec<u8>> = Vec::new();
        // > 64 KB letter run between ordinary words.
        let mut v = b"intro words ".to_vec();
        v.extend(std::iter::repeat_n(b'a', 70_000));
        v.extend_from_slice(b" tail words");
        cases.push(v);
        // > 64 KB space run: boundaries only at the run's edges.
        let mut v = b"x".to_vec();
        v.extend(std::iter::repeat_n(b' ', 70_000));
        v.extend_from_slice(b"y z");
        cases.push(v);
        // > 64 KB of 3-byte unicode whitespace: batch-edge straddles make
        // bad zones, and the scalar walk overruns the whole run.
        let mut v = b"hello world ".repeat(4);
        for _ in 0..25_000 {
            v.extend_from_slice("\u{2003}".as_bytes());
        }
        v.extend_from_slice(b"end");
        cases.push(v);
        // Monster token flush at end of input.
        cases.push(std::iter::repeat_n(b'a', 70_000).collect());
        // Single-byte token alternation (64 boundaries per batch), then a
        // digit run some schemes split every 3 chars.
        let mut v = b"a1".repeat(2_000);
        v.extend(std::iter::repeat_n(b'7', 40_000));
        v.extend_from_slice(b" end");
        cases.push(v);
        for case in &cases {
            check_all_mask_schemes(case);
        }
    }

    /// MYTH-946: a run of 2-byte lead bytes with no continuation bytes
    /// (`C3 C3 C2 C3`) decodes as alternating "Ã" / U+0083 tokens for the
    /// scalar walker, but every batch after the first re-pairs its edge byte
    /// with the next batch's first byte, so the SIMD masks see one letter run
    /// with no boundaries. A later bad zone (`80 80`) then re-walks the whole
    /// run with `advance` from the last boundary ~40 KB back, writing one
    /// boundary per 2-byte token into the fixed-size `BOUND_BUF` stack buffer.
    #[test]
    fn invalid_utf8_lead_run_matches_scalar() {
        let mut overflow = [0xC3, 0xC3, 0xC2, 0xC3].repeat(10_000);
        overflow.extend_from_slice(&[0x80, 0x80]);
        overflow.extend_from_slice(&b" padding words after the run".repeat(8));
        fuzzing::check_mask_schemes(&overflow);
        fuzzing::check_resume(&overflow);
        fuzzing::check_tiers(&overflow[39_000..]);

        // No bad zone: the SIMD walker trusts the misaligned run outright.
        let mut quiet = [0xC3, 0xC3, 0xC2, 0xC3].repeat(200);
        quiet.extend_from_slice(&b" end of the line words".repeat(8));
        fuzzing::check_mask_schemes(&quiet);
        fuzzing::check_resume(&quiet);
    }

    /// `char_ok` agrees with std's validator on every lead / first
    /// continuation pair, with good and bad later continuation bytes.
    #[test]
    fn char_ok_matches_std() {
        for b0 in 0..=255u8 {
            for b1 in 0..=255u8 {
                for (b2, b3) in [(0x80, 0xBF), (0xBF, 0x80), (0x41, 0x80), (0x80, 0xC0)] {
                    let w = [b0, b1, b2, b3];
                    let len = match b0 {
                        0xC0..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF7 => 4,
                        _ => 1,
                    };
                    let want = len > 1 && std::str::from_utf8(&w[..len]).is_ok();
                    // SAFETY: w has 4 bytes.
                    let got = unsafe { fast::mask::char_ok(&w, 0) };
                    assert_eq!(got, want, "{w:02X?}");
                }
            }
        }
    }

    /// A truncated char just before a batch that a scalar overrun skips,
    /// broken by that batch's first byte (`E2 80 | C3 A9`): the skipped
    /// range is well-formed from its first byte on, so the check must start
    /// at the lead of the char containing the byte before it.
    #[test]
    fn broken_char_before_skipped_batch_matches_scalar() {
        let mut b = b"a".repeat(60);
        b.extend_from_slice(b" x\xE2\x80");
        b.extend_from_slice("é".repeat(60).as_bytes());
        b.extend_from_slice(b"\xC2\x80");
        b.extend_from_slice("é".repeat(10).as_bytes());
        b.extend_from_slice(&b" word padding".repeat(8));
        fuzzing::check_mask_schemes(&b);
        fuzzing::check_resume(&b);
    }

    /// Truncated and stray sequences at every offset across two batch
    /// edges, ahead of a run a scalar overrun walks across batches.
    #[test]
    fn broken_chars_across_batch_edges_match_scalar() {
        let broken: [&[u8]; 7] =
            [b"\xE2\x80", b"\xE2", b"\xF0\x9F\x98", b"\xF0\x9F", b"\xF0", b"\xC3", b"\x80"];
        for k in 0..130 {
            for seq in broken {
                let mut b = b"a".repeat(k);
                b.push(b' ');
                b.extend_from_slice(seq);
                b.extend_from_slice("é".repeat(60).as_bytes());
                b.extend_from_slice(b"\xC2\x80");
                b.extend_from_slice("é".repeat(10).as_bytes());
                b.extend_from_slice(&b" word padding".repeat(8));
                fuzzing::check_mask_schemes(&b);
                fuzzing::check_resume(&b);
            }
        }
    }

    /// The ill-formed check must stay silent on well-formed text with 2-,
    /// 3- and 4-byte chars straddling every batch edge.
    #[test]
    fn well_formed_utf8_never_ill_formed() {
        let text = "Ünïcode tëxt 中文字符 \u{2003}em\u{00A0}nbsp 😀 emoji 𝐀𝐁 math, \
                    digits ٣٤٥ 1234, marks e\u{0301}\u{0308} and 'quotes' — done.\r\n\
                    edges \u{80}\u{7FF}\u{800}\u{D7FF}\u{E000}\u{FFFF}\u{10000}\u{10FFFF}.\n";
        let all = text.repeat(4);
        fuzzing::check_well_formed_batches(all.as_bytes());
        fuzzing::check_tiers(all.as_bytes());
        fuzzing::check_mask_schemes(all.as_bytes());
        fuzzing::check_resume(all.as_bytes());
    }

    /// A walk resumed with `with_pos` past ill-formed UTF-8 has to stay on
    /// the scalar path. The stray `\x80` puts r50k's `advance` a byte out of
    /// phase (`0..4`, then each char's second byte paired with the next
    /// char's first), while a fresh SIMD walk from 4 sees well-formed text
    /// and returns one letter run to the end of the Cyrillic.
    #[test]
    fn with_pos_after_ill_formed_matches_scalar() {
        let mut b = b"\x80".to_vec();
        b.extend_from_slice("Ьд".repeat(40).as_bytes());
        b.extend_from_slice(&b" padding words after the run".repeat(4));
        fuzzing::check_resume(&b);
        fuzzing::check_mask_schemes(&b);
    }

    /// A short pretoken at the end of an exactly sized heap buffer packs
    /// without reading past it: AddressSanitizer flags the masked 16-byte
    /// load a page-offset guard used to allow here.
    #[test]
    fn one_byte_heap_buffer_packs_in_bounds() {
        let b = b"a".to_vec();
        let key = Some(u128::from(b'a') | (1 << 120));
        assert_eq!(pack_pretoken_key(&b), key);
        assert_eq!(pack_pretoken_key_in(&b, 1), key);
        fuzzing::check_dispatch(&b);
        fuzzing::check_mask_schemes(&b);
    }
}

/// Differential checks shared by the unit tests and the cargo-fuzz targets
/// (`fuzz/`, built with `--cfg fuzzing`). Not part of the API.
#[cfg(any(test, fuzzing))]
#[doc(hidden)]
pub mod fuzzing {
    use super::*;

    /// Ground truth for a mask scheme: its scalar `advance`, token by token.
    fn scalar_spans<S: fast::mask::MaskScheme>(b: &[u8]) -> Vec<&[u8]> {
        let mut out = Vec::new();
        let mut p = 0;
        while p < b.len() {
            let e = S::advance(b, p);
            assert!(e > p && e <= b.len(), "advance({p}) = {e} out of range");
            out.push(&b[p..e]);
            p = e;
        }
        out
    }

    /// Spans of `src` pulled through `fill_spans_keyed` (the two-phase
    /// walker on SIMD machines).
    fn fill_spans<'a>(mut src: impl PretokenSpans<'a>) -> Vec<&'a [u8]> {
        let mut got = Vec::new();
        let mut batch = SpanBatch::new();
        loop {
            let n = src.fill_spans_keyed(&mut batch, &|_| {});
            // SAFETY: i < n, the count just returned by the fill.
            got.extend((0..n).map(|i| unsafe { batch.span(i) }));
            if n < PRETOKEN_CHUNK {
                break;
            }
        }
        got
    }

    /// For every mask scheme, the chunked fill and the iterator must both
    /// reproduce the scalar `advance` spans of `b` (which tile `b`), on
    /// arbitrary bytes.
    pub fn check_mask_schemes(b: &[u8]) {
        fn one<'a, S: fast::mask::MaskScheme, P>(b: &'a [u8], new: fn(&'a [u8]) -> P, scheme: &str)
        where
            P: PretokenSpans<'a> + Iterator<Item = Pretoken<'a>>,
        {
            let want = scalar_spans::<S>(b);
            let filled = fill_spans(new(b));
            assert!(
                filled == want,
                "{scheme}: fill diverged from scalar advance ({} vs {} spans)",
                filled.len(),
                want.len()
            );
            let iterated: Vec<&[u8]> = new(b).map(|p| p.0).collect();
            assert!(
                iterated == want,
                "{scheme}: iterator diverged from scalar advance ({} vs {} spans)",
                iterated.len(),
                want.len()
            );
        }
        use fast::{cl100k, kimi, nemotron, o200k, olmo3, qwen2, qwen3_5, r50k};
        one::<r50k::R50kScheme, _>(b, FastR50kPretokenizer::new, "r50k");
        one::<cl100k::Cl100kScheme, _>(b, FastCl100kPretokenizer::new, "cl100k");
        one::<qwen2::Qwen2Scheme, _>(b, FastQwen2Pretokenizer::new, "qwen2");
        one::<qwen3_5::Qwen35Scheme, _>(b, FastQwen35Pretokenizer::new, "qwen3_5");
        one::<olmo3::Olmo3Scheme, _>(b, FastOlmo3Pretokenizer::new, "olmo3");
        one::<o200k::O200kScheme, _>(b, fast::FastO200kPretokenizer::new, "o200k");
        one::<nemotron::NemotronScheme, _>(b, fast::FastNemotronPretokenizer::new, "nemotron");
        one::<kimi::KimiScheme, _>(b, fast::FastKimiPretokenizer::new, "kimi");
    }

    /// For every mask scheme, a walk rebuilt with `with_pos` after every
    /// token, at the previous walk's `pos()`, must reproduce the scalar
    /// `advance` spans of `b`.
    pub fn check_resume(b: &[u8]) {
        fn one<'a, S: fast::mask::MaskScheme, P>(
            b: &'a [u8],
            with_pos: fn(&'a [u8], usize) -> P,
            pos: fn(&P) -> usize,
            scheme: &str,
        ) where
            P: Iterator<Item = Pretoken<'a>>,
        {
            let want = scalar_spans::<S>(b);
            let mut got = Vec::new();
            let mut p = 0;
            loop {
                let mut it = with_pos(b, p);
                let Some(t) = it.next() else { break };
                got.push(t.0);
                p = pos(&it);
            }
            assert!(
                got == want,
                "{scheme}: with_pos resume diverged from scalar advance ({} vs {} spans)",
                got.len(),
                want.len()
            );
        }
        use fast::{
            FastCl100kPretokenizer as Cl100k, FastKimiPretokenizer as Kimi,
            FastNemotronPretokenizer as Nemotron, FastO200kPretokenizer as O200k,
            FastOlmo3Pretokenizer as Olmo3, FastQwen2Pretokenizer as Qwen2,
            FastQwen35Pretokenizer as Qwen35, FastR50kPretokenizer as R50k,
        };
        use fast::{cl100k, kimi, nemotron, o200k, olmo3, qwen2, qwen3_5, r50k};
        one::<r50k::R50kScheme, _>(b, R50k::with_pos, R50k::pos, "r50k");
        one::<cl100k::Cl100kScheme, _>(b, Cl100k::with_pos, Cl100k::pos, "cl100k");
        one::<qwen2::Qwen2Scheme, _>(b, Qwen2::with_pos, Qwen2::pos, "qwen2");
        one::<qwen3_5::Qwen35Scheme, _>(b, Qwen35::with_pos, Qwen35::pos, "qwen3_5");
        one::<olmo3::Olmo3Scheme, _>(b, Olmo3::with_pos, Olmo3::pos, "olmo3");
        one::<o200k::O200kScheme, _>(b, O200k::with_pos, O200k::pos, "o200k");
        one::<nemotron::NemotronScheme, _>(b, Nemotron::with_pos, Nemotron::pos, "nemotron");
        one::<kimi::KimiScheme, _>(b, Kimi::with_pos, Kimi::pos, "kimi");
    }

    /// On well-formed UTF-8 no batch classifier may report ill-formed
    /// input, at any batch offset: a false positive is silent (the scalar
    /// fallback is still exact) but sends the rest of the input down the
    /// scalar path.
    pub fn check_well_formed_batches(b: &[u8]) {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            use fast::mask::{ILL_FORMED, MaskScheme, simd_scanner_available};
            fn one<S: MaskScheme>(b: &[u8], scheme: &str) {
                for scan in 0..b.len().saturating_sub(63) {
                    assert!(
                        S::batch_masks(b, scan) != ILL_FORMED,
                        "{scheme}: well-formed batch at {scan} reported ill-formed"
                    );
                }
            }
            if std::str::from_utf8(b).is_err() || !simd_scanner_available() {
                return;
            }
            use fast::{cl100k, kimi, nemotron, o200k, olmo3, qwen2, qwen3_5, r50k};
            one::<r50k::R50kScheme>(b, "r50k");
            one::<cl100k::Cl100kScheme>(b, "cl100k");
            one::<qwen2::Qwen2Scheme>(b, "qwen2");
            one::<qwen3_5::Qwen35Scheme>(b, "qwen3_5");
            one::<olmo3::Olmo3Scheme>(b, "olmo3");
            one::<o200k::O200kScheme>(b, "o200k");
            one::<nemotron::NemotronScheme>(b, "nemotron");
            one::<kimi::KimiScheme>(b, "kimi");
        }
    }

    /// On x86_64 with AVX-512, the AVX2 front-end must produce the same
    /// masks as the AVX-512 one (which the other checks exercise through
    /// the dispatch) at every batch offset.
    pub fn check_tiers(b: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        {
            use fast::mask::{MaskScheme, avx2_scanner_available, avx512_scanner_available};
            fn one<S: MaskScheme>(b: &[u8], scheme: &str) {
                for scan in 0..b.len().saturating_sub(63) {
                    // SAFETY: both tiers detected by the caller.
                    let (wide, narrow) = unsafe {
                        (S::batch_masks_x86::<true>(b, scan), S::batch_masks_x86::<false>(b, scan))
                    };
                    assert!(wide == narrow, "{scheme}: AVX2 masks differ from AVX-512 at {scan}");
                }
            }
            if !(avx512_scanner_available() && avx2_scanner_available()) {
                return;
            }
            use fast::{cl100k, kimi, nemotron, o200k, olmo3, qwen2, qwen3_5, r50k};
            one::<r50k::R50kScheme>(b, "r50k");
            one::<cl100k::Cl100kScheme>(b, "cl100k");
            one::<qwen2::Qwen2Scheme>(b, "qwen2");
            one::<qwen3_5::Qwen35Scheme>(b, "qwen3_5");
            one::<olmo3::Olmo3Scheme>(b, "olmo3");
            one::<o200k::O200kScheme>(b, "o200k");
            one::<nemotron::NemotronScheme>(b, "nemotron");
            one::<kimi::KimiScheme>(b, "kimi");
        }
    }

    /// For every [`PretokenizerType`] (the encode entry points' dispatch),
    /// the chunked fill must reproduce the iterator's spans of `b`.
    pub fn check_dispatch(b: &[u8]) {
        for pt in [
            PretokenizerType::GPT2,
            PretokenizerType::GPT4,
            PretokenizerType::Qwen2,
            PretokenizerType::Qwen35,
            PretokenizerType::Olmo3,
            PretokenizerType::DeepSeekV3,
            PretokenizerType::O200k,
            PretokenizerType::Nemotron,
            PretokenizerType::Kimi,
        ] {
            let filled = fill_spans(pt.pretokenize(b));
            let iterated: Vec<&[u8]> = pt.pretokenize(b).map(|p| p.0).collect();
            assert!(
                filled == iterated,
                "{pt:?}: fill diverged from iterator ({} vs {} spans)",
                filled.len(),
                iterated.len()
            );
        }
    }
}
