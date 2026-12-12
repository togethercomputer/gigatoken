//! Arbitrary bytes through every pretokenizer: the SIMD mask scanners'
//! chunked fill (the encode path), iterator and `with_pos` resumes must
//! match the scalar ground truth, every dispatch's fill must match its
//! iterator, the AVX2 and AVX-512 front-ends must agree, and well-formed
//! input must never trip the ill-formed fallback.
//!
//! cargo +nightly fuzz run pretokenize_bytes

#![no_main]

use gigatoken_rs::pretokenize::fuzzing;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    fuzzing::check_mask_schemes(data);
    // The same bytes behind an ASCII prefix that moves every batch edge
    // (the first byte picks the shift).
    if let Some(&s) = data.first() {
        let mut shifted = vec![b'a'; usize::from(s % 64) + 1];
        shifted.extend_from_slice(data);
        fuzzing::check_mask_schemes(&shifted);
    }
    fuzzing::check_resume(data);
    fuzzing::check_dispatch(data);
    // The per-offset checks classify a batch at every byte offset; a
    // short window keeps the exec rate up (inputs shift alignment anyway).
    let window = &data[..data.len().min(512)];
    fuzzing::check_tiers(window);
    fuzzing::check_well_formed_batches(window);
});
