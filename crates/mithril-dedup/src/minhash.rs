//! MinHash signature generation for document similarity.
//!
//! MinHash is a locality-sensitive hashing technique that approximates
//! the Jaccard similarity between sets.
//!
//! ## Optimizations
//! - **Zero-allocation rolling word-hash shingling**: Streams `split_whitespace()` tokens
//!   through a polynomial rolling hash over `Z / 2^64 Z` using a stack ring buffer,
//!   eliminating per-shingle `String` allocations and intermediate `HashSet` construction
//!   during `signature_from_text`.
//! - **SIMD-friendly universal linear permutations** (`MinHashStrategy::SimdLinear`):
//!   Computes `k` independent 2-universal permutations per shingle in tight vectorizable
//!   loops instead of invoking `xxh3` `k` times per shingle.
//! - **One-Permutation Hashing + Optimal Densification** (`MinHashStrategy::OnePermutationDensified`):
//!   Hashes each shingle once in `O(|T| + k)` time and densifies empty bins via
//!   Shrivastava (2017, arXiv:1703.04664), preserving unbiased Jaccard estimation.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;
use xxhash_rust::xxh3::xxh3_64;

/// Default number of permutations for MinHash signatures.
pub const DEFAULT_NUM_PERMUTATIONS: usize = 128;

/// Default n-gram size for shingling.
pub const DEFAULT_NGRAM_SIZE: usize = 5;

/// Odd 64-bit golden-ratio base for polynomial rolling shingle hashing over `Z / 2^64 Z`.
const ROLL_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 finalizer for full 64-bit bit avalanche.
#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Branchless SWAR ASCII lowercasing for 8 ASCII bytes packed in a `u64` (all bytes < 0x80).
///
/// For every ASCII byte `b in 0..128`: `b + 63` sets bit 7 iff `b >= 'A'`, and `b + 37` sets
/// bit 7 iff `b > 'Z'`; masking `(b + 63) & !(b + 37) & 0x80` isolates `'A'..='Z'` and `>> 2`
/// produces `0x20` to lowercase all 8 bytes in 4 ALU ops with zero branches.
#[inline(always)]
fn swar_lower_u64(v: u64) -> u64 {
    let ge_a = v.wrapping_add(0x3F3F_3F3F_3F3F_3F3F);
    let gt_z = v.wrapping_add(0x2525_2525_2525_2525);
    let upper = (ge_a & !gt_z) & 0x8080_8080_8080_8080;
    v | (upper >> 2)
}

/// Branchless SWAR ASCII lowercasing for 4 ASCII bytes packed in a `u32` (all bytes < 0x80).
#[inline(always)]
fn swar_lower_u32(v: u32) -> u32 {
    let ge_a = v.wrapping_add(0x3F3F_3F3F);
    let gt_z = v.wrapping_add(0x2525_2525);
    let upper = (ge_a & !gt_z) & 0x8080_8080;
    v | (upper >> 2)
}

/// Fast case-insensitive word hash for shingling (ASCII bytes lowercased inline via SWAR
/// with zero heap allocation; non-ASCII tokens are pre-lowercased by `for_each_word_bytes`).
#[inline(always)]
fn hash_word_ascii_lower(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len <= 8 {
        let mut v = 0u64;
        if len >= 4 {
            let lo = swar_lower_u32(u32::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ])) as u64;
            let hi = swar_lower_u32(u32::from_le_bytes([
                bytes[len - 4],
                bytes[len - 3],
                bytes[len - 2],
                bytes[len - 1],
            ])) as u64;
            v = lo | (hi << 32);
        } else if len > 0 {
            v = (bytes[0].to_ascii_lowercase() as u64)
                | ((bytes[len >> 1].to_ascii_lowercase() as u64) << 8)
                | ((bytes[len - 1].to_ascii_lowercase() as u64) << 16);
        }
        mix64(v ^ (len as u64).wrapping_mul(ROLL_BASE))
    } else if len <= 16 {
        let lo = swar_lower_u64(u64::from_le_bytes(bytes[0..8].try_into().unwrap()));
        let hi = swar_lower_u64(u64::from_le_bytes(bytes[len - 8..len].try_into().unwrap()));
        mix64(lo.wrapping_mul(ROLL_BASE) ^ hi ^ (len as u64))
    } else if len <= 64 {
        let mut buf = [0u8; 64];
        for (dst, &src) in buf[..len].iter_mut().zip(bytes.iter()) {
            *dst = src.to_ascii_lowercase();
        }
        xxh3_64(&buf[..len])
    } else {
        let lowered: Vec<u8> = bytes.iter().map(u8::to_ascii_lowercase).collect();
        xxh3_64(&lowered)
    }
}

/// Fast word hash alias for pre-lowercased or ASCII words.
#[inline(always)]
fn hash_word(bytes: &[u8]) -> u64 {
    hash_word_ascii_lower(bytes)
}

/// Call `f` with the raw byte slice of each whitespace-delimited word in `text`.
///
/// Uses a single-pass zero-allocation ASCII scanner (no separate `is_ascii()` pre-scan),
/// falling back cleanly to Unicode `to_lowercase()` + `split_whitespace()` from the exact
/// word boundary if any non-ASCII byte (`>= 0x80`) is encountered.
#[inline(always)]
fn for_each_word_bytes<F: FnMut(&[u8])>(text: &str, mut f: F) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        while i < len && bytes[i] <= b' ' && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < len {
            let b = bytes[i];
            // Single unsigned range check covers all printable ASCII (`0x21..=0x7F`):
            // true on ~85% of bytes in 2 instructions (SUB + CMP).
            if b.wrapping_sub(33) < 95 {
                i += 1;
                continue;
            }
            if b >= 0x80 {
                // Every byte before `start` was pure ASCII, so `start` is a valid UTF-8 boundary.
                let normalized = text[start..].to_lowercase();
                for word in normalized.split_whitespace() {
                    f(word.as_bytes());
                }
                return;
            }
            if b.is_ascii_whitespace() {
                break;
            }
            i += 1;
        }
        if i > start {
            f(&bytes[start..i]);
        }
    }
}

/// Fast division-free range reduction mapping a uniform `u64` to `0..n` (Lemire's method).
#[inline(always)]
fn fast_range(hash: u64, n: usize) -> usize {
    (((hash as u128).wrapping_mul(n as u128)) >> 64) as usize
}

/// Algorithm used for MinHash signature computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MinHashStrategy {
    /// SIMD-friendly 2-universal linear permutations (`O(k * |T|)` with vector multiply-add).
    ///
    /// Preserves full `k`-permutation variance across both short and long documents.
    #[default]
    SimdLinear,
    /// One-Permutation Hashing with Optimal Densification (Shrivastava 2017, arXiv:1703.04664).
    ///
    /// Runs in `O(|T| + k)` time per document, ideal for long documents (`|T| >= k`).
    OnePermutationDensified,
    /// SuperMinHash (Ertl 2017, arXiv:1706.05698).
    ///
    /// Uses lazy Fisher-Yates partial permutations with an exact early-exit upper bound
    /// for `O(|T| + k log k)` runtime and strictly lower variance than classical MinHash
    /// across both short and long documents.
    SuperMinHash,
}

/// MinHash signature - a compact representation of a document's shingle set.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MinHashSignature {
    /// The minimum hash values for each permutation.
    pub values: Vec<u64>,
}

impl MinHashSignature {
    /// Create a new signature with the given values.
    #[must_use]
    pub fn new(values: Vec<u64>) -> Self {
        Self { values }
    }

    /// Get the number of permutations in this signature.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Check if the signature is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// MinHash signature generator.
///
/// Generates compact signatures that preserve Jaccard similarity using
/// zero-allocation rolling word-hash shingling and fast vectorized permutations
/// (or One-Permutation Hashing with Optimal Densification).
pub struct MinHasher {
    /// Number of hash permutations.
    num_permutations: usize,
    /// 32-bit odd universal hash multipliers (SIMD-vectorized).
    a: Vec<u32>,
    /// 32-bit additive offsets (SIMD-vectorized).
    b: Vec<u32>,
    /// Seed for One-Permutation Hashing.
    oph_seed: u64,
    /// Seed for Optimal Densification probing.
    densify_seed: u64,
    /// N-gram size for shingling.
    ngram_size: usize,
    /// Precomputed `ROLL_BASE^ngram_size` mod `2^64` for O(1) rolling window updates.
    roll_base_pow: u64,
    /// Signature computation strategy.
    strategy: MinHashStrategy,
}

impl MinHasher {
    /// Create a new MinHasher with the specified number of permutations.
    ///
    /// Uses a fixed seed for reproducibility.
    #[must_use]
    pub fn new(num_permutations: usize) -> Self {
        Self::with_seed(num_permutations, 42)
    }

    /// Create a new MinHasher with a specific random seed.
    #[must_use]
    pub fn with_seed(num_permutations: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let a: Vec<u32> = (0..num_permutations).map(|_| rng.gen::<u32>() | 1).collect();
        let b: Vec<u32> = (0..num_permutations).map(|_| rng.gen::<u32>()).collect();
        let oph_seed = rng.gen();
        let densify_seed = rng.gen();

        Self {
            num_permutations,
            a,
            b,
            oph_seed,
            densify_seed,
            ngram_size: DEFAULT_NGRAM_SIZE,
            roll_base_pow: ROLL_BASE.wrapping_pow(DEFAULT_NGRAM_SIZE as u32),
            strategy: MinHashStrategy::default(),
        }
    }

    /// Set the n-gram size for shingling.
    #[must_use]
    pub fn with_ngram_size(mut self, ngram_size: usize) -> Self {
        self.ngram_size = ngram_size.max(1);
        self.roll_base_pow = ROLL_BASE.wrapping_pow(self.ngram_size as u32);
        self
    }

    /// Select the MinHash signature generation strategy.
    #[must_use]
    pub fn with_strategy(mut self, strategy: MinHashStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Get the number of permutations.
    #[must_use]
    pub fn num_permutations(&self) -> usize {
        self.num_permutations
    }

    /// Get the n-gram size.
    #[must_use]
    pub fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    /// Get the configured MinHash strategy.
    #[must_use]
    pub fn strategy(&self) -> MinHashStrategy {
        self.strategy
    }

    /// Stream n-gram shingle hashes from `text` without allocating per-shingle strings.
    ///
    /// Uses a fixed stack ring buffer for `ngram_size <= 16` and an `O(1)` polynomial
    /// rolling hash over `Z / 2^64 Z` per word.
    #[inline]
    pub fn for_each_shingle<F>(&self, text: &str, mut f: F)
    where
        F: FnMut(u64),
    {
        let n = self.ngram_size;
        if n <= 1 {
            for_each_word_bytes(text, |word| f(hash_word(word)));
            return;
        }

        const STACK_RING_CAP: usize = 16;
        let base_pow = self.roll_base_pow;

        if n <= STACK_RING_CAP {
            let mut ring = [0u64; STACK_RING_CAP];
            let mut count = 0usize;
            let mut head = 0usize;
            let mut rolling = 0u64;

            for_each_word_bytes(text, |word| {
                let wh = hash_word(word);
                if count < n {
                    ring[count] = wh;
                    rolling = rolling.wrapping_mul(ROLL_BASE).wrapping_add(wh);
                    count += 1;
                    if count == n {
                        f(mix64(rolling));
                    }
                } else {
                    let outgoing = ring[head];
                    ring[head] = wh;
                    head += 1;
                    if head == n {
                        head = 0;
                    }
                    rolling = rolling
                        .wrapping_mul(ROLL_BASE)
                        .wrapping_sub(outgoing.wrapping_mul(base_pow))
                        .wrapping_add(wh);
                    f(mix64(rolling));
                }
            });

            if count > 0 && count < n {
                f(mix64(
                    rolling ^ (count as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                ));
            }
        } else {
            let mut ring = vec![0u64; n];
            let mut count = 0usize;
            let mut head = 0usize;
            let mut rolling = 0u64;

            for_each_word_bytes(text, |word| {
                let wh = hash_word(word);
                if count < n {
                    ring[count] = wh;
                    rolling = rolling.wrapping_mul(ROLL_BASE).wrapping_add(wh);
                    count += 1;
                    if count == n {
                        f(mix64(rolling));
                    }
                } else {
                    let outgoing = ring[head];
                    ring[head] = wh;
                    head += 1;
                    if head == n {
                        head = 0;
                    }
                    rolling = rolling
                        .wrapping_mul(ROLL_BASE)
                        .wrapping_sub(outgoing.wrapping_mul(base_pow))
                        .wrapping_add(wh);
                    f(mix64(rolling));
                }
            });

            if count > 0 && count < n {
                f(mix64(
                    rolling ^ (count as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                ));
            }
        }
    }

    /// Update SIMD-linear 32-bit minimum hash accumulator for a single token hash.
    ///
    /// Uses explicit 4x-unrolled ARM64 NEON (`vmlaq_u32` + `vminq_u32`, 16 permutations per step)
    /// on `aarch64`, and a branchless auto-vectorizable `.min()` loop on other targets.
    #[inline(always)]
    fn update_linear(&self, min_hashes: &mut [u32], token: u64) {
        let mixed = mix64(token);
        let x = (mixed ^ (mixed >> 32)) as u32;

        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{vdupq_n_u32, vld1q_u32, vminq_u32, vmlaq_u32, vst1q_u32};
            let len = min_hashes.len();
            debug_assert_eq!(self.a.len(), len);
            debug_assert_eq!(self.b.len(), len);
            let a_ptr = self.a.as_ptr();
            let b_ptr = self.b.as_ptr();
            let mh_ptr = min_hashes.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: Loop guards `i + 16 <= len` and `i + 4 <= len` ensure every 4-lane
            // NEON load/store is strictly within bounds, and NEON is baseline on `aarch64`.
            unsafe {
                let vx = vdupq_n_u32(x);
                while i + 16 <= len {
                    let h0 = vmlaq_u32(vld1q_u32(b_ptr.add(i)), vld1q_u32(a_ptr.add(i)), vx);
                    let h1 = vmlaq_u32(
                        vld1q_u32(b_ptr.add(i + 4)),
                        vld1q_u32(a_ptr.add(i + 4)),
                        vx,
                    );
                    let h2 = vmlaq_u32(
                        vld1q_u32(b_ptr.add(i + 8)),
                        vld1q_u32(a_ptr.add(i + 8)),
                        vx,
                    );
                    let h3 = vmlaq_u32(
                        vld1q_u32(b_ptr.add(i + 12)),
                        vld1q_u32(a_ptr.add(i + 12)),
                        vx,
                    );

                    vst1q_u32(mh_ptr.add(i), vminq_u32(vld1q_u32(mh_ptr.add(i)), h0));
                    vst1q_u32(
                        mh_ptr.add(i + 4),
                        vminq_u32(vld1q_u32(mh_ptr.add(i + 4)), h1),
                    );
                    vst1q_u32(
                        mh_ptr.add(i + 8),
                        vminq_u32(vld1q_u32(mh_ptr.add(i + 8)), h2),
                    );
                    vst1q_u32(
                        mh_ptr.add(i + 12),
                        vminq_u32(vld1q_u32(mh_ptr.add(i + 12)), h3),
                    );
                    i += 16;
                }
                while i + 4 <= len {
                    let h = vmlaq_u32(vld1q_u32(b_ptr.add(i)), vld1q_u32(a_ptr.add(i)), vx);
                    vst1q_u32(mh_ptr.add(i), vminq_u32(vld1q_u32(mh_ptr.add(i)), h));
                    i += 4;
                }
            }
            while i < len {
                let h = self.a[i].wrapping_mul(x).wrapping_add(self.b[i]);
                min_hashes[i] = min_hashes[i].min(h);
                i += 1;
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: `is_x86_feature_detected!("avx2")` guarantees AVX2 support,
                // and slice lengths match `self.a`/`self.b`.
                unsafe {
                    Self::update_linear_avx2(min_hashes, &self.a, &self.b, x);
                }
                return;
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut mh_chunks = min_hashes.chunks_exact_mut(8);
            let mut a_chunks = self.a.chunks_exact(8);
            let mut b_chunks = self.b.chunks_exact(8);

            for ((mh, a), b) in (&mut mh_chunks).zip(&mut a_chunks).zip(&mut b_chunks) {
                for j in 0..8 {
                    let h = a[j].wrapping_mul(x).wrapping_add(b[j]);
                    mh[j] = mh[j].min(h);
                }
            }

            let mh_rem = mh_chunks.into_remainder();
            let a_rem = a_chunks.remainder();
            let b_rem = b_chunks.remainder();
            for j in 0..mh_rem.len() {
                let h = a_rem[j].wrapping_mul(x).wrapping_add(b_rem[j]);
                mh_rem[j] = mh_rem[j].min(h);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn update_linear_avx2(min_hashes: &mut [u32], a: &[u32], b: &[u32], x: u32) {
        use std::arch::x86_64::{
            __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_min_epu32, _mm256_mullo_epi32,
            _mm256_set1_epi32, _mm256_storeu_si256,
        };
        let len = min_hashes.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let mh_ptr = min_hashes.as_mut_ptr();
        let vx = _mm256_set1_epi32(x as i32);
        let mut i = 0usize;
        while i + 32 <= len {
            for off in [0usize, 8, 16, 24] {
                let va = _mm256_loadu_si256(a_ptr.add(i + off) as *const __m256i);
                let vb = _mm256_loadu_si256(b_ptr.add(i + off) as *const __m256i);
                let vm = _mm256_loadu_si256(mh_ptr.add(i + off) as *const __m256i);
                let h = _mm256_add_epi32(_mm256_mullo_epi32(va, vx), vb);
                _mm256_storeu_si256(mh_ptr.add(i + off) as *mut __m256i, _mm256_min_epu32(vm, h));
            }
            i += 32;
        }
        while i + 8 <= len {
            let va = _mm256_loadu_si256(a_ptr.add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b_ptr.add(i) as *const __m256i);
            let vm = _mm256_loadu_si256(mh_ptr.add(i) as *const __m256i);
            let h = _mm256_add_epi32(_mm256_mullo_epi32(va, vx), vb);
            _mm256_storeu_si256(mh_ptr.add(i) as *mut __m256i, _mm256_min_epu32(vm, h));
            i += 8;
        }
        while i < len {
            let h = a[i].wrapping_mul(x).wrapping_add(b[i]);
            min_hashes[i] = min_hashes[i].min(h);
            i += 1;
        }
    }

    /// Update One-Permutation Hashing bins for a single token hash.
    #[inline(always)]
    fn update_oph(&self, bins: &mut [u64], token: u64) {
        let k = bins.len();
        if k == 0 {
            return;
        }
        let h = mix64(token ^ self.oph_seed);
        let bin = fast_range(h, k);
        let mut val = mix64(h ^ 0xA076_1D64_78BD_642F);
        if val == u64::MAX {
            val = u64::MAX - 1;
        }
        if val < bins[bin] {
            bins[bin] = val;
        }
    }

    /// Optimal Densification for empty OPH bins (Shrivastava 2017, arXiv:1703.04664).
    ///
    /// Probes deterministic pseudo-random target bins until a non-empty bin is found,
    /// reading strictly from the pre-densification snapshot to keep Jaccard estimation unbiased.
    fn densify_oph(&self, bins: &mut [u64]) {
        let k = bins.len();
        if k == 0 || bins.iter().all(|&v| v != u64::MAX) {
            return;
        }

        let orig = bins.to_vec();
        for (j, slot) in bins.iter_mut().enumerate() {
            if *slot != u64::MAX {
                continue;
            }
            let j_mix = (j as u64).wrapping_mul(ROLL_BASE) ^ self.densify_seed;
            let mut attempt = 1u64;
            loop {
                let probe = mix64(j_mix ^ attempt.wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let target = fast_range(probe, k);
                if orig[target] != u64::MAX {
                    *slot = orig[target];
                    break;
                }
                attempt += 1;
            }
        }
    }

    /// Compute a SuperMinHash signature (Ertl 2017, arXiv:1706.05698) from an iterator of tokens.
    ///
    /// Uses stack-allocated workspace for `num_permutations <= 256` and an exact early-exit
    /// bound `max_j` so long documents perform `O(1)` work per token once all slots are filled.
    fn compute_super_minhash<I>(&self, iter: I) -> MinHashSignature
    where
        I: IntoIterator<Item = u64>,
    {
        let m = self.num_permutations;
        if m == 0 {
            return MinHashSignature::new(Vec::new());
        }

        const STACK_CAP: usize = 256;
        let init_val = (m as u64) << 32;

        if m <= STACK_CAP {
            let mut h = [init_val; STACK_CAP];
            let mut p = [0u32; STACK_CAP];
            let mut q = [0u32; STACK_CAP];
            let mut b = [0u32; STACK_CAP + 1];
            b[m] = m as u32;
            let mut max_j = m;
            let mut token_idx = 0u32;
            let mut has_any = false;

            for token in iter {
                has_any = true;
                token_idx = token_idx.wrapping_add(1);
                if token_idx == 0 {
                    q[..m].fill(0);
                    token_idx = 1;
                }
                let mut state = mix64(token ^ self.oph_seed);
                let mut j = 0usize;
                while j <= max_j && j < m {
                    state = state.wrapping_add(ROLL_BASE);
                    let rnd = mix64(state);
                    let r = rnd as u32;
                    let span = (m - j) as u64;
                    let k_rand = j + (((rnd >> 32).wrapping_mul(span)) >> 32) as usize;

                    let pj = if q[j] == token_idx { p[j] } else { j as u32 };
                    let pk = if q[k_rand] == token_idx {
                        p[k_rand]
                    } else {
                        k_rand as u32
                    };
                    p[k_rand] = pj;
                    q[k_rand] = token_idx;

                    let c = pk as usize;
                    let cand = ((j as u64) << 32) | (r as u64);
                    if cand < h[c] {
                        let old_j = (h[c] >> 32) as usize;
                        h[c] = cand;
                        b[old_j] -= 1;
                        b[j] += 1;
                        while max_j > 0 && b[max_j] == 0 {
                            max_j -= 1;
                        }
                    }
                    j += 1;
                }
            }

            if !has_any {
                return MinHashSignature::new(vec![u64::MAX; m]);
            }
            MinHashSignature::new(h[..m].to_vec())
        } else {
            let mut h = vec![init_val; m];
            let mut p = vec![0u32; m];
            let mut q = vec![0u32; m];
            let mut b = vec![0u32; m + 1];
            b[m] = m as u32;
            let mut max_j = m;
            let mut token_idx = 0u32;
            let mut has_any = false;

            for token in iter {
                has_any = true;
                token_idx = token_idx.wrapping_add(1);
                if token_idx == 0 {
                    q.fill(0);
                    token_idx = 1;
                }
                let mut state = mix64(token ^ self.oph_seed);
                let mut j = 0usize;
                while j <= max_j && j < m {
                    state = state.wrapping_add(ROLL_BASE);
                    let rnd = mix64(state);
                    let r = rnd as u32;
                    let span = (m - j) as u64;
                    let k_rand = j + (((rnd >> 32).wrapping_mul(span)) >> 32) as usize;

                    let pj = if q[j] == token_idx { p[j] } else { j as u32 };
                    let pk = if q[k_rand] == token_idx {
                        p[k_rand]
                    } else {
                        k_rand as u32
                    };
                    p[k_rand] = pj;
                    q[k_rand] = token_idx;

                    let c = pk as usize;
                    let cand = ((j as u64) << 32) | (r as u64);
                    if cand < h[c] {
                        let old_j = (h[c] >> 32) as usize;
                        h[c] = cand;
                        b[old_j] -= 1;
                        b[j] += 1;
                        while max_j > 0 && b[max_j] == 0 {
                            max_j -= 1;
                        }
                    }
                    j += 1;
                }
            }

            if !has_any {
                return MinHashSignature::new(vec![u64::MAX; m]);
            }
            MinHashSignature::new(h)
        }
    }

    /// Streaming SuperMinHash directly from text without intermediate allocation.
    fn compute_super_minhash_from_text(&self, text: &str) -> MinHashSignature {
        let m = self.num_permutations;
        if m == 0 {
            return MinHashSignature::new(Vec::new());
        }

        const STACK_CAP: usize = 256;
        let init_val = (m as u64) << 32;

        if m <= STACK_CAP {
            let mut h = [init_val; STACK_CAP];
            let mut p = [0u32; STACK_CAP];
            let mut q = [0u32; STACK_CAP];
            let mut b = [0u32; STACK_CAP + 1];
            b[m] = m as u32;
            let mut max_j = m;
            let mut token_idx = 0u32;
            let mut has_any = false;

            self.for_each_shingle(text, |token| {
                has_any = true;
                token_idx = token_idx.wrapping_add(1);
                if token_idx == 0 {
                    q[..m].fill(0);
                    token_idx = 1;
                }
                let mut state = mix64(token ^ self.oph_seed);
                let mut j = 0usize;
                while j <= max_j && j < m {
                    state = state.wrapping_add(ROLL_BASE);
                    let rnd = mix64(state);
                    let r = rnd as u32;
                    let span = (m - j) as u64;
                    let k_rand = j + (((rnd >> 32).wrapping_mul(span)) >> 32) as usize;

                    let pj = if q[j] == token_idx { p[j] } else { j as u32 };
                    let pk = if q[k_rand] == token_idx {
                        p[k_rand]
                    } else {
                        k_rand as u32
                    };
                    p[k_rand] = pj;
                    q[k_rand] = token_idx;

                    let c = pk as usize;
                    let cand = ((j as u64) << 32) | (r as u64);
                    if cand < h[c] {
                        let old_j = (h[c] >> 32) as usize;
                        h[c] = cand;
                        b[old_j] -= 1;
                        b[j] += 1;
                        while max_j > 0 && b[max_j] == 0 {
                            max_j -= 1;
                        }
                    }
                    j += 1;
                }
            });

            if !has_any {
                return MinHashSignature::new(vec![u64::MAX; m]);
            }
            MinHashSignature::new(h[..m].to_vec())
        } else {
            let mut tokens = Vec::new();
            self.for_each_shingle(text, |t| tokens.push(t));
            self.compute_super_minhash(tokens)
        }
    }

    /// Generate a MinHash signature from a set of token hashes.
    ///
    /// Each token hash is mapped through `num_permutations` hash permutations
    /// (or OPH + Optimal Densification / SuperMinHash), keeping the minimum hash per slot.
    #[must_use]
    pub fn signature(&self, tokens: &HashSet<u64>) -> MinHashSignature {
        if tokens.is_empty() {
            return MinHashSignature::new(vec![u64::MAX; self.num_permutations]);
        }

        match self.strategy {
            MinHashStrategy::SimdLinear => {
                let mut min_hashes = vec![u32::MAX; self.num_permutations];
                for &token in tokens {
                    self.update_linear(&mut min_hashes, token);
                }
                let values = min_hashes.into_iter().map(u64::from).collect();
                MinHashSignature::new(values)
            }
            MinHashStrategy::OnePermutationDensified => {
                let mut bins = vec![u64::MAX; self.num_permutations];
                for &token in tokens {
                    self.update_oph(&mut bins, token);
                }
                self.densify_oph(&mut bins);
                MinHashSignature::new(bins)
            }
            MinHashStrategy::SuperMinHash => self.compute_super_minhash(tokens.iter().copied()),
        }
    }

    /// Generate a MinHash signature directly from text.
    ///
    /// Streams rolling n-gram shingle hashes directly into the MinHash accumulator
    /// without allocating per-shingle strings or an intermediate `HashSet` (valid
    /// because `min` is idempotent over repeated shingles).
    #[must_use]
    pub fn signature_from_text(&self, text: &str) -> MinHashSignature {
        let mut has_any = false;

        match self.strategy {
            MinHashStrategy::SimdLinear => {
                // Stack buffer for common sizes (<= 256) avoids even a temporary Vec<u32> alloc.
                if self.num_permutations <= 256 {
                    let mut buf = [u32::MAX; 256];
                    let slice = &mut buf[..self.num_permutations];
                    self.for_each_shingle(text, |token| {
                        has_any = true;
                        self.update_linear(slice, token);
                    });
                    if !has_any {
                        return MinHashSignature::new(vec![u64::MAX; self.num_permutations]);
                    }
                    let values = slice.iter().map(|&v| u64::from(v)).collect();
                    MinHashSignature::new(values)
                } else {
                    let mut min_hashes = vec![u32::MAX; self.num_permutations];
                    self.for_each_shingle(text, |token| {
                        has_any = true;
                        self.update_linear(&mut min_hashes, token);
                    });
                    if !has_any {
                        return MinHashSignature::new(vec![u64::MAX; self.num_permutations]);
                    }
                    let values = min_hashes.into_iter().map(u64::from).collect();
                    MinHashSignature::new(values)
                }
            }
            MinHashStrategy::OnePermutationDensified => {
                let mut bins = vec![u64::MAX; self.num_permutations];
                self.for_each_shingle(text, |token| {
                    has_any = true;
                    self.update_oph(&mut bins, token);
                });
                if !has_any {
                    return MinHashSignature::new(bins);
                }
                self.densify_oph(&mut bins);
                MinHashSignature::new(bins)
            }
            MinHashStrategy::SuperMinHash => self.compute_super_minhash_from_text(text),
        }
    }

    /// Generate a 32-bit `SimdLinear` MinHash signature directly into `out` with zero heap
    /// allocation (used by flat contiguous batch deduplication).
    pub fn signature_u32_into(&self, text: &str, out: &mut [u32]) {
        debug_assert_eq!(out.len(), self.num_permutations);
        out.fill(u32::MAX);
        self.for_each_shingle(text, |token| {
            self.update_linear(out, token);
        });
    }

    /// Generate a 64-bit MinHash signature directly into `out` with zero heap allocation
    /// (bit-for-bit identical to [`signature_from_text`](Self::signature_from_text)).
    pub fn signature_u64_into(&self, text: &str, out: &mut [u64]) {
        debug_assert_eq!(out.len(), self.num_permutations);
        match self.strategy {
            MinHashStrategy::SimdLinear => {
                let mut has_any = false;
                if self.num_permutations <= 256 {
                    let mut buf = [u32::MAX; 256];
                    let slice = &mut buf[..self.num_permutations];
                    self.for_each_shingle(text, |token| {
                        has_any = true;
                        self.update_linear(slice, token);
                    });
                    if !has_any {
                        out.fill(u64::MAX);
                    } else {
                        for (dst, &src) in out.iter_mut().zip(slice.iter()) {
                            *dst = u64::from(src);
                        }
                    }
                } else {
                    let mut min_hashes = vec![u32::MAX; self.num_permutations];
                    self.for_each_shingle(text, |token| {
                        has_any = true;
                        self.update_linear(&mut min_hashes, token);
                    });
                    if !has_any {
                        out.fill(u64::MAX);
                    } else {
                        for (dst, &src) in out.iter_mut().zip(min_hashes.iter()) {
                            *dst = u64::from(src);
                        }
                    }
                }
            }
            MinHashStrategy::OnePermutationDensified => {
                let mut has_any = false;
                out.fill(u64::MAX);
                self.for_each_shingle(text, |token| {
                    has_any = true;
                    self.update_oph(out, token);
                });
                if has_any {
                    self.densify_oph(out);
                }
            }
            MinHashStrategy::SuperMinHash => {
                let sig = self.compute_super_minhash_from_text(text);
                out.copy_from_slice(&sig.values);
            }
        }
    }

    /// Same as [`Self::signature_u32_into`], assuming `out` is already filled with `u32::MAX`.
    #[inline]
    pub fn signature_u32_into_preinit(&self, text: &str, out: &mut [u32]) {
        debug_assert_eq!(out.len(), self.num_permutations);
        self.for_each_shingle(text, |token| {
            self.update_linear(out, token);
        });
    }

    /// Estimate Jaccard similarity between two flat 32-bit MinHash slices using 16-lane NEON SIMD.
    #[must_use]
    pub fn similarity_u32(a: &[u32], b: &[u32]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let len = a.len();
        if len == 0 {
            return 0.0;
        }

        #[cfg(target_arch = "aarch64")]
        let matches = {
            use std::arch::aarch64::{
                vaddq_u32, vaddvq_u32, vceqq_u32, vdupq_n_u32, vld1q_u32, vsubq_u32,
            };
            let p1 = a.as_ptr();
            let p2 = b.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 16 <= len` bounds every 4-lane `u32` NEON load.
            // `vceqq_u32` returns `u32::MAX` (-1) on equal lanes so `vsubq_u32` adds +1.
            unsafe {
                let mut acc0 = vdupq_n_u32(0);
                let mut acc1 = vdupq_n_u32(0);
                let mut acc2 = vdupq_n_u32(0);
                let mut acc3 = vdupq_n_u32(0);
                while i + 16 <= len {
                    acc0 = vsubq_u32(acc0, vceqq_u32(vld1q_u32(p1.add(i)), vld1q_u32(p2.add(i))));
                    acc1 = vsubq_u32(
                        acc1,
                        vceqq_u32(vld1q_u32(p1.add(i + 4)), vld1q_u32(p2.add(i + 4))),
                    );
                    acc2 = vsubq_u32(
                        acc2,
                        vceqq_u32(vld1q_u32(p1.add(i + 8)), vld1q_u32(p2.add(i + 8))),
                    );
                    acc3 = vsubq_u32(
                        acc3,
                        vceqq_u32(vld1q_u32(p1.add(i + 12)), vld1q_u32(p2.add(i + 12))),
                    );
                    i += 16;
                }
                while i + 4 <= len {
                    acc0 = vsubq_u32(acc0, vceqq_u32(vld1q_u32(p1.add(i)), vld1q_u32(p2.add(i))));
                    i += 4;
                }
                let total_v = vaddq_u32(vaddq_u32(acc0, acc1), vaddq_u32(acc2, acc3));
                let mut total = vaddvq_u32(total_v) as usize;
                while i < len {
                    total += usize::from(a[i] == b[i]);
                    i += 1;
                }
                total
            }
        };

        #[cfg(not(target_arch = "aarch64"))]
        let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();

        matches as f64 / len as f64
    }

    /// Tokenize text into n-gram shingle hashes (case-insensitive).
    #[must_use]
    pub fn tokenize(&self, text: &str) -> HashSet<u64> {
        let mut tokens = HashSet::new();
        self.for_each_shingle(text, |hash| {
            tokens.insert(hash);
        });
        tokens
    }

    /// Estimate Jaccard similarity from two MinHash signatures.
    ///
    /// The similarity is approximated by the fraction of hash values
    /// that match between the two signatures.
    #[must_use]
    pub fn similarity(sig1: &MinHashSignature, sig2: &MinHashSignature) -> f64 {
        assert_eq!(
            sig1.values.len(),
            sig2.values.len(),
            "Signatures must have the same length"
        );

        if sig1.values.is_empty() {
            return 0.0;
        }

        #[cfg(target_arch = "aarch64")]
        let matches = {
            use std::arch::aarch64::{
                vaddq_u64, vceqq_u64, vdupq_n_u64, vgetq_lane_u64, vld1q_u64, vsubq_u64,
            };
            let len = sig1.values.len();
            let p1 = sig1.values.as_ptr();
            let p2 = sig2.values.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 8 <= len` bounds every 2-lane `u64` NEON load. `vceqq_u64`
            // produces `u64::MAX` (-1 mod 2^64) on equal lanes, so `vsubq_u64` adds +1.
            unsafe {
                let mut acc0 = vdupq_n_u64(0);
                let mut acc1 = vdupq_n_u64(0);
                let mut acc2 = vdupq_n_u64(0);
                let mut acc3 = vdupq_n_u64(0);
                while i + 8 <= len {
                    acc0 = vsubq_u64(acc0, vceqq_u64(vld1q_u64(p1.add(i)), vld1q_u64(p2.add(i))));
                    acc1 = vsubq_u64(
                        acc1,
                        vceqq_u64(vld1q_u64(p1.add(i + 2)), vld1q_u64(p2.add(i + 2))),
                    );
                    acc2 = vsubq_u64(
                        acc2,
                        vceqq_u64(vld1q_u64(p1.add(i + 4)), vld1q_u64(p2.add(i + 4))),
                    );
                    acc3 = vsubq_u64(
                        acc3,
                        vceqq_u64(vld1q_u64(p1.add(i + 6)), vld1q_u64(p2.add(i + 6))),
                    );
                    i += 8;
                }
                let sum = vaddq_u64(vaddq_u64(acc0, acc1), vaddq_u64(acc2, acc3));
                let mut m = (vgetq_lane_u64::<0>(sum) + vgetq_lane_u64::<1>(sum)) as usize;
                while i < len {
                    m += usize::from(sig1.values[i] == sig2.values[i]);
                    i += 1;
                }
                m
            }
        };

        #[cfg(not(target_arch = "aarch64"))]
        let matches = {
            let mut m = 0usize;
            let mut c1 = sig1.values.chunks_exact(8);
            let mut c2 = sig2.values.chunks_exact(8);
            for (a, b) in (&mut c1).zip(&mut c2) {
                for j in 0..8 {
                    m += usize::from(a[j] == b[j]);
                }
            }
            for (&a, &b) in c1.remainder().iter().zip(c2.remainder().iter()) {
                m += usize::from(a == b);
            }
            m
        };

        matches as f64 / sig1.values.len() as f64
    }
}

impl Default for MinHasher {
    fn default() -> Self {
        Self::new(DEFAULT_NUM_PERMUTATIONS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_minhash_identical_documents() {
        let hasher = MinHasher::new(128);
        let text = "The quick brown fox jumps over the lazy dog";

        let sig1 = hasher.signature_from_text(text);
        let sig2 = hasher.signature_from_text(text);

        let similarity = MinHasher::similarity(&sig1, &sig2);
        assert!(
            (similarity - 1.0).abs() < f64::EPSILON,
            "Identical documents should have similarity 1.0, got {similarity}"
        );
    }

    #[test]
    fn test_minhash_similar_documents() {
        let hasher = MinHasher::new(128);
        let text1 = "The quick brown fox jumps over the lazy dog in the park";
        let text2 = "The quick brown fox leaps over the lazy dog in the garden";

        let sig1 = hasher.signature_from_text(text1);
        let sig2 = hasher.signature_from_text(text2);

        let similarity = MinHasher::similarity(&sig1, &sig2);
        // These documents share some n-grams; with 5-gram shingling,
        // one word difference creates many different shingles
        assert!(
            similarity > 0.05,
            "Similar documents should have some similarity, got {similarity}"
        );
    }

    #[test]
    fn test_minhash_different_documents() {
        let hasher = MinHasher::new(128);
        let text1 = "The quick brown fox jumps over the lazy dog";
        let text2 = "Completely different text about machine learning algorithms";

        let sig1 = hasher.signature_from_text(text1);
        let sig2 = hasher.signature_from_text(text2);

        let similarity = MinHasher::similarity(&sig1, &sig2);
        assert!(
            similarity < 0.3,
            "Different documents should have low similarity, got {similarity}"
        );
    }

    #[test]
    fn test_minhash_empty_document() {
        let hasher = MinHasher::new(128);
        let sig = hasher.signature_from_text("");

        assert_eq!(sig.len(), 128);
        // All values should be u64::MAX for empty document
        assert!(sig.values.iter().all(|&v| v == u64::MAX));
    }

    #[test]
    fn test_minhash_signature_length() {
        for num_perms in [64, 128, 256] {
            let hasher = MinHasher::new(num_perms);
            let sig = hasher.signature_from_text("Some test document");
            assert_eq!(sig.len(), num_perms);
        }
    }

    #[test]
    fn test_minhash_reproducibility() {
        let hasher1 = MinHasher::with_seed(128, 12345);
        let hasher2 = MinHasher::with_seed(128, 12345);
        let text = "Reproducibility test document";

        let sig1 = hasher1.signature_from_text(text);
        let sig2 = hasher2.signature_from_text(text);

        assert_eq!(sig1, sig2, "Same seed should produce same signature");
    }

    #[test]
    fn test_tokenize_basic() {
        let hasher = MinHasher::new(128).with_ngram_size(3);
        let text = "one two three four five";
        let tokens = hasher.tokenize(text);

        // Should have 3 trigrams: "one two three", "two three four", "three four five"
        assert_eq!(tokens.len(), 3);
    }

    #[test]
    fn test_tokenize_short_text() {
        let hasher = MinHasher::new(128).with_ngram_size(5);
        let text = "one two three";
        let tokens = hasher.tokenize(text);

        // Text has fewer words than ngram_size, should use whole text as one shingle
        assert_eq!(tokens.len(), 1);
    }

    #[test]
    fn test_jaccard_approximation() {
        // Test that MinHash gives a reasonable approximation of Jaccard similarity
        let hasher = MinHasher::new(256); // More permutations for better accuracy

        // Create two documents with known overlap
        let text1 = "word1 word2 word3 word4 word5 word6 word7 word8 word9 word10";
        let text2 = "word1 word2 word3 word4 word5 wordA wordB wordC wordD wordE";

        let tokens1 = hasher.tokenize(text1);
        let tokens2 = hasher.tokenize(text2);

        // Compute exact Jaccard
        let intersection: HashSet<_> = tokens1.intersection(&tokens2).collect();
        let union: HashSet<_> = tokens1.union(&tokens2).collect();
        let exact_jaccard = intersection.len() as f64 / union.len() as f64;

        // Compute MinHash approximation
        let sig1 = hasher.signature(&tokens1);
        let sig2 = hasher.signature(&tokens2);
        let minhash_similarity = MinHasher::similarity(&sig1, &sig2);

        // Should be within reasonable margin (depends on number of permutations)
        let diff = (exact_jaccard - minhash_similarity).abs();
        assert!(
            diff < 0.2,
            "MinHash should approximate Jaccard. Exact: {exact_jaccard}, MinHash: {minhash_similarity}"
        );
    }

    #[test]
    fn test_signature_from_token_set() {
        let hasher = MinHasher::new(128);
        let mut tokens = HashSet::new();
        tokens.insert(1u64);
        tokens.insert(2u64);
        tokens.insert(3u64);

        let sig = hasher.signature(&tokens);
        assert_eq!(sig.len(), 128);
        // Values should not all be u64::MAX since we have tokens
        assert!(!sig.values.iter().all(|&v| v == u64::MAX));
    }

    #[test]
    fn test_streaming_matches_tokenized_signature() {
        let text = "the quick brown fox jumps over the lazy dog the quick brown fox jumps";
        for strategy in [
            MinHashStrategy::SimdLinear,
            MinHashStrategy::OnePermutationDensified,
            MinHashStrategy::SuperMinHash,
        ] {
            let hasher = MinHasher::new(128).with_strategy(strategy);
            let tokens = hasher.tokenize(text);
            let sig_tokens = hasher.signature(&tokens);
            let sig_stream = hasher.signature_from_text(text);
            assert_eq!(
                sig_tokens, sig_stream,
                "Streaming signature must exactly match tokenized signature for {strategy:?}"
            );
        }
    }

    #[test]
    fn test_rolling_shingle_position_invariance() {
        let hasher = MinHasher::new(128).with_ngram_size(5);
        let t1 = hasher.tokenize("alpha beta gamma delta epsilon zeta");
        let t2 = hasher.tokenize("prefix1 prefix2 alpha beta gamma delta epsilon");
        // Both contain the exact 5-gram "alpha beta gamma delta epsilon"
        let shared: Vec<_> = t1.intersection(&t2).collect();
        assert_eq!(
            shared.len(),
            1,
            "Rolling shingle hash must be position-invariant"
        );
    }

    #[test]
    fn test_large_ngram_heap_fallback() {
        let hasher = MinHasher::new(64).with_ngram_size(20);
        let words: Vec<String> = (0..30).map(|i| format!("w{i}")).collect();
        let text = words.join(" ");
        let tokens = hasher.tokenize(&text);
        assert_eq!(tokens.len(), 11);
        let sig1 = hasher.signature(&tokens);
        let sig2 = hasher.signature_from_text(&text);
        assert_eq!(sig1, sig2);
    }

    #[test]
    fn test_jaccard_accuracy_both_strategies() {
        // Verify unbiased Jaccard estimation across multiple overlap levels on 200-token sets.
        let mut rng = StdRng::seed_from_u64(777);
        for strategy in [
            MinHashStrategy::SimdLinear,
            MinHashStrategy::OnePermutationDensified,
            MinHashStrategy::SuperMinHash,
        ] {
            let hasher = MinHasher::with_seed(128, 99).with_strategy(strategy);
            let mut sq_err_sum = 0.0;
            let mut trials = 0usize;

            for &shared_count in &[0usize, 40, 100, 160, 190, 200] {
                for _ in 0..25 {
                    let unique_each = 200 - shared_count;
                    let shared: Vec<u64> = (0..shared_count).map(|_| rng.gen()).collect();
                    let mut s1: HashSet<u64> = shared.iter().copied().collect();
                    let mut s2: HashSet<u64> = shared.iter().copied().collect();
                    for _ in 0..unique_each {
                        s1.insert(rng.gen());
                        s2.insert(rng.gen());
                    }

                    let inter = s1.intersection(&s2).count() as f64;
                    let union = s1.union(&s2).count() as f64;
                    let exact = inter / union;

                    let sig1 = hasher.signature(&s1);
                    let sig2 = hasher.signature(&s2);
                    let est = MinHasher::similarity(&sig1, &sig2);

                    let err = est - exact;
                    sq_err_sum += err * err;
                    trials += 1;
                }
            }

            let rmse = (sq_err_sum / trials as f64).sqrt();
            // Theoretical RMSE for k=128 at J=0.5 is sqrt(0.25/128) ≈ 0.044.
            assert!(
                rmse < 0.06,
                "{strategy:?} Jaccard RMSE too high: {rmse:.4} (expected < 0.06)"
            );
        }
    }

    #[test]
    fn test_minhash_case_insensitive() {
        let hasher = MinHasher::new(128);
        let sig_lower = hasher.signature_from_text("the quick brown fox jumps over the lazy dog");
        let sig_upper = hasher.signature_from_text("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG");
        let sig_mixed = hasher.signature_from_text("The Quick Brown Fox Jumps Over The Lazy Dog");

        assert_eq!(sig_lower, sig_upper);
        assert_eq!(sig_lower, sig_mixed);
        assert!((MinHasher::similarity(&sig_lower, &sig_upper) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_minhash_whitespace_only_document() {
        let hasher = MinHasher::new(128);
        let sig_empty = hasher.signature_from_text("");
        let sig_ws = hasher.signature_from_text("   \t\n  ");

        assert_eq!(sig_empty, sig_ws);
        assert!(sig_ws.values.iter().all(|&v| v == u64::MAX));
    }
}
