//! Locality-Sensitive Hashing (LSH) for efficient candidate pair generation.
//!
//! LSH groups similar documents into buckets based on their MinHash signatures,
//! allowing O(n) candidate generation instead of O(n^2).
//!
//! ## Optimizations
//! - **Zero-allocation band hashing**: Hashes `&[u64]` band slices directly as bytes
//!   without heap-allocating a `Vec<u8>` per band.
//! - **Identity hasher for bucket maps**: Band keys are already uniform 64-bit `xxh3`
//!   hashes, eliminating redundant SipHash overhead on every insert.
//! - **O(B) star-linking and verified-representative Union-Find clustering**:
//!   Prevents quadratic `O(B^2)` blowups on large boilerplate duplicate buckets.

use crate::cluster::UnionFind;
use crate::minhash::MinHashSignature;
use mithril_core::hashing::hash_with_seed;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Document ID type.
pub type DocId = u64;

/// Maximum distinct component representatives tracked per collision bucket during
/// verified clustering. Guarantees strict `O(B)` work even under adversarial collisions
/// while handling false-positive anchor documents cleanly.
const MAX_BUCKET_REPS: usize = 8;

/// Identity hasher for pre-hashed `u64` band keys (already produced by xxHash3).
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = hash_with_seed(bytes, 0);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type IdentityBuildHasher = BuildHasherDefault<IdentityHasher>;

/// Hash a slice of `u64` signature values into a single `u64` band hash with zero allocation.
#[inline]
pub(crate) fn hash_band_values(values: &[u64]) -> u64 {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `values` is a valid aligned slice of initialized `u64`s, `u8` has
        // alignment 1 and no invalid bit patterns, and the returned slice lifetime is
        // bounded by `values`. On little-endian targets this yields the exact same
        // bytes as `values.iter().flat_map(|v| v.to_le_bytes())`.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        hash_with_seed(bytes, 0)
    }

    #[cfg(not(target_endian = "little"))]
    {
        let mut stack_buf = [0u8; 256];
        let byte_len = std::mem::size_of_val(values);
        if byte_len <= stack_buf.len() {
            for (i, &v) in values.iter().enumerate() {
                stack_buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            hash_with_seed(&stack_buf[..byte_len], 0)
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            hash_with_seed(&bytes, 0)
        }
    }
}

/// Inline bucket storage that avoids heap-allocating a `Vec<DocId>` for singleton buckets
/// (the common case for unique documents in LSH).
#[derive(Clone, Debug)]
enum Bucket {
    Single(DocId),
    Multi(Vec<DocId>),
}

impl Bucket {
    #[inline]
    fn push(&mut self, doc_id: DocId) {
        match self {
            Bucket::Single(first) => {
                let first_id = *first;
                *self = Bucket::Multi(vec![first_id, doc_id]);
            }
            Bucket::Multi(vec) => vec.push(doc_id),
        }
    }

    #[inline]
    fn as_multi(&self) -> Option<&[DocId]> {
        match self {
            Bucket::Single(_) => None,
            Bucket::Multi(vec) => Some(vec.as_slice()),
        }
    }
}

/// LSH index for finding candidate duplicate pairs.
///
/// The index divides each MinHash signature into bands of rows.
/// Documents that share at least one band hash are considered candidates.
pub struct LshIndex {
    /// Number of bands (groups of rows).
    num_bands: usize,
    /// Rows per band.
    rows_per_band: usize,
    /// Buckets for each band: band_id -> hash -> bucket.
    buckets: Vec<HashMap<u64, Bucket, IdentityBuildHasher>>,
}

impl LshIndex {
    /// Create a new LSH index with the specified band configuration.
    ///
    /// # Arguments
    /// * `num_bands` - Number of bands to divide the signature into
    /// * `rows_per_band` - Number of rows (hash values) per band
    #[must_use]
    pub fn new(num_bands: usize, rows_per_band: usize) -> Self {
        Self {
            num_bands,
            rows_per_band,
            buckets: (0..num_bands)
                .map(|_| HashMap::with_hasher(IdentityBuildHasher::default()))
                .collect(),
        }
    }

    /// Create a new LSH index with pre-allocated bucket capacity per band.
    #[must_use]
    pub fn with_capacity(num_bands: usize, rows_per_band: usize, expected_docs: usize) -> Self {
        Self {
            num_bands,
            rows_per_band,
            buckets: (0..num_bands)
                .map(|_| {
                    HashMap::with_capacity_and_hasher(expected_docs, IdentityBuildHasher::default())
                })
                .collect(),
        }
    }

    /// Create LSH index with target similarity threshold.
    ///
    /// For a threshold t with b bands and r rows per band:
    /// P(candidates) ≈ 1 - (1 - t^r)^b
    ///
    /// This method finds optimal b and r values for the given threshold.
    #[must_use]
    pub fn with_threshold(num_permutations: usize, threshold: f64) -> Self {
        let (num_bands, rows_per_band) = Self::optimize_params(num_permutations, threshold);
        Self::new(num_bands, rows_per_band)
    }

    /// Create LSH index with target similarity threshold and pre-allocated capacity.
    #[must_use]
    pub fn with_threshold_and_capacity(
        num_permutations: usize,
        threshold: f64,
        expected_docs: usize,
    ) -> Self {
        let (num_bands, rows_per_band) = Self::optimize_params(num_permutations, threshold);
        Self::with_capacity(num_bands, rows_per_band, expected_docs)
    }

    /// Find optimal band/row parameters for the given threshold.
    ///
    /// Returns (num_bands, rows_per_band) with `b * r <= n` that best matches
    /// the target threshold.
    pub fn optimize_params(n: usize, t: f64) -> (usize, usize) {
        if n == 0 {
            return (1, 0);
        }

        let mut best = (1, n);
        let mut best_diff = f64::MAX;

        for b in 1..=n {
            let r = n / b;
            if r == 0 {
                continue;
            }
            // Threshold where P(candidate) ≈ 0.5
            // The S-curve threshold is approximately (1/b)^(1/r)
            let estimated_t = (1.0 / b as f64).powf(1.0 / r as f64);
            let diff = (estimated_t - t).abs();
            if diff < best_diff {
                best = (b, r);
                best_diff = diff;
            }
        }

        best
    }

    /// Get the number of bands.
    #[must_use]
    pub fn num_bands(&self) -> usize {
        self.num_bands
    }

    /// Get the number of rows per band.
    #[must_use]
    pub fn rows_per_band(&self) -> usize {
        self.rows_per_band
    }

    /// Add a document signature to the index.
    ///
    /// The signature is divided into bands, and each band is hashed
    /// to place the document into buckets.
    pub fn insert(&mut self, doc_id: DocId, signature: &MinHashSignature) {
        assert!(
            signature.len() >= self.num_bands * self.rows_per_band,
            "Signature too short for LSH configuration"
        );

        for band in 0..self.num_bands {
            let start = band * self.rows_per_band;
            let end = start + self.rows_per_band;
            let band_hash = self.hash_band(&signature.values[start..end]);

            self.buckets[band]
                .entry(band_hash)
                .and_modify(|bucket| bucket.push(doc_id))
                .or_insert(Bucket::Single(doc_id));
        }
    }

    /// Insert a contiguous batch of signatures (`doc_id = 0..signatures.len()`) in parallel
    /// across LSH bands using rayon.
    pub fn insert_batch_par(&mut self, signatures: &[MinHashSignature]) {
        if signatures.is_empty() {
            return;
        }
        let rows = self.rows_per_band;
        let min_len = self.num_bands * rows;
        debug_assert!(signatures.iter().all(|s| s.len() >= min_len));

        // Parallelize across independent band hashmaps when the batch is large enough.
        if signatures.len() >= 256 && self.num_bands > 1 {
            self.buckets
                .par_iter_mut()
                .enumerate()
                .for_each(|(band, band_map)| {
                    let start = band * rows;
                    let end = start + rows;
                    for (doc_idx, sig) in signatures.iter().enumerate() {
                        let band_hash = hash_band_values(&sig.values[start..end]);
                        let doc_id = doc_idx as DocId;
                        band_map
                            .entry(band_hash)
                            .and_modify(|bucket| bucket.push(doc_id))
                            .or_insert(Bucket::Single(doc_id));
                    }
                });
        } else {
            for (doc_idx, sig) in signatures.iter().enumerate() {
                self.insert(doc_idx as DocId, sig);
            }
        }
    }

    /// Hash a band of signature values to a single u64 without heap allocation.
    #[inline]
    fn hash_band(&self, values: &[u64]) -> u64 {
        hash_band_values(values)
    }

    /// Iterate over all buckets containing more than one document.
    pub fn collision_buckets(&self) -> impl Iterator<Item = &[DocId]> + '_ {
        self.buckets
            .iter()
            .flat_map(|band_buckets| band_buckets.values())
            .filter_map(Bucket::as_multi)
    }

    /// Get all candidate pairs from the index (all-pairs per bucket).
    ///
    /// Returns an iterator over unique (doc_id1, doc_id2) pairs where
    /// doc_id1 < doc_id2 and the documents share at least one bucket.
    ///
    /// Note: For datasets with large duplicate clusters (boilerplate buckets),
    /// prefer [`candidate_star_pairs`](Self::candidate_star_pairs),
    /// [`cluster_candidates`](Self::cluster_candidates), or
    /// [`cluster_with_verifier`](Self::cluster_with_verifier) which run in `O(B)`
    /// per bucket instead of `O(B^2)`.
    pub fn candidates(&self) -> impl Iterator<Item = (DocId, DocId)> + '_ {
        let mut seen = HashSet::new();

        self.buckets
            .iter()
            .flat_map(|band_buckets| {
                band_buckets
                    .values()
                    .filter_map(Bucket::as_multi)
                    .flat_map(|bucket| {
                        bucket.iter().enumerate().flat_map(move |(i, &id1)| {
                            bucket[i + 1..].iter().map(move |&id2| {
                                // Ensure consistent ordering
                                if id1 < id2 {
                                    (id1, id2)
                                } else {
                                    (id2, id1)
                                }
                            })
                        })
                    })
            })
            .filter(move |pair| seen.insert(*pair))
    }

    /// Get candidate pairs as a vector (useful for parallel processing).
    #[must_use]
    pub fn candidates_vec(&self) -> Vec<(DocId, DocId)> {
        self.candidates().collect()
    }

    /// Generate O(B) star-linked candidate pairs per collision bucket.
    ///
    /// Links each bucket's anchor (`bucket[0]`) to every other document in the bucket,
    /// yielding at most `B - 1` pairs per bucket instead of `B * (B - 1) / 2` while
    /// preserving connected components for duplicate clustering.
    #[must_use]
    pub fn candidate_star_pairs(&self) -> Vec<(DocId, DocId)> {
        let mut seen = HashSet::new();
        let mut pairs = Vec::new();

        for bucket in self.collision_buckets() {
            let anchor = bucket[0];
            for &id in &bucket[1..] {
                let pair = if anchor < id {
                    (anchor, id)
                } else {
                    (id, anchor)
                };
                if seen.insert(pair) {
                    pairs.push(pair);
                }
            }
        }

        pairs
    }

    /// Cluster candidate duplicates directly into a [`UnionFind`] using O(B) star-linking.
    ///
    /// Performs zero intermediate pair allocations and avoids `O(B^2)` blowups on
    /// boilerplate buckets. Expects document IDs to be in `0..num_docs`.
    #[must_use]
    pub fn cluster_candidates(&self, num_docs: usize) -> UnionFind {
        let mut uf = UnionFind::new(num_docs);

        for bucket in self.collision_buckets() {
            let anchor = bucket[0] as usize;
            if anchor >= num_docs {
                continue;
            }
            for &id in &bucket[1..] {
                let d = id as usize;
                if d < num_docs {
                    uf.union(anchor, d);
                }
            }
        }

        uf
    }

    /// Cluster candidate duplicates into a [`UnionFind`] with verification in O(B) per bucket.
    ///
    /// Tracks a bounded set of cluster representatives per bucket (avoiding missed clusters
    /// if `bucket[0]` is a false-positive collision) and skips already-merged documents across
    /// bands in `O(α(n))` time. Returns `(union_find, candidate_checks, verified_merges)`.
    pub fn cluster_with_verifier<F>(&self, num_docs: usize, mut verify: F) -> (UnionFind, usize, usize)
    where
        F: FnMut(DocId, DocId) -> bool,
    {
        let mut uf = UnionFind::new(num_docs);
        let mut candidate_checks = 0usize;
        let mut verified_merges = 0usize;
        let mut reps: Vec<usize> = Vec::with_capacity(MAX_BUCKET_REPS);

        for bucket in self.collision_buckets() {
            reps.clear();
            for &doc_id in bucket {
                let d = doc_id as usize;
                if d >= num_docs {
                    continue;
                }

                let mut matched = false;
                for &rep in &reps {
                    // Fast path: already merged in an earlier band
                    if uf.find(d) == uf.find(rep) {
                        matched = true;
                        break;
                    }

                    candidate_checks += 1;
                    if verify(rep as DocId, doc_id) {
                        uf.union(rep, d);
                        verified_merges += 1;
                        matched = true;
                        break;
                    }
                }

                if !matched && reps.len() < MAX_BUCKET_REPS {
                    reps.push(d);
                }
            }
        }

        (uf, candidate_checks, verified_merges)
    }

    /// Get the number of buckets with multiple documents.
    #[must_use]
    pub fn num_collision_buckets(&self) -> usize {
        self.collision_buckets().count()
    }

    /// Get the total number of documents in the index.
    #[must_use]
    pub fn num_documents(&self) -> usize {
        // Every inserted document is placed into band 0, so scanning band 0 suffices.
        let Some(first_band) = self.buckets.first() else {
            return 0;
        };
        let mut seen = HashSet::new();
        for bucket in first_band.values() {
            match bucket {
                Bucket::Single(doc_id) => {
                    seen.insert(*doc_id);
                }
                Bucket::Multi(docs) => {
                    for &doc_id in docs {
                        seen.insert(doc_id);
                    }
                }
            }
        }
        seen.len()
    }

    /// Clear the index.
    pub fn clear(&mut self) {
        for band in &mut self.buckets {
            band.clear();
        }
    }

    /// Cache-resident parallel radix/sort-grouped LSH clustering directly over a batch
    /// of MinHash signatures — completely bypassing `HashMap` probing and singleton allocations.
    ///
    /// For each band in parallel:
    /// 1. Computes `(band_hash: u64, doc_idx: u32)` sequentially into a flat array.
    /// 2. Groups equal band hashes via 1-pass 8-bit MSB radix scatter (`n >= 2048`) +
    ///    L1-cache-resident unstable sort (or direct sort for small batches).
    /// 3. Emits only collision runs (`len > 1`) into a flat arena (zero per-bucket `Vec` allocs).
    /// 4. Merges runs into a [`UnionFind`] in `O(B)` per bucket with verified representatives.
    ///
    /// Returns `(union_find, candidate_checks, verified_merges)`.
    pub fn cluster_signatures_radix<F>(
        signatures: &[MinHashSignature],
        num_permutations: usize,
        threshold: f64,
        verify_candidates: bool,
        mut verify: F,
    ) -> (UnionFind, usize, usize)
    where
        F: FnMut(usize, usize) -> bool,
    {
        let n = signatures.len();
        if n <= 1 {
            return (UnionFind::new(n), 0, 0);
        }

        let (num_bands, rows_per_band) = Self::optimize_params(num_permutations, threshold);
        if rows_per_band == 0 {
            return (UnionFind::new(n), 0, 0);
        }

        // Parallel per-band radix/sort collision extraction into flat arenas.
        type BandArena = (Vec<u32>, Vec<(usize, usize)>);
        let band_collisions: Vec<BandArena> = (0..num_bands)
            .into_par_iter()
            .map(|band| {
                let start = band * rows_per_band;
                let end = start + rows_per_band;

                let mut entries: Vec<(u64, u32)> = Vec::with_capacity(n);
                for (doc_idx, sig) in signatures.iter().enumerate() {
                    let h = hash_band_values(&sig.values[start..end]);
                    entries.push((h, doc_idx as u32));
                }

                // 1-pass 8-bit MSB radix scatter into 256 L1-cache-friendly buckets for large n
                let sorted: Vec<(u64, u32)> = if n >= 2048 {
                    let mut counts = [0usize; 256];
                    for &(h, _) in &entries {
                        counts[(h >> 56) as usize] += 1;
                    }
                    let mut offsets = [0usize; 256];
                    let mut acc = 0usize;
                    for b in 0..256 {
                        offsets[b] = acc;
                        acc += counts[b];
                    }
                    let mut write_pos = offsets;
                    let mut buf = vec![(0u64, 0u32); n];
                    for &(h, id) in &entries {
                        let bucket = (h >> 56) as usize;
                        buf[write_pos[bucket]] = (h, id);
                        write_pos[bucket] += 1;
                    }
                    for b in 0..256 {
                        let s = offsets[b];
                        let e = s + counts[b];
                        if e - s > 1 {
                            buf[s..e].sort_unstable_by_key(|&(h, _)| h);
                        }
                    }
                    buf
                } else {
                    entries.sort_unstable_by_key(|&(h, _)| h);
                    entries
                };

                // Extract only collision runs (len > 1) into a compact flat arena
                let mut arena = Vec::new();
                let mut runs = Vec::new();
                let mut i = 0usize;
                while i < n {
                    let h = sorted[i].0;
                    let mut j = i + 1;
                    while j < n && sorted[j].0 == h {
                        j += 1;
                    }
                    if j - i > 1 {
                        let r_start = arena.len();
                        for &(_, id) in &sorted[i..j] {
                            arena.push(id);
                        }
                        runs.push((r_start, arena.len()));
                    }
                    i = j;
                }

                (arena, runs)
            })
            .collect();

        // Merge collision runs into UnionFind in O(B) per bucket
        let mut uf = UnionFind::new(n);
        let mut candidate_checks = 0usize;
        let mut verified_merges = 0usize;

        if verify_candidates {
            let mut reps: Vec<usize> = Vec::with_capacity(MAX_BUCKET_REPS);
            for (arena, runs) in &band_collisions {
                for &(r_start, r_end) in runs {
                    reps.clear();
                    for &doc_u32 in &arena[r_start..r_end] {
                        let d = doc_u32 as usize;
                        let mut matched = false;
                        for &rep in &reps {
                            if uf.find(d) == uf.find(rep) {
                                matched = true;
                                break;
                            }
                            candidate_checks += 1;
                            if verify(rep, d) {
                                uf.union(rep, d);
                                verified_merges += 1;
                                matched = true;
                                break;
                            }
                        }
                        if !matched && reps.len() < MAX_BUCKET_REPS {
                            reps.push(d);
                        }
                    }
                }
            }
        } else {
            for (arena, runs) in &band_collisions {
                for &(r_start, r_end) in runs {
                    let anchor = arena[r_start] as usize;
                    for &doc_u32 in &arena[r_start + 1..r_end] {
                        uf.union(anchor, doc_u32 as usize);
                        candidate_checks += 1;
                        verified_merges += 1;
                    }
                }
            }
        }

        (uf, candidate_checks, verified_merges)
    }

    /// Ultra-fast packed-key radix/sort LSH clustering directly over a flat contiguous
    /// `u32` signature matrix (`n * num_permutations` elements, zero per-doc heap allocations).
    ///
    /// Packs `(band_hash_40 << 24) | doc_idx` into a single 8-byte `u64` (halving L1/L2 cache
    /// footprint vs `(u64, u32)`) for batches up to 16.7M documents, uses a fast inline
    /// multiply-xor band hash, and verifies collisions with 16-lane NEON `similarity_u32`.
    pub fn cluster_flat_u32_radix(
        flat_sigs: &[u32],
        num_permutations: usize,
        threshold: f64,
        verify_candidates: bool,
    ) -> (UnionFind, usize, usize) {
        if num_permutations == 0 {
            return (UnionFind::new(0), 0, 0);
        }
        let n = flat_sigs.len() / num_permutations;
        if n <= 1 {
            return (UnionFind::new(n), 0, 0);
        }

        let (num_bands, rows_per_band) = Self::optimize_params(num_permutations, threshold);
        if rows_per_band == 0 {
            return (UnionFind::new(n), 0, 0);
        }

        const PACKED_DOC_MASK: u64 = 0x00FF_FFFF; // 24-bit doc_idx (up to 16.7M docs)
        const PACKED_HASH_MASK: u64 = !PACKED_DOC_MASK; // 40-bit band hash
        const MULT_A: u64 = 0x9E37_79B9_7F4A_7C15;
        const MULT_B: u64 = 0xBF58_476D_1CE4_E5B9;

        #[inline(always)]
        fn hash_u32_band(slice: &[u32]) -> u64 {
            let mut h = 0x517C_C1B7_2722_0A95u64 ^ (slice.len() as u64);
            for &v in slice {
                h = (h ^ (v as u64)).wrapping_mul(MULT_A);
            }
            h ^= h >> 30;
            h = h.wrapping_mul(MULT_B);
            h ^ (h >> 27)
        }

        type BandArena = (Vec<u32>, Vec<(usize, usize)>);
        let band_collisions: Vec<BandArena> = (0..num_bands)
            .into_par_iter()
            .map(|band| {
                let b_start = band * rows_per_band;
                let b_end = b_start + rows_per_band;

                if n <= PACKED_DOC_MASK as usize {
                    // Single 8-byte u64 per doc: fits completely in L1/L2 cache!
                    let mut entries: Vec<u64> = Vec::with_capacity(n);
                    for doc_idx in 0..n {
                        let base = doc_idx * num_permutations;
                        let h = hash_u32_band(&flat_sigs[base + b_start..base + b_end]);
                        entries.push((h & PACKED_HASH_MASK) | (doc_idx as u64));
                    }

                    let sorted: Vec<u64> = if n >= 16_384 {
                        let mut counts = [0usize; 256];
                        for &e in &entries {
                            counts[(e >> 56) as usize] += 1;
                        }
                        let mut offsets = [0usize; 256];
                        let mut acc = 0usize;
                        for b in 0..256 {
                            offsets[b] = acc;
                            acc += counts[b];
                        }
                        let mut write_pos = offsets;
                        let mut buf = vec![0u64; n];
                        for &e in &entries {
                            let bucket = (e >> 56) as usize;
                            buf[write_pos[bucket]] = e;
                            write_pos[bucket] += 1;
                        }
                        for b in 0..256 {
                            let s = offsets[b];
                            let e = s + counts[b];
                            if e - s > 1 {
                                buf[s..e].sort_unstable();
                            }
                        }
                        buf
                    } else {
                        entries.sort_unstable();
                        entries
                    };

                    let mut arena = Vec::new();
                    let mut runs = Vec::new();
                    let mut i = 0usize;
                    while i < n {
                        let h = sorted[i] & PACKED_HASH_MASK;
                        let mut j = i + 1;
                        while j < n && (sorted[j] & PACKED_HASH_MASK) == h {
                            j += 1;
                        }
                        if j - i > 1 {
                            let r_start = arena.len();
                            for &entry in &sorted[i..j] {
                                arena.push((entry & PACKED_DOC_MASK) as u32);
                            }
                            runs.push((r_start, arena.len()));
                        }
                        i = j;
                    }
                    (arena, runs)
                } else {
                    let mut entries: Vec<(u64, u32)> = Vec::with_capacity(n);
                    for doc_idx in 0..n {
                        let base = doc_idx * num_permutations;
                        let h = hash_u32_band(&flat_sigs[base + b_start..base + b_end]);
                        entries.push((h, doc_idx as u32));
                    }
                    entries.sort_unstable_by_key(|&(h, _)| h);
                    let mut arena = Vec::new();
                    let mut runs = Vec::new();
                    let mut i = 0usize;
                    while i < n {
                        let h = entries[i].0;
                        let mut j = i + 1;
                        while j < n && entries[j].0 == h {
                            j += 1;
                        }
                        if j - i > 1 {
                            let r_start = arena.len();
                            for &(_, id) in &entries[i..j] {
                                arena.push(id);
                            }
                            runs.push((r_start, arena.len()));
                        }
                        i = j;
                    }
                    (arena, runs)
                }
            })
            .collect();

        let mut uf = UnionFind::new(n);
        let mut candidate_checks = 0usize;
        let mut verified_merges = 0usize;

        if verify_candidates {
            let mut reps: Vec<usize> = Vec::with_capacity(MAX_BUCKET_REPS);
            for (arena, runs) in &band_collisions {
                for &(r_start, r_end) in runs {
                    reps.clear();
                    for &doc_u32 in &arena[r_start..r_end] {
                        let d = doc_u32 as usize;
                        let mut matched = false;
                        for &rep in &reps {
                            if uf.find(d) == uf.find(rep) {
                                matched = true;
                                break;
                            }
                            candidate_checks += 1;
                            let s_rep = &flat_sigs[rep * num_permutations..(rep + 1) * num_permutations];
                            let s_d = &flat_sigs[d * num_permutations..(d + 1) * num_permutations];
                            if crate::minhash::MinHasher::similarity_u32(s_rep, s_d) >= threshold {
                                uf.union(rep, d);
                                verified_merges += 1;
                                matched = true;
                                break;
                            }
                        }
                        if !matched && reps.len() < MAX_BUCKET_REPS {
                            reps.push(d);
                        }
                    }
                }
            }
        } else {
            for (arena, runs) in &band_collisions {
                for &(r_start, r_end) in runs {
                    let anchor = arena[r_start] as usize;
                    for &doc_u32 in &arena[r_start + 1..r_end] {
                        uf.union(anchor, doc_u32 as usize);
                        candidate_checks += 1;
                        verified_merges += 1;
                    }
                }
            }
        }

        (uf, candidate_checks, verified_merges)
    }

    /// Hash a single band of `u32` signature values into a well-mixed 64-bit band hash.
    #[inline(always)]
    pub fn hash_u32_band(slice: &[u32]) -> u64 {
        const MULT_A: u64 = 0x9E37_79B9_7F4A_7C15;
        const MULT_B: u64 = 0xBF58_476D_1CE4_E5B9;
        let mut h = 0x517C_C1B7_2722_0A95u64 ^ (slice.len() as u64);
        for &v in slice {
            h = (h ^ (v as u64)).wrapping_mul(MULT_A);
        }
        h ^= h >> 30;
        h = h.wrapping_mul(MULT_B);
        h ^ (h >> 27)
    }

    /// Parallel verified open-addressed LSH clustering over precomputed cache-hot band hashes.
    ///
    /// Eliminates both `O(n log n)` band sorting and serial verification:
    /// - Each band owns an L2-resident flat open-addressed `(tag: u32, first_doc: u32)` table
    ///   (load factor <= 0.5, zero `HashMap` or per-bucket `Vec` allocations).
    /// - Candidate verification (`similarity_u32` via 16-lane NEON) runs **in parallel** inside
    ///   each band thread, with linear-probe fallback past false-positive anchors (up to
    ///   `MAX_BUCKET_REPS` representatives) so boilerplate and false-positive buckets stay `O(B)`.
    pub fn cluster_flat_u32_open_addr(
        flat_sigs: &[u32],
        doc_band_hashes: &[u64],
        num_permutations: usize,
        num_bands: usize,
        threshold: f64,
        verify_candidates: bool,
    ) -> (UnionFind, usize, usize) {
        if num_permutations == 0 || num_bands == 0 {
            return (UnionFind::new(0), 0, 0);
        }
        let n = flat_sigs.len() / num_permutations;
        if n <= 1 {
            return (UnionFind::new(n), 0, 0);
        }
        debug_assert_eq!(doc_band_hashes.len(), n * num_bands);

        let table_cap = (n * 2).max(16).next_power_of_two();
        let mask = table_cap - 1;

        thread_local! {
            static OA_TABLE_U32: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
        }

        // Compact 4-byte (tag12 | doc20) table for up to 1M docs: 128 KB fits in L1/L2 cache
        // and reuses thread-local memory with zero per-band OS malloc/free page faults!
        const COMPACT_DOC_MASK: u32 = 0x000F_FFFF; // 20-bit doc_idx (up to 1,048,575 docs)
        const COMPACT_EMPTY: u32 = u32::MAX;

        let band_results: Vec<(Vec<(u32, u32)>, usize)> = (0..num_bands)
            .into_par_iter()
            .map(|band| {
                let mut edges: Vec<(u32, u32)> = Vec::new();
                let mut checks = 0usize;

                if n < COMPACT_DOC_MASK as usize {
                    OA_TABLE_U32.with(|cell| {
                        let mut table = cell.borrow_mut();
                        if table.len() < table_cap {
                            table.resize(table_cap, COMPACT_EMPTY);
                        }
                        let tbl = &mut table[..table_cap];
                        tbl.fill(COMPACT_EMPTY);

                        for doc_idx in 0..n {
                            let h = doc_band_hashes[doc_idx * num_bands + band];
                            let tag12 = ((h >> 52) as u32) & 0x0FFF;
                            // Avoid colliding with COMPACT_EMPTY (0xFFFF_FFFF) since doc_idx <= 0x000F_FFFF
                            let packed = (tag12 << 20) | (doc_idx as u32);
                            let mut slot = (h as usize) & mask;
                            let mut same_hash_fails = 0usize;

                            loop {
                                let entry = tbl[slot];
                                if entry == COMPACT_EMPTY {
                                    tbl[slot] = packed;
                                    break;
                                }
                                if (entry >> 20) == tag12 {
                                    let first_doc = entry & COMPACT_DOC_MASK;
                                    if doc_band_hashes[(first_doc as usize) * num_bands + band] == h
                                    {
                                        if !verify_candidates {
                                            edges.push((first_doc, doc_idx as u32));
                                            checks += 1;
                                            break;
                                        }
                                        checks += 1;
                                        let f = first_doc as usize;
                                        let s_first = &flat_sigs
                                            [f * num_permutations..(f + 1) * num_permutations];
                                        let s_doc = &flat_sigs[doc_idx * num_permutations
                                            ..(doc_idx + 1) * num_permutations];
                                        if crate::minhash::MinHasher::similarity_u32(s_first, s_doc)
                                            >= threshold
                                        {
                                            edges.push((first_doc, doc_idx as u32));
                                            break;
                                        }
                                        same_hash_fails += 1;
                                        if same_hash_fails >= MAX_BUCKET_REPS {
                                            break;
                                        }
                                    }
                                }
                                slot = (slot + 1) & mask;
                            }
                        }
                    });
                } else {
                    let mut table = vec![(0u32, u32::MAX); table_cap];
                    for doc_idx in 0..n {
                        let h = doc_band_hashes[doc_idx * num_bands + band];
                        let tag = (h >> 32) as u32;
                        let mut slot = (h as usize) & mask;
                        let mut same_tag_fails = 0usize;

                        loop {
                            let (e_tag, first_doc) = table[slot];
                            if first_doc == u32::MAX {
                                table[slot] = (tag, doc_idx as u32);
                                break;
                            }
                            if e_tag == tag {
                                if !verify_candidates {
                                    edges.push((first_doc, doc_idx as u32));
                                    checks += 1;
                                    break;
                                }
                                checks += 1;
                                let f = first_doc as usize;
                                let s_first =
                                    &flat_sigs[f * num_permutations..(f + 1) * num_permutations];
                                let s_doc = &flat_sigs
                                    [doc_idx * num_permutations..(doc_idx + 1) * num_permutations];
                                if crate::minhash::MinHasher::similarity_u32(s_first, s_doc)
                                    >= threshold
                                {
                                    edges.push((first_doc, doc_idx as u32));
                                    break;
                                }
                                same_tag_fails += 1;
                                if same_tag_fails >= MAX_BUCKET_REPS {
                                    break;
                                }
                            }
                            slot = (slot + 1) & mask;
                        }
                    }
                }

                (edges, checks)
            })
            .collect();

        let mut uf = UnionFind::new(n);
        let mut candidate_checks = 0usize;
        let mut verified_merges = 0usize;
        for (edges, checks) in band_results {
            candidate_checks += checks;
            for (a, b) in edges {
                if uf.union(a as usize, b as usize) {
                    verified_merges += 1;
                }
            }
        }

        (uf, candidate_checks, verified_merges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minhash::MinHasher;

    #[test]
    fn test_lsh_basic_insertion() {
        let mut index = LshIndex::new(4, 32); // 4 bands, 32 rows = 128 permutations

        let hasher = MinHasher::new(128);
        let sig = hasher.signature_from_text("Test document for LSH");

        index.insert(1, &sig);

        assert_eq!(index.num_documents(), 1);
    }

    #[test]
    fn test_lsh_identical_documents() {
        let mut index = LshIndex::new(4, 32);
        let hasher = MinHasher::new(128);

        let text = "The quick brown fox jumps over the lazy dog";
        let sig = hasher.signature_from_text(text);

        index.insert(1, &sig);
        index.insert(2, &sig);

        let candidates: Vec<_> = index.candidates().collect();

        // Identical documents should be candidates
        assert_eq!(candidates.len(), 1);
        assert!(candidates.contains(&(1, 2)));
    }

    #[test]
    fn test_lsh_different_documents() {
        let mut index = LshIndex::new(4, 32);
        let hasher = MinHasher::new(128);

        let sig1 = hasher.signature_from_text("The quick brown fox");
        let sig2 = hasher.signature_from_text("Completely different text about machine learning");

        index.insert(1, &sig1);
        index.insert(2, &sig2);

        let candidates: Vec<_> = index.candidates().collect();

        // Very different documents should likely not be candidates
        // (though there's some probability of false positives)
        assert!(
            candidates.is_empty() || candidates.len() <= 1,
            "Expected few candidates for different documents"
        );
    }

    #[test]
    fn test_lsh_with_threshold() {
        // Test that with_threshold creates appropriate parameters
        let index = LshIndex::with_threshold(128, 0.85);

        assert!(index.num_bands() * index.rows_per_band() <= 128);
        assert!(index.num_bands() > 0);
        assert!(index.rows_per_band() > 0);

        // S-curve threshold (1/b)^(1/r) should closely match 0.85
        let estimated_t = (1.0 / index.num_bands() as f64).powf(1.0 / index.rows_per_band() as f64);
        assert!(
            (estimated_t - 0.85).abs() < 0.01,
            "Expected estimated threshold near 0.85, got {estimated_t} (b={}, r={})",
            index.num_bands(),
            index.rows_per_band()
        );
    }

    #[test]
    fn test_lsh_candidate_deduplication() {
        let mut index = LshIndex::new(4, 32);
        let hasher = MinHasher::new(128);

        // Same text will hash to same buckets in all bands
        let text = "Same document text";
        let sig = hasher.signature_from_text(text);

        index.insert(1, &sig);
        index.insert(2, &sig);
        index.insert(3, &sig);

        let candidates: Vec<_> = index.candidates().collect();

        // Should get unique pairs: (1,2), (1,3), (2,3)
        assert_eq!(candidates.len(), 3);

        // Verify all pairs are present
        let mut sorted_candidates = candidates.clone();
        sorted_candidates.sort();
        assert!(sorted_candidates.contains(&(1, 2)));
        assert!(sorted_candidates.contains(&(1, 3)));
        assert!(sorted_candidates.contains(&(2, 3)));
    }

    #[test]
    fn test_lsh_many_documents() {
        let mut index = LshIndex::with_threshold(128, 0.85);
        let hasher = MinHasher::new(128);

        // Insert many different documents
        for i in 0..100 {
            let text = format!(
                "Document number {i} with unique content about topic {}",
                i % 10
            );
            let sig = hasher.signature_from_text(&text);
            index.insert(i, &sig);
        }

        assert_eq!(index.num_documents(), 100);

        // Candidates should be much fewer than n^2 pairs
        let candidates: Vec<_> = index.candidates().collect();
        let max_pairs = 100 * 99 / 2;
        assert!(
            candidates.len() < max_pairs / 2,
            "LSH should reduce candidate pairs significantly"
        );
    }

    #[test]
    fn test_lsh_clear() {
        let mut index = LshIndex::new(4, 32);
        let hasher = MinHasher::new(128);

        let sig = hasher.signature_from_text("Test document");
        index.insert(1, &sig);

        assert_eq!(index.num_documents(), 1);

        index.clear();

        assert_eq!(index.num_documents(), 0);
    }

    #[test]
    fn test_optimize_params() {
        // Test various thresholds produce valid configurations with tight S-curve fit
        for threshold in [0.5, 0.7, 0.85, 0.9, 0.95] {
            let (b, r) = LshIndex::optimize_params(128, threshold);
            assert!(
                b * r <= 128,
                "b * r ({}) should not exceed num_permutations (128)",
                b * r
            );
            assert!(b > 0);
            assert!(r > 0);
            let estimated_t = (1.0 / b as f64).powf(1.0 / r as f64);
            assert!(
                (estimated_t - threshold).abs() < 0.03,
                "For threshold={threshold}, got b={b}, r={r} (estimated_t={estimated_t})"
            );
        }
    }

    #[test]
    fn test_lsh_pair_ordering() {
        let mut index = LshIndex::new(4, 32);
        let hasher = MinHasher::new(128);

        let text = "Test document for pair ordering";
        let sig = hasher.signature_from_text(text);

        // Insert in reverse order
        index.insert(10, &sig);
        index.insert(5, &sig);

        let candidates: Vec<_> = index.candidates().collect();

        // Pair should be (5, 10) not (10, 5)
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0], (5, 10));
    }

    #[test]
    fn test_hash_band_zero_alloc_matches_reference() {
        let values = [1u64, 42, 0xDEAD_BEEF_CAFE_BABE, u64::MAX, 0, 123456789];
        let reference_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let expected = hash_with_seed(&reference_bytes, 0);
        let actual = hash_band_values(&values);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_lsh_star_linking_boilerplate_cluster() {
        let mut index = LshIndex::with_threshold_and_capacity(128, 0.85, 2000);
        let hasher = MinHasher::new(128);
        let sig = hasher.signature_from_text("Boilerplate cookie policy repeated thousands of times");

        // 2000 identical docs would create ~2,000,000 all-pairs, but only 1,999 star edges!
        let n = 2000usize;
        for i in 0..n {
            index.insert(i as DocId, &sig);
        }

        let star_pairs = index.candidate_star_pairs();
        assert_eq!(star_pairs.len(), n - 1);

        let mut uf = index.cluster_candidates(n);
        let clusters = uf.duplicate_clusters();
        assert_eq!(clusters.len(), 1);
        let members = clusters.values().next().unwrap();
        assert_eq!(members.len(), n);
    }

    #[test]
    fn test_lsh_verified_clustering_survives_false_positive_anchor() {
        // Construct a synthetic bucket where doc 0 collides with docs 1..20 in band 0,
        // even though doc 0 is completely dissimilar to docs 1..20 (which are identical).
        let mut index = LshIndex::new(2, 2);
        let fp_sig = MinHashSignature::new(vec![100, 200, 999, 888]);
        let dup_sig = MinHashSignature::new(vec![100, 200, 111, 222]);

        let mut sigs = Vec::with_capacity(20);
        sigs.push(fp_sig);
        for _ in 1..20 {
            sigs.push(dup_sig.clone());
        }

        for (i, s) in sigs.iter().enumerate() {
            index.insert(i as DocId, s);
        }

        let (mut uf, checks, merges) = index.cluster_with_verifier(sigs.len(), |a, b| {
            MinHasher::similarity(&sigs[a as usize], &sigs[b as usize]) >= 0.85
        });

        let clusters = uf.duplicate_clusters();
        assert_eq!(clusters.len(), 1);
        let members = clusters.values().next().unwrap();
        assert_eq!(members.len(), 19, "Docs 1..20 must cluster despite false-positive anchor 0");
        assert!(!members.contains(&0));
        // O(B) checks, not O(B^2)
        assert!(checks <= 40, "Expected O(B) checks, got {checks}");
        assert_eq!(merges, 18);
    }

    #[test]
    fn test_cluster_signatures_radix_parity_small_and_large() {
        let hasher = MinHasher::new(128);
        let threshold = 0.85;

        // Test both small (direct sort, n < 2048) and large (8-bit MSB radix scatter, n >= 2048)
        for &n in &[64usize, 2500usize] {
            let mut sigs = Vec::with_capacity(n);
            let boilerplate = hasher.signature_from_text(
                "Cookie notice privacy policy terms of service copyright all rights reserved",
            );
            let dup_a = hasher.signature_from_text(
                "Machine learning models benefit significantly from large scale training data deduplication",
            );
            let dup_b = hasher.signature_from_text(
                "Machine learning models benefit significantly from large scale training data deduplication today",
            );

            for i in 0..n {
                if i < 20 {
                    sigs.push(boilerplate.clone());
                } else if i == 20 || i == 21 {
                    sigs.push(dup_a.clone());
                } else if i == 22 {
                    sigs.push(dup_b.clone());
                } else {
                    let unique = format!(
                        "Unique document identifier {i} discussing topic alpha_{} beta_{} gamma_{}",
                        i * 7,
                        i * 13,
                        i * 29
                    );
                    sigs.push(hasher.signature_from_text(&unique));
                }
            }

            // Reference HashMap-based LshIndex
            let mut ref_index = LshIndex::with_threshold_and_capacity(128, threshold, n);
            for (i, sig) in sigs.iter().enumerate() {
                ref_index.insert(i as DocId, sig);
            }
            let (mut ref_uf, _, _) = ref_index.cluster_with_verifier(n, |a, b| {
                MinHasher::similarity(&sigs[a as usize], &sigs[b as usize]) >= threshold
            });

            // Radix/sort-grouped LSH clustering
            let (mut radix_uf, _, _) =
                LshIndex::cluster_signatures_radix(&sigs, 128, threshold, true, |a, b| {
                    MinHasher::similarity(&sigs[a], &sigs[b]) >= threshold
                });

            let mut ref_sets: Vec<Vec<usize>> = ref_uf
                .duplicate_clusters()
                .into_values()
                .map(|mut v| {
                    v.sort_unstable();
                    v
                })
                .collect();
            ref_sets.sort();

            let mut radix_sets: Vec<Vec<usize>> = radix_uf
                .duplicate_clusters()
                .into_values()
                .map(|mut v| {
                    v.sort_unstable();
                    v
                })
                .collect();
            radix_sets.sort();

            assert_eq!(
                radix_sets, ref_sets,
                "Radix-grouped LSH clusters must match HashMap LshIndex for n={n}"
            );
            // Boilerplate cluster of 20 docs must be detected
            assert!(
                radix_sets.iter().any(|c| c.len() == 20 && c[0] == 0 && c[19] == 19),
                "Expected 20-doc boilerplate cluster for n={n}"
            );
        }
    }

    #[test]
    fn test_cluster_flat_u32_open_addr_parity_and_fp_anchor() {
        let hasher = MinHasher::new(128);
        let threshold = 0.85;
        let (num_bands, rows_per_band) = LshIndex::optimize_params(128, threshold);
        let n = 500usize;

        let boilerplate =
            "Cookie notice privacy policy terms of service copyright all rights reserved";
        let near_a =
            "Machine learning models benefit significantly from large scale training data deduplication";
        let near_b =
            "Machine learning models benefit significantly from large scale training data deduplication today";

        let mut flat_sigs = vec![0u32; n * 128];
        let mut doc_band_hashes = vec![0u64; n * num_bands];
        let mut sigs_ref = Vec::with_capacity(n);

        for i in 0..n {
            let text_owned;
            let text: &str = if i < 25 {
                boilerplate
            } else if i == 25 || i == 26 {
                near_a
            } else if i == 27 {
                near_b
            } else {
                text_owned = format!("Unique open_addr doc {i} alpha_{} beta_{}", i * 11, i * 17);
                &text_owned
            };
            let sig_slot = &mut flat_sigs[i * 128..(i + 1) * 128];
            hasher.signature_u32_into(text, sig_slot);
            for b in 0..num_bands {
                let s = b * rows_per_band;
                doc_band_hashes[i * num_bands + b] =
                    LshIndex::hash_u32_band(&sig_slot[s..s + rows_per_band]);
            }
            sigs_ref.push(hasher.signature_from_text(text));
        }

        let (mut oa_uf, _, _) = LshIndex::cluster_flat_u32_open_addr(
            &flat_sigs,
            &doc_band_hashes,
            128,
            num_bands,
            threshold,
            true,
        );
        let (mut radix_uf, _, _) =
            LshIndex::cluster_signatures_radix(&sigs_ref, 128, threshold, true, |a, b| {
                MinHasher::similarity(&sigs_ref[a], &sigs_ref[b]) >= threshold
            });

        let mut oa_sets: Vec<Vec<usize>> = oa_uf.duplicate_clusters().into_values().collect();
        oa_sets.sort();
        let mut radix_sets: Vec<Vec<usize>> =
            radix_uf.duplicate_clusters().into_values().collect();
        radix_sets.sort();
        assert_eq!(oa_sets, radix_sets);
        assert!(oa_sets.iter().any(|c| c.len() == 25));

        // Synthetic false-positive anchor test: doc 0 shares band 0 hash with docs 1..20
        // but has 0% similarity on remaining rows; docs 1..20 must still cluster!
        let mut fp_sigs = vec![0u32; 20 * 4];
        let mut fp_bh = vec![0u64; 20 * 2];
        fp_sigs[0..4].copy_from_slice(&[100, 200, 999, 888]);
        for i in 1..20 {
            fp_sigs[i * 4..(i + 1) * 4].copy_from_slice(&[100, 200, 111, 222]);
        }
        for i in 0..20 {
            fp_bh[i * 2] = LshIndex::hash_u32_band(&fp_sigs[i * 4..i * 4 + 2]);
            fp_bh[i * 2 + 1] = LshIndex::hash_u32_band(&fp_sigs[i * 4 + 2..i * 4 + 4]);
        }
        let (mut fp_uf, _, _) =
            LshIndex::cluster_flat_u32_open_addr(&fp_sigs, &fp_bh, 4, 2, 0.85, true);
        let fp_clusters = fp_uf.duplicate_clusters();
        assert_eq!(fp_clusters.len(), 1);
        let members = fp_clusters.values().next().unwrap();
        assert_eq!(members.len(), 19);
        assert!(!members.contains(&0));
    }
}
