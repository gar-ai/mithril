//! Delta encoding for checkpoint compression.
//!
//! During training, consecutive checkpoints are highly similar (~99% identical).
//! XOR encoding converts unchanged bytes to zeros, which compress extremely well.
//!
//! Expected compression ratios:
//! - Without delta: 1.3-1.5x
//! - With delta: 39-70x (after warmup)
//!
//! ## Usage
//!
//! ```rust
//! use mithril_checkpoint::delta::{DeltaCompressor, DeltaEncoder};
//! use mithril_checkpoint::pipeline::CompressionConfig;
//!
//! // Low-level: Use DeltaEncoder for raw XOR encoding
//! let previous = vec![1u8, 2, 3, 4];
//! let current = vec![1u8, 2, 5, 4];  // Byte 2 changed
//! let delta = DeltaEncoder::encode(&current, Some(&previous));
//! assert_eq!(delta, vec![0, 0, 6, 0]);  // XOR result
//!
//! // High-level: Use DeltaCompressor for reference-tracked compression
//! let mut compressor = DeltaCompressor::new(CompressionConfig::default());
//! let data = vec![0u8; 10000];
//! let (compressed, stats) = compressor.compress_checkpoint("step_100", &data).unwrap();
//! ```

use mithril_core::error::MithrilError;
use mithril_core::hashing::hash_with_seed;
use rayon::prelude::*;

/// Hash bytes using xxhash3 with seed 0.
#[inline]
fn hash_bytes(data: &[u8]) -> u64 {
    hash_with_seed(data, 0)
}

/// Threshold for using parallel XOR / structured delta transforms (1 MB).
const PARALLEL_THRESHOLD: usize = 1024 * 1024;

/// Magic header for structured per-plane framed delta/standalone streams (`MDF1`).
pub const STRUCTURED_FRAME_MAGIC: &[u8; 4] = b"MDF1";

/// Magic header for sub-byte bit-packed structured frames (`MDF2`: Rice-Split & FP16 bit-planes).
pub const BITPACK_FRAME_MAGIC: &[u8; 4] = b"MDF2";

/// Structured frame header version (v1: raw/zstd bitmask; v2: per-plane codec tag with rANS).
const STRUCTURED_FRAME_VERSION: u8 = 1;
const STRUCTURED_FRAME_VERSION_V2: u8 = 2;

/// `MDF1` v2 per-plane codec tags.
const PLANE_CODEC_RAW: u8 = 0;
const PLANE_CODEC_ZSTD: u8 = 1;
const PLANE_CODEC_RANS: u8 = 2;

/// `MDF2` v2 version (chunk-parallel Exponent-Conditioned Rice-Split + 4-way rANS).
const MDF2_VERSION_EXP_RICE: u8 = 2;

/// `MDF2` mode tag: standalone FP16 true bit-plane split (`5-bit exp` + `11-bit packed sign+mant`).
const MDF2_MODE_FP16_STANDALONE: u8 = 0;

/// `MDF2` v1 mode tag: 1-step `FloatOrderedZigZag` with fixed-k Rice-Split bit-packing.
#[allow(dead_code)]
const MDF2_MODE_RICE_1STEP: u8 = 1;

/// `MDF2` v1 mode tag: 2-step ULPack damped trajectory (`alpha = 0.5`) with fixed-k Rice-Split.
const MDF2_MODE_RICE_TRAJ_HALF: u8 = 2;

/// `MDF2` v1 mode tag: 2-step ULPack linear trajectory (`alpha = 1.0`) with fixed-k Rice-Split.
const MDF2_MODE_RICE_TRAJ_FULL: u8 = 3;

/// `MDF2` v2 mode tag: 1-step Exponent-Conditioned Variable-k Rice-Split + 4-way rANS.
const MDF2_MODE_EXP_RICE_1STEP: u8 = 4;

/// `MDF2` v2 mode tag: 2-step damped trajectory (`alpha = 0.5`) Exponent-Conditioned Rice + rANS.
const MDF2_MODE_EXP_RICE_TRAJ_HALF: u8 = 5;

/// `MDF2` v2 mode tag: 2-step linear trajectory (`alpha = 1.0`) Exponent-Conditioned Rice + rANS.
const MDF2_MODE_EXP_RICE_TRAJ_FULL: u8 = 6;

/// `MDF2` v2 mode tag: 2-step optimal `alpha/8` trajectory (`flags & 0x0F = alpha_num`).
const MDF2_MODE_EXP_RICE_TRAJ_ALPHA: u8 = 7;

/// `MDF2` v2 frame flag (bit 7): dual-context quotient rANS (`ctx = k_table[exp] >> 7`).
const MDF2_FLAG_DUAL_CTX: u8 = 0x80;

/// `MDF2` chunk flag: quotient/exponent stream is 4-way rANS compressed.
const MDF2_CHUNK_FLAG_Q_RANS: u32 = 0x8000_0000;

/// `MDF2` chunk flag: overflow table is zstd compressed.
const MDF2_CHUNK_FLAG_OVF_ZSTD: u32 = 0x8000_0000;

/// `MDF2` v1 flag: quotient/exponent plane is striped-zstd compressed.
const MDF2_FLAG_Q_COMPRESSED: u8 = 0x01;

/// `MDF2` v1 flag: overflow table is zstd compressed.
const MDF2_FLAG_OVF_COMPRESSED: u8 = 0x02;

/// Frame mode tag: raw bytewise XOR planes.
const FRAME_MODE_XOR: u8 = 0;

/// Frame mode tag: order-preserving IEEE-754 integer diff + ZigZag planes (ULPack-style).
const FRAME_MODE_ORDERED_ZIGZAG: u8 = 1;

/// Frame mode tag: standalone ZipNN-style exponent-aligned bit-rotated planes.
const FRAME_MODE_STANDALONE_ALIGNED: u8 = 2;

/// Frame mode tag: 2-step ULPack momentum trajectory predictor (damped `alpha = 0.5`).
const FRAME_MODE_TRAJECTORY_HALF: u8 = 3;

/// Frame mode tag: 2-step ULPack momentum trajectory predictor (full linear `alpha = 1.0`).
const FRAME_MODE_TRAJECTORY_FULL: u8 = 4;

/// Default Shannon entropy threshold (bits/byte, max 8.0) above which a byte plane
/// bypasses zstd compression and is stored raw.
pub const DEFAULT_ENTROPY_BYPASS_THRESHOLD: f64 = 7.75;

/// Delta encoding strategy between consecutive checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeltaEncoding {
    /// Raw bytewise XOR (optimal for sparse bit-exact checkpoints where ~99%+ bytes are identical).
    #[default]
    Xor,
    /// Order-preserving IEEE-754 integer mapping + wrapping ULP difference + ZigZag encoding
    /// (ULPack-style, arXiv:2610.14184). Optimal for dense floating-point training updates
    /// (AdamW/SGD) where weights nudge across power-of-2 boundaries or zero.
    FloatOrderedZigZag,
}

/// Check whether `data` starts with a structured Mithril frame magic header (`MDF1` or `MDF2`).
#[inline]
#[must_use]
pub fn is_structured_frame(data: &[u8]) -> bool {
    (data.len() >= 12 && &data[0..4] == STRUCTURED_FRAME_MAGIC)
        || (data.len() >= 16 && &data[0..4] == BITPACK_FRAME_MAGIC)
}

// =============================================================================
// Order-preserving IEEE-754 integer bijections & ZigZag coding
// =============================================================================

/// Map IEEE-754 16-bit float bit pattern (BF16/FP16) to a total-order-preserving `u16`.
///
/// Positive floats (including `+0.0`) map monotonically to `0x8000..=0xFFFF`;
/// negative floats (including `-0.0`) map monotonically to `0x0000..=0x7FFF`.
/// Exact bijection over all `2^16` bit patterns (including subnormals, infinities, and NaN payloads).
#[inline(always)]
pub fn float_to_ordered_u16(bits: u16) -> u16 {
    let mask = (((bits as i16) >> 15) as u16) | 0x8000;
    bits ^ mask
}

/// Inverse of [`float_to_ordered_u16`].
#[inline(always)]
pub fn ordered_to_float_u16(ord: u16) -> u16 {
    let mask = (!(((ord as i16) >> 15) as u16)) | 0x8000;
    ord ^ mask
}

/// Map IEEE-754 32-bit float bit pattern (FP32) to a total-order-preserving `u32`.
///
/// Exact bijection over all `2^32` bit patterns.
#[inline(always)]
pub fn float_to_ordered_u32(bits: u32) -> u32 {
    let mask = (((bits as i32) >> 31) as u32) | 0x8000_0000;
    bits ^ mask
}

/// Inverse of [`float_to_ordered_u32`].
#[inline(always)]
pub fn ordered_to_float_u32(ord: u32) -> u32 {
    let mask = (!(((ord as i32) >> 31) as u32)) | 0x8000_0000;
    ord ^ mask
}

/// Map IEEE-754 64-bit float bit pattern (FP64) to a total-order-preserving `u64`.
#[inline(always)]
pub fn float_to_ordered_u64(bits: u64) -> u64 {
    let mask = (((bits as i64) >> 63) as u64) | 0x8000_0000_0000_0000;
    bits ^ mask
}

/// Inverse of [`float_to_ordered_u64`].
#[inline(always)]
pub fn ordered_to_float_u64(ord: u64) -> u64 {
    let mask = (!(((ord as i64) >> 63) as u64)) | 0x8000_0000_0000_0000;
    ord ^ mask
}

/// ZigZag-encode a signed 16-bit delta (`0 -> 0, -1 -> 1, +1 -> 2, -2 -> 3, ...`).
#[inline(always)]
pub fn zigzag_encode_i16(d: i16) -> u16 {
    ((d << 1) ^ (d >> 15)) as u16
}

/// Inverse of [`zigzag_encode_i16`].
#[inline(always)]
pub fn zigzag_decode_u16(z: u16) -> i16 {
    ((z >> 1) as i16) ^ (-((z & 1) as i16))
}

/// ZigZag-encode a signed 32-bit delta.
#[inline(always)]
pub fn zigzag_encode_i32(d: i32) -> u32 {
    ((d << 1) ^ (d >> 31)) as u32
}

/// Inverse of [`zigzag_encode_i32`].
#[inline(always)]
pub fn zigzag_decode_u32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ (-((z & 1) as i32))
}

/// ZigZag-encode a signed 64-bit delta.
#[inline(always)]
pub fn zigzag_encode_i64(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

/// Inverse of [`zigzag_encode_i64`].
#[inline(always)]
pub fn zigzag_decode_u64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ (-((z & 1) as i64))
}

/// Fast sampled statistics of a byte plane for entropy-bypass and codec selection.
#[derive(Debug, Clone, Copy)]
struct PlaneStats {
    /// Estimated Shannon entropy in bits/byte (`0.0..=8.0`).
    entropy: f64,
    /// Fraction of sampled adjacent byte pairs that are equal (`0.0..=1.0`).
    run_rate: f64,
}

/// Estimate Shannon entropy and adjacent-byte run rate in a single `< 5 µs` strided pass.
fn analyze_plane(plane: &[u8]) -> PlaneStats {
    const MAX_SAMPLES: usize = 4096;
    if plane.is_empty() {
        return PlaneStats {
            entropy: 0.0,
            run_rate: 1.0,
        };
    }

    let mut counts = [0u32; 256];
    let stride = (plane.len() / MAX_SAMPLES).max(1);
    let mut total = 0u32;
    let mut equal_adj = 0u32;
    let mut adj_total = 0u32;
    let mut idx = 0usize;
    let last = plane.len() - 1;
    while idx < plane.len() {
        let b = plane[idx];
        counts[b as usize] += 1;
        total += 1;
        if idx < last {
            adj_total += 1;
            if b == plane[idx + 1] {
                equal_adj += 1;
            }
        }
        idx += stride;
    }

    let inv_total = 1.0 / (total as f64);
    let mut entropy = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) * inv_total;
            entropy -= p * p.log2();
        }
    }
    let run_rate = if adj_total > 0 {
        equal_adj as f64 / adj_total as f64
    } else {
        0.0
    };

    PlaneStats { entropy, run_rate }
}

/// Estimate the Shannon entropy (in bits per byte, `0.0..=8.0`) of a byte plane
/// via fast stride sampling (at most 4,096 samples, taking < 5 microseconds).
#[must_use]
pub fn estimate_plane_entropy(plane: &[u8]) -> f64 {
    analyze_plane(plane).entropy
}

/// Delta encoder using XOR encoding.
///
/// # Example
///
/// ```
/// use mithril_checkpoint::delta::DeltaEncoder;
///
/// let previous = vec![1, 2, 3, 4];
/// let current = vec![1, 2, 5, 4];  // Only byte 2 changed
///
/// let delta = DeltaEncoder::encode(&current, Some(&previous));
/// assert_eq!(delta, vec![0, 0, 6, 0]);  // XOR: unchanged bytes become 0
///
/// let recovered = DeltaEncoder::decode(&delta, &previous);
/// assert_eq!(recovered, current);
/// ```
pub struct DeltaEncoder;

impl DeltaEncoder {
    /// XOR encode current data against previous checkpoint.
    ///
    /// If `previous` is None, returns a copy of the current data.
    /// If `previous` is Some, returns XOR of current with previous.
    ///
    /// # Panics
    ///
    /// Panics if `current` and `previous` have different lengths.
    pub fn encode(current: &[u8], previous: Option<&[u8]>) -> Vec<u8> {
        match previous {
            Some(prev) => {
                assert_eq!(
                    current.len(),
                    prev.len(),
                    "Checkpoint sizes must match for delta encoding: current={}, previous={}",
                    current.len(),
                    prev.len()
                );

                if current.len() >= PARALLEL_THRESHOLD {
                    Self::encode_parallel(current, prev)
                } else {
                    Self::encode_sequential(current, prev)
                }
            }
            None => current.to_vec(),
        }
    }

    /// XOR decode delta back to full checkpoint.
    ///
    /// # Panics
    ///
    /// Panics if `delta` and `previous` have different lengths.
    pub fn decode(delta: &[u8], previous: &[u8]) -> Vec<u8> {
        assert_eq!(
            delta.len(),
            previous.len(),
            "Delta and previous sizes must match: delta={}, previous={}",
            delta.len(),
            previous.len()
        );

        if delta.len() >= PARALLEL_THRESHOLD {
            Self::decode_parallel(delta, previous)
        } else {
            Self::decode_sequential(delta, previous)
        }
    }

    /// Sequential XOR encoding.
    #[inline]
    fn encode_sequential(current: &[u8], previous: &[u8]) -> Vec<u8> {
        current
            .iter()
            .zip(previous.iter())
            .map(|(&c, &p)| c ^ p)
            .collect()
    }

    /// Sequential XOR decoding.
    #[inline]
    fn decode_sequential(delta: &[u8], previous: &[u8]) -> Vec<u8> {
        delta
            .iter()
            .zip(previous.iter())
            .map(|(&d, &p)| d ^ p)
            .collect()
    }

    /// Parallel XOR encoding using rayon with chunked processing.
    ///
    /// Uses pre-allocated output buffer with parallel chunk processing
    /// for better cache locality and reduced synchronization overhead.
    fn encode_parallel(current: &[u8], previous: &[u8]) -> Vec<u8> {
        const CHUNK_SIZE: usize = 64 * 1024; // 64KB chunks for cache efficiency

        let mut delta = vec![0u8; current.len()];

        delta
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let offset = chunk_idx * CHUNK_SIZE;
                for (i, byte) in chunk.iter_mut().enumerate() {
                    *byte = current[offset + i] ^ previous[offset + i];
                }
            });

        delta
    }

    /// Parallel XOR decoding using rayon with chunked processing.
    fn decode_parallel(delta: &[u8], previous: &[u8]) -> Vec<u8> {
        const CHUNK_SIZE: usize = 64 * 1024; // 64KB chunks for cache efficiency

        let mut output = vec![0u8; delta.len()];

        output
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let offset = chunk_idx * CHUNK_SIZE;
                for (i, byte) in chunk.iter_mut().enumerate() {
                    *byte = delta[offset + i] ^ previous[offset + i];
                }
            });

        output
    }

    /// Compute the sparsity of a delta (fraction of zero bytes).
    ///
    /// Higher sparsity means better compression. A sparsity of 0.99 means
    /// only 1% of bytes changed between checkpoints.
    pub fn sparsity(delta: &[u8]) -> f64 {
        if delta.is_empty() {
            return 1.0;
        }

        let zeros = if delta.len() >= PARALLEL_THRESHOLD {
            delta.par_iter().filter(|&&b| b == 0).count()
        } else {
            delta.iter().filter(|&&b| b == 0).count()
        };

        zeros as f64 / delta.len() as f64
    }

    /// Encode a dtype-aware delta using the requested [`DeltaEncoding`].
    ///
    /// For [`DeltaEncoding::FloatOrderedZigZag`] on `BFloat16`, `Float16`, `Float32`, or `Float64`,
    /// computes `zigzag(float_to_ordered(curr) - float_to_ordered(prev))` per element.
    /// Falls back to XOR for non-floating-point dtypes or unaligned buffers.
    pub fn encode_typed(
        current: &[u8],
        previous: Option<&[u8]>,
        dtype: DType,
        encoding: DeltaEncoding,
    ) -> Vec<u8> {
        let Some(prev) = previous else {
            return current.to_vec();
        };
        assert_eq!(
            current.len(),
            prev.len(),
            "Checkpoint sizes must match for delta encoding: current={}, previous={}",
            current.len(),
            prev.len()
        );

        if encoding == DeltaEncoding::Xor {
            return Self::encode(current, Some(prev));
        }

        match dtype {
            DType::BFloat16 | DType::Float16 if current.len() % 2 == 0 => {
                encode_ordered_zigzag_u16(current, prev)
            }
            DType::Float32 if current.len() % 4 == 0 => encode_ordered_zigzag_u32(current, prev),
            DType::Float64 if current.len() % 8 == 0 => encode_ordered_zigzag_u64(current, prev),
            _ => Self::encode(current, Some(prev)),
        }
    }

    /// Decode a dtype-aware delta produced by [`encode_typed`](Self::encode_typed).
    pub fn decode_typed(
        delta: &[u8],
        previous: &[u8],
        dtype: DType,
        encoding: DeltaEncoding,
    ) -> Vec<u8> {
        assert_eq!(
            delta.len(),
            previous.len(),
            "Delta and previous sizes must match: delta={}, previous={}",
            delta.len(),
            previous.len()
        );

        if encoding == DeltaEncoding::Xor {
            return Self::decode(delta, previous);
        }

        match dtype {
            DType::BFloat16 | DType::Float16 if delta.len() % 2 == 0 => {
                decode_ordered_zigzag_u16(delta, previous)
            }
            DType::Float32 if delta.len() % 4 == 0 => decode_ordered_zigzag_u32(delta, previous),
            DType::Float64 if delta.len() % 8 == 0 => decode_ordered_zigzag_u64(delta, previous),
            _ => Self::decode(delta, previous),
        }
    }
}

fn encode_ordered_zigzag_u16(current: &[u8], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; current.len()];
    let encode_chunk = |out_c: &mut [u8], cur_c: &[u8], prev_c: &[u8]| {
        for ((o, c), p) in out_c
            .chunks_exact_mut(2)
            .zip(cur_c.chunks_exact(2))
            .zip(prev_c.chunks_exact(2))
        {
            let oc = float_to_ordered_u16(u16::from_le_bytes([c[0], c[1]]));
            let op = float_to_ordered_u16(u16::from_le_bytes([p[0], p[1]]));
            let zz = zigzag_encode_i16(oc.wrapping_sub(op) as i16);
            let bytes = zz.to_le_bytes();
            o[0] = bytes[0];
            o[1] = bytes[1];
        }
    };

    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(idx, out_c)| {
                let off = idx * CHUNK;
                encode_chunk(
                    out_c,
                    &current[off..off + out_c.len()],
                    &previous[off..off + out_c.len()],
                );
            });
    } else {
        encode_chunk(&mut out, current, previous);
    }
    out
}

fn decode_ordered_zigzag_u16(delta: &[u8], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; delta.len()];
    let decode_chunk = |out_c: &mut [u8], del_c: &[u8], prev_c: &[u8]| {
        for ((o, d), p) in out_c
            .chunks_exact_mut(2)
            .zip(del_c.chunks_exact(2))
            .zip(prev_c.chunks_exact(2))
        {
            let zz = u16::from_le_bytes([d[0], d[1]]);
            let diff = zigzag_decode_u16(zz) as u16;
            let op = float_to_ordered_u16(u16::from_le_bytes([p[0], p[1]]));
            let restored = ordered_to_float_u16(op.wrapping_add(diff));
            let bytes = restored.to_le_bytes();
            o[0] = bytes[0];
            o[1] = bytes[1];
        }
    };

    if delta.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(idx, out_c)| {
                let off = idx * CHUNK;
                decode_chunk(
                    out_c,
                    &delta[off..off + out_c.len()],
                    &previous[off..off + out_c.len()],
                );
            });
    } else {
        decode_chunk(&mut out, delta, previous);
    }
    out
}

fn encode_ordered_zigzag_u32(current: &[u8], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; current.len()];
    let encode_chunk = |out_c: &mut [u8], cur_c: &[u8], prev_c: &[u8]| {
        for ((o, c), p) in out_c
            .chunks_exact_mut(4)
            .zip(cur_c.chunks_exact(4))
            .zip(prev_c.chunks_exact(4))
        {
            let oc = float_to_ordered_u32(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            let op = float_to_ordered_u32(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
            let zz = zigzag_encode_i32(oc.wrapping_sub(op) as i32);
            o.copy_from_slice(&zz.to_le_bytes());
        }
    };

    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(idx, out_c)| {
                let off = idx * CHUNK;
                encode_chunk(
                    out_c,
                    &current[off..off + out_c.len()],
                    &previous[off..off + out_c.len()],
                );
            });
    } else {
        encode_chunk(&mut out, current, previous);
    }
    out
}

fn decode_ordered_zigzag_u32(delta: &[u8], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; delta.len()];
    let decode_chunk = |out_c: &mut [u8], del_c: &[u8], prev_c: &[u8]| {
        for ((o, d), p) in out_c
            .chunks_exact_mut(4)
            .zip(del_c.chunks_exact(4))
            .zip(prev_c.chunks_exact(4))
        {
            let zz = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
            let diff = zigzag_decode_u32(zz) as u32;
            let op = float_to_ordered_u32(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
            let restored = ordered_to_float_u32(op.wrapping_add(diff));
            o.copy_from_slice(&restored.to_le_bytes());
        }
    };

    if delta.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(idx, out_c)| {
                let off = idx * CHUNK;
                decode_chunk(
                    out_c,
                    &delta[off..off + out_c.len()],
                    &previous[off..off + out_c.len()],
                );
            });
    } else {
        decode_chunk(&mut out, delta, previous);
    }
    out
}

fn encode_ordered_zigzag_u64(current: &[u8], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; current.len()];
    let encode_chunk = |out_c: &mut [u8], cur_c: &[u8], prev_c: &[u8]| {
        for ((o, c), p) in out_c
            .chunks_exact_mut(8)
            .zip(cur_c.chunks_exact(8))
            .zip(prev_c.chunks_exact(8))
        {
            let oc = float_to_ordered_u64(u64::from_le_bytes(c.try_into().unwrap()));
            let op = float_to_ordered_u64(u64::from_le_bytes(p.try_into().unwrap()));
            let zz = zigzag_encode_i64(oc.wrapping_sub(op) as i64);
            o.copy_from_slice(&zz.to_le_bytes());
        }
    };

    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(idx, out_c)| {
                let off = idx * CHUNK;
                encode_chunk(
                    out_c,
                    &current[off..off + out_c.len()],
                    &previous[off..off + out_c.len()],
                );
            });
    } else {
        encode_chunk(&mut out, current, previous);
    }
    out
}

fn decode_ordered_zigzag_u64(delta: &[u8], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; delta.len()];
    let decode_chunk = |out_c: &mut [u8], del_c: &[u8], prev_c: &[u8]| {
        for ((o, d), p) in out_c
            .chunks_exact_mut(8)
            .zip(del_c.chunks_exact(8))
            .zip(prev_c.chunks_exact(8))
        {
            let zz = u64::from_le_bytes(d.try_into().unwrap());
            let diff = zigzag_decode_u64(zz) as u64;
            let op = float_to_ordered_u64(u64::from_le_bytes(p.try_into().unwrap()));
            let restored = ordered_to_float_u64(op.wrapping_add(diff));
            o.copy_from_slice(&restored.to_le_bytes());
        }
    };

    if delta.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(idx, out_c)| {
                let off = idx * CHUNK;
                decode_chunk(
                    out_c,
                    &delta[off..off + out_c.len()],
                    &previous[off..off + out_c.len()],
                );
            });
    } else {
        decode_chunk(&mut out, delta, previous);
    }
    out
}

// =============================================================================
// Fused Single-Pass Delta + Byte-Plane Split + Parallel Per-Plane Entropy Bypass
// =============================================================================

/// Stripe size for parallel per-plane zstd compression/decompression (1 MB).
const PLANE_STRIPE_SIZE: usize = 1024 * 1024;

/// Stripe size for parallel per-plane 4-way rANS compression/decompression (256 KB).
const RANS_STRIPE_SIZE: usize = 256 * 1024;

/// Encoded representation of a single byte plane inside an `MDF1` frame.
enum EncodedPlane {
    /// Stored uncompressed (bypassed due to high entropy or non-shrinking output).
    Raw(Vec<u8>),
    /// Compressed as one or more independent `PLANE_STRIPE_SIZE` zstd blocks.
    StripedZstd(Vec<Vec<u8>>),
    /// Compressed as one or more independent `RANS_STRIPE_SIZE` 4-way rANS blocks.
    StripedRans(Vec<Vec<u8>>),
}

/// Compress tensor bytes into a self-describing `MDF1` per-plane frame using fused
/// single-pass delta/exponent-alignment + byte-plane splitting + parallel striped per-plane
/// zstd with optional Shannon-entropy mantissa bypass.
///
/// - When `previous` is `Some`: computes either `FloatOrderedZigZag` or `Xor` delta and
///   separates byte planes in a single parallel pass.
/// - When `previous` is `None`: applies ZipNN-style exponent-aligned bit rotation
///   (`rotate_left(1)`) for `BFloat16`/`Float16`/`Float32` and splits into byte planes.
/// - When `entropy_bypass` is `true`, planes whose sampled Shannon entropy exceeds
///   [`DEFAULT_ENTROPY_BYPASS_THRESHOLD`] skip zstd and are stored raw (zero expansion).
/// - Large planes (`> 1 MB`) are compressed in parallel 1 MB stripes via rayon.
pub fn compress_structured_delta(
    current: &[u8],
    previous: Option<&[u8]>,
    dtype: DType,
    encoding: DeltaEncoding,
    zstd_level: i32,
    entropy_bypass: bool,
) -> Result<Vec<u8>> {
    if let Some(prev) = previous {
        assert_eq!(
            current.len(),
            prev.len(),
            "Checkpoint sizes must match for delta encoding: current={}, previous={}",
            current.len(),
            prev.len()
        );
    }

    if current.is_empty() {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(STRUCTURED_FRAME_MAGIC);
        out.push(STRUCTURED_FRAME_VERSION);
        out.push(FRAME_MODE_XOR);
        out.push(0); // 0 planes
        out.push(0); // mask
        out.extend_from_slice(&(PLANE_STRIPE_SIZE as u32).to_le_bytes());
        return Ok(out);
    }

    let (mode_tag, planes): (u8, Vec<Vec<u8>>) = match previous {
        None => {
            // Standalone ZipNN-style exponent-aligned plane split:
            // FP16 uses true 5-bit exponent (4-way rANS) + 11-bit packed sign/mantissa (`MDF2` v2)
            // when mantissas are high-entropy so zero mantissa bits leak into the exponent stream.
            match dtype {
                DType::Float16 if current.len() >= 1024 && current.len() % 2 == 0 => {
                    if let Some(mdf2) = compress_fp16_rans_standalone(current) {
                        return Ok(mdf2);
                    }
                    (
                        FRAME_MODE_STANDALONE_ALIGNED,
                        split_standalone_aligned_u16(current),
                    )
                }
                DType::BFloat16 | DType::Float16 if current.len() % 2 == 0 => (
                    FRAME_MODE_STANDALONE_ALIGNED,
                    split_standalone_aligned_u16(current),
                ),
                DType::Float32 if current.len() % 4 == 0 => (
                    FRAME_MODE_STANDALONE_ALIGNED,
                    split_standalone_aligned_u32(current),
                ),
                _ => (FRAME_MODE_STANDALONE_ALIGNED, vec![current.to_vec()]),
            }
        }
        Some(prev) => match (encoding, dtype) {
            (DeltaEncoding::FloatOrderedZigZag, DType::BFloat16 | DType::Float16)
                if current.len() % 2 == 0 =>
            {
                if entropy_bypass && current.len() >= 4096 {
                    if let Some((k_table, dual_ctx)) =
                        choose_exp_rice_u16(current, prev, None, dtype, 0)
                    {
                        let flags = if dual_ctx { MDF2_FLAG_DUAL_CTX } else { 0 };
                        return compress_exp_rice_u16(
                            current,
                            prev,
                            None,
                            dtype,
                            MDF2_MODE_EXP_RICE_1STEP,
                            flags,
                            &k_table,
                        );
                    }
                }
                (
                    FRAME_MODE_ORDERED_ZIGZAG,
                    fused_ordered_zigzag_planes_u16(current, prev),
                )
            }
            (DeltaEncoding::FloatOrderedZigZag, DType::Float32) if current.len() % 4 == 0 => {
                if entropy_bypass && current.len() >= 4096 {
                    if let Some((k_table, dual_ctx)) =
                        choose_exp_rice_u32(current, prev, None, 0)
                    {
                        let flags = if dual_ctx { MDF2_FLAG_DUAL_CTX } else { 0 };
                        return compress_exp_rice_u32(
                            current,
                            prev,
                            None,
                            MDF2_MODE_EXP_RICE_1STEP,
                            flags,
                            &k_table,
                        );
                    }
                }
                (
                    FRAME_MODE_ORDERED_ZIGZAG,
                    fused_ordered_zigzag_planes_u32(current, prev),
                )
            }
            (DeltaEncoding::FloatOrderedZigZag, DType::Float64) if current.len() % 8 == 0 => (
                FRAME_MODE_ORDERED_ZIGZAG,
                fused_ordered_zigzag_planes_u64(current, prev),
            ),
            (_, DType::BFloat16 | DType::Float16) if current.len() % 2 == 0 => {
                (FRAME_MODE_XOR, fused_xor_planes_u16(current, prev))
            }
            (_, DType::Float32) if current.len() % 4 == 0 => {
                (FRAME_MODE_XOR, fused_xor_planes_u32(current, prev))
            }
            _ => (FRAME_MODE_XOR, vec![DeltaEncoder::encode(current, Some(prev))]),
        },
    };

    encode_mdf1_planes(mode_tag, planes, zstd_level, entropy_bypass)
}

/// Compress a checkpoint using an adaptive 2-step ULPack momentum trajectory predictor
/// (`arXiv:2610.14184`) when two prior steps (`previous = w_{t-1}`, `prev2 = w_{t-2}`) are
/// available.
///
/// Samples up to 4,096 elements in `< 5 µs` to compare mean absolute ULP residuals across:
/// - `alpha = 0.0` (standard 1-step `FloatOrderedZigZag`, zero overhead on uncorrelated updates)
/// - `alpha = 0.5` (damped momentum extrapolation `pred = u_{t-1} + ((u_{t-1} - u_{t-2}) >> 1)`)
/// - `alpha = 1.0` (full linear momentum extrapolation `pred = u_{t-1} + (u_{t-1} - u_{t-2})`)
///
/// Picks the lowest-residual predictor automatically and writes a self-describing `MDF1` frame
/// decoded losslessly by [`decompress_structured_trajectory`].
pub fn compress_structured_trajectory(
    current: &[u8],
    previous: &[u8],
    prev2: Option<&[u8]>,
    dtype: DType,
    zstd_level: i32,
    entropy_bypass: bool,
) -> Result<Vec<u8>> {
    assert_eq!(current.len(), previous.len(), "Checkpoint sizes must match");

    let Some(p2) = prev2.filter(|p2| p2.len() == current.len()) else {
        return compress_structured_delta(
            current,
            Some(previous),
            dtype,
            DeltaEncoding::FloatOrderedZigZag,
            zstd_level,
            entropy_bypass,
        );
    };

    if current.is_empty() {
        return compress_structured_delta(
            current,
            Some(previous),
            dtype,
            DeltaEncoding::FloatOrderedZigZag,
            zstd_level,
            entropy_bypass,
        );
    }

    let (mode_tag, planes): (u8, Vec<Vec<u8>>) = match dtype {
        DType::BFloat16 | DType::Float16 if current.len() % 2 == 0 => {
            let alpha_num = select_trajectory_alpha_u16(current, previous, p2);
            if entropy_bypass && current.len() >= 4096 {
                if let Some((k_table, dual_ctx)) =
                    choose_exp_rice_u16(current, previous, Some(p2), dtype, alpha_num)
                {
                    let dual_bit = if dual_ctx { MDF2_FLAG_DUAL_CTX } else { 0 };
                    let (mdf2_mode, flags) = if alpha_num == 0 {
                        (MDF2_MODE_EXP_RICE_1STEP, dual_bit)
                    } else {
                        (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, alpha_num | dual_bit)
                    };
                    return compress_exp_rice_u16(
                        current, previous, Some(p2), dtype, mdf2_mode, flags, &k_table,
                    );
                }
            }
            match alpha_num {
                0 => (
                    FRAME_MODE_ORDERED_ZIGZAG,
                    fused_ordered_zigzag_planes_u16(current, previous),
                ),
                2 | 4 => (
                    FRAME_MODE_TRAJECTORY_HALF,
                    fused_trajectory_planes_u16(current, previous, p2, false),
                ),
                _ => (
                    FRAME_MODE_TRAJECTORY_FULL,
                    fused_trajectory_planes_u16(current, previous, p2, true),
                ),
            }
        }
        DType::Float32 if current.len() % 4 == 0 => {
            let alpha_num = select_trajectory_alpha_u32(current, previous, p2);
            if entropy_bypass && current.len() >= 4096 {
                if let Some((k_table, dual_ctx)) =
                    choose_exp_rice_u32(current, previous, Some(p2), alpha_num)
                {
                    let dual_bit = if dual_ctx { MDF2_FLAG_DUAL_CTX } else { 0 };
                    let (mdf2_mode, flags) = if alpha_num == 0 {
                        (MDF2_MODE_EXP_RICE_1STEP, dual_bit)
                    } else {
                        (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, alpha_num | dual_bit)
                    };
                    return compress_exp_rice_u32(
                        current, previous, Some(p2), mdf2_mode, flags, &k_table,
                    );
                }
            }
            match alpha_num {
                0 => (
                    FRAME_MODE_ORDERED_ZIGZAG,
                    fused_ordered_zigzag_planes_u32(current, previous),
                ),
                2 | 4 => (
                    FRAME_MODE_TRAJECTORY_HALF,
                    fused_trajectory_planes_u32(current, previous, p2, false),
                ),
                _ => (
                    FRAME_MODE_TRAJECTORY_FULL,
                    fused_trajectory_planes_u32(current, previous, p2, true),
                ),
            }
        }
        _ => {
            return compress_structured_delta(
                current,
                Some(previous),
                dtype,
                DeltaEncoding::FloatOrderedZigZag,
                zstd_level,
                entropy_bypass,
            );
        }
    };

    encode_mdf1_planes(mode_tag, planes, zstd_level, entropy_bypass)
}

/// Helper to pack already-split byte planes into an `MDF1` frame with parallel striped zstd
/// and optional Shannon-entropy bypass.
fn encode_mdf1_planes(
    mode_tag: u8,
    planes: Vec<Vec<u8>>,
    zstd_level: i32,
    entropy_bypass: bool,
) -> Result<Vec<u8>> {
    let num_planes = planes.len();
    debug_assert!(num_planes <= 8);

    let encoded_planes: Result<Vec<EncodedPlane>> = planes
        .into_par_iter()
        .map(|plane| {
            let stats = if plane.len() >= 1024 {
                Some(analyze_plane(&plane))
            } else {
                None
            };

            let should_bypass = entropy_bypass
                && stats.is_some_and(|s| s.entropy > DEFAULT_ENTROPY_BYPASS_THRESHOLD);
            if should_bypass {
                return Ok(EncodedPlane::Raw(plane));
            }

            // For i.i.d. skewed-symbol planes (e.g., BF16/FP32 exponents or dense low-byte deltas)
            // where compression comes purely from symbol frequency skew rather than LZ77 matches,
            // use our 4-way interleaved 12-bit rANS coder (arXiv:2201.02514): achieves exact
            // Shannon entropy (beats zstd Huffman) with zero LZ77 overhead at multi-GiB/s!
            if entropy_bypass
                && plane.len() >= 4096
                && stats.is_some_and(|s| s.entropy > 0.8 && s.run_rate < 0.35)
            {
                let stripes: Vec<Vec<u8>> = plane
                    .par_chunks(RANS_STRIPE_SIZE)
                    .map(crate::rans::compress_stripe)
                    .collect();
                let compressed_bytes: usize =
                    4 + stripes.len() * 4 + stripes.iter().map(Vec::len).sum::<usize>();
                return if compressed_bytes >= plane.len() {
                    Ok(EncodedPlane::Raw(plane))
                } else {
                    Ok(EncodedPlane::StripedRans(stripes))
                };
            }

            let stripes: Result<Vec<Vec<u8>>> = plane
                .par_chunks(PLANE_STRIPE_SIZE)
                .map(|stripe| {
                    zstd::bulk::compress(stripe, zstd_level)
                        .map_err(|e| MithrilError::Compression(e.to_string()))
                })
                .collect();
            let stripes = stripes?;

            let compressed_bytes: usize =
                4 + stripes.len() * 4 + stripes.iter().map(Vec::len).sum::<usize>();
            if compressed_bytes >= plane.len() {
                Ok(EncodedPlane::Raw(plane))
            } else {
                Ok(EncodedPlane::StripedZstd(stripes))
            }
        })
        .collect();

    let encoded_planes = encoded_planes?;

    let uses_v2 = encoded_planes
        .iter()
        .any(|ep| matches!(ep, EncodedPlane::StripedRans(_)));

    let mut compressed_mask = 0u8;
    let mut total_size = if uses_v2 { 12 + num_planes } else { 12 };
    for (i, ep) in encoded_planes.iter().enumerate() {
        match ep {
            EncodedPlane::Raw(raw) => total_size += 4 + raw.len(),
            EncodedPlane::StripedZstd(stripes) => {
                compressed_mask |= 1u8 << i;
                total_size += 4 + stripes.len() * 4 + stripes.iter().map(Vec::len).sum::<usize>();
            }
            EncodedPlane::StripedRans(stripes) => {
                total_size += 4 + stripes.len() * 4 + stripes.iter().map(Vec::len).sum::<usize>();
            }
        }
    }

    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(STRUCTURED_FRAME_MAGIC);
    out.push(if uses_v2 {
        STRUCTURED_FRAME_VERSION_V2
    } else {
        STRUCTURED_FRAME_VERSION
    });
    out.push(mode_tag);
    out.push(num_planes as u8);
    out.push(if uses_v2 { 0 } else { compressed_mask });
    out.extend_from_slice(&(PLANE_STRIPE_SIZE as u32).to_le_bytes());

    if uses_v2 {
        for ep in &encoded_planes {
            out.push(match ep {
                EncodedPlane::Raw(_) => PLANE_CODEC_RAW,
                EncodedPlane::StripedZstd(_) => PLANE_CODEC_ZSTD,
                EncodedPlane::StripedRans(_) => PLANE_CODEC_RANS,
            });
        }
    }

    for ep in &encoded_planes {
        match ep {
            EncodedPlane::Raw(raw) => {
                let len_u32 = u32::try_from(raw.len()).map_err(|_| {
                    MithrilError::Compression("Raw plane payload exceeds u32::MAX".into())
                })?;
                out.extend_from_slice(&len_u32.to_le_bytes());
                out.extend_from_slice(raw);
            }
            EncodedPlane::StripedZstd(stripes) | EncodedPlane::StripedRans(stripes) => {
                let count_u32 = u32::try_from(stripes.len()).map_err(|_| {
                    MithrilError::Compression("Stripe count exceeds u32::MAX".into())
                })?;
                out.extend_from_slice(&count_u32.to_le_bytes());
                for s in stripes {
                    let len_u32 = u32::try_from(s.len()).map_err(|_| {
                        MithrilError::Compression("Stripe payload exceeds u32::MAX".into())
                    })?;
                    out.extend_from_slice(&len_u32.to_le_bytes());
                }
                for s in stripes {
                    out.extend_from_slice(s);
                }
            }
        }
    }

    Ok(out)
}

/// Decompress an `MDF1` structured frame that may use a 2-step trajectory predictor.
pub fn decompress_structured_trajectory(
    framed: &[u8],
    dtype: DType,
    original_size: usize,
    previous: Option<&[u8]>,
    prev2: Option<&[u8]>,
) -> Result<Vec<u8>> {
    decompress_structured_internal(framed, dtype, original_size, previous, prev2)
}

/// Parsed view of a single plane inside an `MDF1` frame prior to decompression.
enum ParsedPlane<'a> {
    Raw(&'a [u8]),
    StripedZstd(Vec<&'a [u8]>),
    StripedRans(Vec<&'a [u8]>),
}

/// Decompress an `MDF1` structured frame back to exact original bytes (100% lossless).
pub fn decompress_structured_delta(
    framed: &[u8],
    dtype: DType,
    original_size: usize,
    previous: Option<&[u8]>,
) -> Result<Vec<u8>> {
    decompress_structured_internal(framed, dtype, original_size, previous, None)
}

fn decompress_structured_internal(
    framed: &[u8],
    dtype: DType,
    original_size: usize,
    previous: Option<&[u8]>,
    prev2: Option<&[u8]>,
) -> Result<Vec<u8>> {
    if framed.len() >= 16 && &framed[0..4] == BITPACK_FRAME_MAGIC {
        return decompress_mdf2_frame(framed, dtype, original_size, previous, prev2);
    }
    if framed.len() < 12 || &framed[0..4] != STRUCTURED_FRAME_MAGIC {
        return Err(MithrilError::Decompression(
            "Invalid MDF1 structured frame magic".into(),
        ));
    }
    let version = framed[4];
    if version != STRUCTURED_FRAME_VERSION && version != STRUCTURED_FRAME_VERSION_V2 {
        return Err(MithrilError::Decompression(format!(
            "Unsupported MDF1 frame version: {version}"
        )));
    }

    let mode_tag = framed[5];
    let num_planes = framed[6] as usize;
    let compressed_mask = framed[7];
    let stripe_size =
        u32::from_le_bytes([framed[8], framed[9], framed[10], framed[11]]) as usize;

    if original_size == 0 && num_planes == 0 {
        return Ok(Vec::new());
    }
    if num_planes == 0 || num_planes > 8 || original_size % num_planes != 0 || stripe_size == 0 {
        return Err(MithrilError::Decompression(format!(
            "Invalid MDF1 header: planes={num_planes}, original_size={original_size}, stripe_size={stripe_size}"
        )));
    }

    let plane_size = original_size / num_planes;
    let mut parsed_planes: Vec<ParsedPlane<'_>> = Vec::with_capacity(num_planes);
    let mut cursor = 12usize;

    let mut plane_codecs = [PLANE_CODEC_RAW; 8];
    if version == STRUCTURED_FRAME_VERSION_V2 {
        if cursor + num_planes > framed.len() {
            return Err(MithrilError::Decompression(
                "Truncated MDF1 v2 plane codec table".into(),
            ));
        }
        plane_codecs[..num_planes].copy_from_slice(&framed[cursor..cursor + num_planes]);
        cursor += num_planes;
    } else {
        for (i, slot) in plane_codecs.iter_mut().enumerate().take(num_planes) {
            *slot = if (compressed_mask & (1u8 << i)) != 0 {
                PLANE_CODEC_ZSTD
            } else {
                PLANE_CODEC_RAW
            };
        }
    }

    for &codec in plane_codecs.iter().take(num_planes) {
        match codec {
            PLANE_CODEC_RAW => {
                if cursor + 4 > framed.len() {
                    return Err(MithrilError::Decompression("Truncated MDF1 raw plane length".into()));
                }
                let len = u32::from_le_bytes([
                    framed[cursor],
                    framed[cursor + 1],
                    framed[cursor + 2],
                    framed[cursor + 3],
                ]) as usize;
                cursor += 4;
                let end = cursor
                    .checked_add(len)
                    .ok_or_else(|| MithrilError::Decompression("MDF1 raw plane offset overflow".into()))?;
                if end > framed.len() || len != plane_size {
                    return Err(MithrilError::Decompression("Invalid MDF1 raw plane payload".into()));
                }
                parsed_planes.push(ParsedPlane::Raw(&framed[cursor..end]));
                cursor = end;
            }
            PLANE_CODEC_ZSTD | PLANE_CODEC_RANS => {
                if cursor + 4 > framed.len() {
                    return Err(MithrilError::Decompression("Truncated MDF1 stripe count".into()));
                }
                let num_stripes = u32::from_le_bytes([
                    framed[cursor],
                    framed[cursor + 1],
                    framed[cursor + 2],
                    framed[cursor + 3],
                ]) as usize;
                cursor += 4;
                let expected_stripe_sz = if codec == PLANE_CODEC_RANS {
                    RANS_STRIPE_SIZE
                } else {
                    stripe_size
                };
                let expected_stripes = plane_size.div_ceil(expected_stripe_sz);
                if num_stripes != expected_stripes {
                    return Err(MithrilError::Decompression(format!(
                        "MDF1 stripe count {num_stripes} != expected {expected_stripes}"
                    )));
                }
                let table_bytes = num_stripes
                    .checked_mul(4)
                    .ok_or_else(|| MithrilError::Decompression("MDF1 stripe table overflow".into()))?;
                if cursor + table_bytes > framed.len() {
                    return Err(MithrilError::Decompression("Truncated MDF1 stripe table".into()));
                }
                let mut stripe_lens = Vec::with_capacity(num_stripes);
                for s in 0..num_stripes {
                    let off = cursor + s * 4;
                    let slen = u32::from_le_bytes([
                        framed[off],
                        framed[off + 1],
                        framed[off + 2],
                        framed[off + 3],
                    ]) as usize;
                    stripe_lens.push(slen);
                }
                cursor += table_bytes;
                let mut slices = Vec::with_capacity(num_stripes);
                for slen in stripe_lens {
                    let end = cursor.checked_add(slen).ok_or_else(|| {
                        MithrilError::Decompression("MDF1 stripe payload overflow".into())
                    })?;
                    if end > framed.len() {
                        return Err(MithrilError::Decompression("Truncated MDF1 stripe payload".into()));
                    }
                    slices.push(&framed[cursor..end]);
                    cursor = end;
                }
                if codec == PLANE_CODEC_RANS {
                    parsed_planes.push(ParsedPlane::StripedRans(slices));
                } else {
                    parsed_planes.push(ParsedPlane::StripedZstd(slices));
                }
            }
            other => {
                return Err(MithrilError::Decompression(format!(
                    "Unknown MDF1 v2 plane codec: {other}"
                )));
            }
        }
    }

    // Decompress zstd/rANS planes and their stripes in parallel; raw planes are borrowed zero-copy!
    let raw_planes: Result<Vec<std::borrow::Cow<'_, [u8]>>> = parsed_planes
        .into_par_iter()
        .map(|pp| match pp {
            ParsedPlane::Raw(slice) => Ok(std::borrow::Cow::Borrowed(slice)),
            ParsedPlane::StripedZstd(stripes) => {
                let mut decoded = vec![0u8; plane_size];
                decoded
                    .par_chunks_mut(stripe_size)
                    .zip(stripes.par_iter())
                    .try_for_each(|(dst, src)| {
                        let written = zstd::bulk::decompress_to_buffer(src, dst)
                            .map_err(|e| MithrilError::Decompression(e.to_string()))?;
                        if written != dst.len() {
                            return Err(MithrilError::Decompression(format!(
                                "Decoded stripe size {written} != expected {}",
                                dst.len()
                            )));
                        }
                        Ok(())
                    })?;
                Ok(std::borrow::Cow::Owned(decoded))
            }
            ParsedPlane::StripedRans(stripes) => {
                let mut decoded = vec![0u8; plane_size];
                decoded
                    .par_chunks_mut(RANS_STRIPE_SIZE)
                    .zip(stripes.par_iter())
                    .try_for_each(|(dst, src)| crate::rans::decompress_stripe_into(src, dst))?;
                Ok(std::borrow::Cow::Owned(decoded))
            }
        })
        .collect();

    let raw_planes = raw_planes?;
    let p_refs: Vec<&[u8]> = raw_planes.iter().map(|c| c.as_ref()).collect();

    match mode_tag {
        FRAME_MODE_STANDALONE_ALIGNED => match (dtype, num_planes) {
            (DType::BFloat16 | DType::Float16, 2) => {
                Ok(merge_standalone_aligned_u16(p_refs[0], p_refs[1]))
            }
            (DType::Float32, 4) => {
                Ok(merge_standalone_aligned_u32(p_refs[0], p_refs[1], p_refs[2], p_refs[3]))
            }
            (_, 1) => Ok(p_refs[0].to_vec()),
            _ => Err(MithrilError::Decompression(
                "Mismatched dtype/planes for MDF1 standalone aligned frame".into(),
            )),
        },
        FRAME_MODE_ORDERED_ZIGZAG => {
            let prev = previous.ok_or_else(|| {
                MithrilError::Decompression(
                    "Reference checkpoint required to decode MDF1 ordered-zigzag delta".into(),
                )
            })?;
            if prev.len() != original_size {
                return Err(MithrilError::Decompression(
                    "Previous checkpoint size mismatch".into(),
                ));
            }
            match (dtype, num_planes) {
                (DType::BFloat16 | DType::Float16, 2) => {
                    Ok(fused_decode_ordered_zigzag_planes_u16(p_refs[0], p_refs[1], prev))
                }
                (DType::Float32, 4) => Ok(fused_decode_ordered_zigzag_planes_u32(
                    p_refs[0], p_refs[1], p_refs[2], p_refs[3], prev,
                )),
                (DType::Float64, 8) => Ok(fused_decode_ordered_zigzag_planes_u64(&p_refs, prev)),
                _ => Err(MithrilError::Decompression(
                    "Mismatched dtype/planes for MDF1 ordered-zigzag frame".into(),
                )),
            }
        }
        FRAME_MODE_TRAJECTORY_HALF | FRAME_MODE_TRAJECTORY_FULL => {
            let full = mode_tag == FRAME_MODE_TRAJECTORY_FULL;
            let prev = previous.ok_or_else(|| {
                MithrilError::Decompression(
                    "Reference checkpoint (t-1) required for MDF1 trajectory frame".into(),
                )
            })?;
            let p2 = prev2.ok_or_else(|| {
                MithrilError::Decompression(
                    "Second reference checkpoint (t-2) required for MDF1 trajectory frame".into(),
                )
            })?;
            if prev.len() != original_size || p2.len() != original_size {
                return Err(MithrilError::Decompression(
                    "Trajectory reference checkpoint size mismatch".into(),
                ));
            }
            match (dtype, num_planes) {
                (DType::BFloat16 | DType::Float16, 2) => Ok(fused_decode_trajectory_planes_u16(
                    p_refs[0], p_refs[1], prev, p2, full,
                )),
                (DType::Float32, 4) => Ok(fused_decode_trajectory_planes_u32(
                    p_refs[0], p_refs[1], p_refs[2], p_refs[3], prev, p2, full,
                )),
                _ => Err(MithrilError::Decompression(
                    "Mismatched dtype/planes for MDF1 trajectory frame".into(),
                )),
            }
        }
        FRAME_MODE_XOR => {
            let prev = previous.ok_or_else(|| {
                MithrilError::Decompression(
                    "Reference checkpoint required to decode MDF1 XOR delta".into(),
                )
            })?;
            if prev.len() != original_size {
                return Err(MithrilError::Decompression(
                    "Previous checkpoint size mismatch".into(),
                ));
            }
            match num_planes {
                1 => Ok(DeltaEncoder::decode(p_refs[0], prev)),
                2 => Ok(fused_decode_xor_planes_u16(p_refs[0], p_refs[1], prev)),
                4 => Ok(fused_decode_xor_planes_u32(
                    p_refs[0], p_refs[1], p_refs[2], p_refs[3], prev,
                )),
                _ => Err(MithrilError::Decompression(
                    "Unsupported plane count for MDF1 XOR frame".into(),
                )),
            }
        }
        _ => Err(MithrilError::Decompression(format!(
            "Unknown MDF1 frame mode: {mode_tag}"
        ))),
    }
}

// --- Fused plane split / merge kernels ---

fn split_standalone_aligned_u16(data: &[u8]) -> Vec<Vec<u8>> {
    let n = data.len() / 2;
    let mut p_exp = vec![0u8; n];
    let mut p_mant = vec![0u8; n];
    if data.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 32 * 1024;
        p_exp
            .par_chunks_mut(CHUNK)
            .zip(p_mant.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (pe, pm))| {
                let off = idx * CHUNK * 2;
                let src = &data[off..off + pe.len() * 2];
                for (i, pair) in src.chunks_exact(2).enumerate() {
                    let b = u16::from_le_bytes([pair[0], pair[1]])
                        .rotate_left(1)
                        .to_le_bytes();
                    pe[i] = b[1];
                    pm[i] = b[0];
                }
            });
    } else {
        for (i, pair) in data.chunks_exact(2).enumerate() {
            let b = u16::from_le_bytes([pair[0], pair[1]])
                .rotate_left(1)
                .to_le_bytes();
            p_exp[i] = b[1];
            p_mant[i] = b[0];
        }
    }
    vec![p_exp, p_mant]
}

fn merge_standalone_aligned_u16(p_exp: &[u8], p_mant: &[u8]) -> Vec<u8> {
    let total = p_exp.len() * 2;
    let mut out = vec![0u8; total];
    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let elem_off = idx * (CHUNK / 2);
            let cnt = dst.len() / 2;
            let pe = &p_exp[elem_off..elem_off + cnt];
            let pm = &p_mant[elem_off..elem_off + cnt];
            for (i, pair) in dst.chunks_exact_mut(2).enumerate() {
                let b = u16::from_le_bytes([pm[i], pe[i]])
                    .rotate_right(1)
                    .to_le_bytes();
                pair[0] = b[0];
                pair[1] = b[1];
            }
        });
    } else {
        for (i, pair) in out.chunks_exact_mut(2).enumerate() {
            let b = u16::from_le_bytes([p_mant[i], p_exp[i]])
                .rotate_right(1)
                .to_le_bytes();
            pair[0] = b[0];
            pair[1] = b[1];
        }
    }
    out
}

fn split_standalone_aligned_u32(data: &[u8]) -> Vec<Vec<u8>> {
    let n = data.len() / 4;
    let mut p3 = vec![0u8; n]; // pure exponent
    let mut p2 = vec![0u8; n];
    let mut p1 = vec![0u8; n];
    let mut p0 = vec![0u8; n]; // lowest mantissa + sign
    if data.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 16 * 1024;
        p3.par_chunks_mut(CHUNK)
            .zip(p2.par_chunks_mut(CHUNK))
            .zip(p1.par_chunks_mut(CHUNK))
            .zip(p0.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (((c3, c2), c1), c0))| {
                let off = idx * CHUNK * 4;
                let src = &data[off..off + c3.len() * 4];
                for (i, q) in src.chunks_exact(4).enumerate() {
                    let b = u32::from_le_bytes([q[0], q[1], q[2], q[3]])
                        .rotate_left(1)
                        .to_le_bytes();
                    c3[i] = b[3];
                    c2[i] = b[2];
                    c1[i] = b[1];
                    c0[i] = b[0];
                }
            });
    } else {
        for (i, q) in data.chunks_exact(4).enumerate() {
            let b = u32::from_le_bytes([q[0], q[1], q[2], q[3]])
                .rotate_left(1)
                .to_le_bytes();
            p3[i] = b[3];
            p2[i] = b[2];
            p1[i] = b[1];
            p0[i] = b[0];
        }
    }
    vec![p3, p2, p1, p0]
}

fn merge_standalone_aligned_u32(p3: &[u8], p2: &[u8], p1: &[u8], p0: &[u8]) -> Vec<u8> {
    let total = p3.len() * 4;
    let mut out = vec![0u8; total];
    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let elem_off = idx * (CHUNK / 4);
            let cnt = dst.len() / 4;
            let c3 = &p3[elem_off..elem_off + cnt];
            let c2 = &p2[elem_off..elem_off + cnt];
            let c1 = &p1[elem_off..elem_off + cnt];
            let c0 = &p0[elem_off..elem_off + cnt];
            for (i, q) in dst.chunks_exact_mut(4).enumerate() {
                let b = u32::from_le_bytes([c0[i], c1[i], c2[i], c3[i]])
                    .rotate_right(1)
                    .to_le_bytes();
                q.copy_from_slice(&b);
            }
        });
    } else {
        for (i, q) in out.chunks_exact_mut(4).enumerate() {
            let b = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]])
                .rotate_right(1)
                .to_le_bytes();
            q.copy_from_slice(&b);
        }
    }
    out
}

fn fused_ordered_zigzag_planes_u16(current: &[u8], previous: &[u8]) -> Vec<Vec<u8>> {
    let n = current.len() / 2;
    let mut p_hi = vec![0u8; n]; // MSB of ZigZag ULP delta (near-100% zero!)
    let mut p_lo = vec![0u8; n]; // LSB of ZigZag ULP delta
    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 32 * 1024;
        p_hi.par_chunks_mut(CHUNK)
            .zip(p_lo.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (hi, lo))| {
                let off = idx * CHUNK * 2;
                let cur_s = &current[off..off + hi.len() * 2];
                let prev_s = &previous[off..off + hi.len() * 2];
                for (i, (c, p)) in cur_s
                    .chunks_exact(2)
                    .zip(prev_s.chunks_exact(2))
                    .enumerate()
                {
                    let oc = float_to_ordered_u16(u16::from_le_bytes([c[0], c[1]]));
                    let op = float_to_ordered_u16(u16::from_le_bytes([p[0], p[1]]));
                    let zz = zigzag_encode_i16(oc.wrapping_sub(op) as i16).to_le_bytes();
                    hi[i] = zz[1];
                    lo[i] = zz[0];
                }
            });
    } else {
        for (i, (c, p)) in current
            .chunks_exact(2)
            .zip(previous.chunks_exact(2))
            .enumerate()
        {
            let oc = float_to_ordered_u16(u16::from_le_bytes([c[0], c[1]]));
            let op = float_to_ordered_u16(u16::from_le_bytes([p[0], p[1]]));
            let zz = zigzag_encode_i16(oc.wrapping_sub(op) as i16).to_le_bytes();
            p_hi[i] = zz[1];
            p_lo[i] = zz[0];
        }
    }
    vec![p_hi, p_lo]
}

fn fused_decode_ordered_zigzag_planes_u16(p_hi: &[u8], p_lo: &[u8], previous: &[u8]) -> Vec<u8> {
    let total = previous.len();
    let mut out = vec![0u8; total];
    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let byte_off = idx * CHUNK;
            let elem_off = byte_off / 2;
            let cnt = dst.len() / 2;
            let hi = &p_hi[elem_off..elem_off + cnt];
            let lo = &p_lo[elem_off..elem_off + cnt];
            let prev_s = &previous[byte_off..byte_off + dst.len()];
            for (i, (o, p)) in dst
                .chunks_exact_mut(2)
                .zip(prev_s.chunks_exact(2))
                .enumerate()
            {
                let zz = u16::from_le_bytes([lo[i], hi[i]]);
                let diff = zigzag_decode_u16(zz) as u16;
                let op = float_to_ordered_u16(u16::from_le_bytes([p[0], p[1]]));
                let restored = ordered_to_float_u16(op.wrapping_add(diff)).to_le_bytes();
                o[0] = restored[0];
                o[1] = restored[1];
            }
        });
    } else {
        for (i, (o, p)) in out
            .chunks_exact_mut(2)
            .zip(previous.chunks_exact(2))
            .enumerate()
        {
            let zz = u16::from_le_bytes([p_lo[i], p_hi[i]]);
            let diff = zigzag_decode_u16(zz) as u16;
            let op = float_to_ordered_u16(u16::from_le_bytes([p[0], p[1]]));
            let restored = ordered_to_float_u16(op.wrapping_add(diff)).to_le_bytes();
            o[0] = restored[0];
            o[1] = restored[1];
        }
    }
    out
}

fn fused_ordered_zigzag_planes_u32(current: &[u8], previous: &[u8]) -> Vec<Vec<u8>> {
    let n = current.len() / 4;
    let mut p3 = vec![0u8; n]; // MSB (near-100% zero!)
    let mut p2 = vec![0u8; n];
    let mut p1 = vec![0u8; n];
    let mut p0 = vec![0u8; n]; // LSB (highest entropy)
    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 16 * 1024;
        p3.par_chunks_mut(CHUNK)
            .zip(p2.par_chunks_mut(CHUNK))
            .zip(p1.par_chunks_mut(CHUNK))
            .zip(p0.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (((c3, c2), c1), c0))| {
                let off = idx * CHUNK * 4;
                let cur_s = &current[off..off + c3.len() * 4];
                let prev_s = &previous[off..off + c3.len() * 4];
                for (i, (c, p)) in cur_s
                    .chunks_exact(4)
                    .zip(prev_s.chunks_exact(4))
                    .enumerate()
                {
                    let oc = float_to_ordered_u32(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    let op = float_to_ordered_u32(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
                    let zz = zigzag_encode_i32(oc.wrapping_sub(op) as i32).to_le_bytes();
                    c3[i] = zz[3];
                    c2[i] = zz[2];
                    c1[i] = zz[1];
                    c0[i] = zz[0];
                }
            });
    } else {
        for (i, (c, p)) in current
            .chunks_exact(4)
            .zip(previous.chunks_exact(4))
            .enumerate()
        {
            let oc = float_to_ordered_u32(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            let op = float_to_ordered_u32(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
            let zz = zigzag_encode_i32(oc.wrapping_sub(op) as i32).to_le_bytes();
            p3[i] = zz[3];
            p2[i] = zz[2];
            p1[i] = zz[1];
            p0[i] = zz[0];
        }
    }
    vec![p3, p2, p1, p0]
}

fn fused_decode_ordered_zigzag_planes_u32(
    p3: &[u8],
    p2: &[u8],
    p1: &[u8],
    p0: &[u8],
    previous: &[u8],
) -> Vec<u8> {
    let total = previous.len();
    let mut out = vec![0u8; total];
    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let byte_off = idx * CHUNK;
            let elem_off = byte_off / 4;
            let cnt = dst.len() / 4;
            let c3 = &p3[elem_off..elem_off + cnt];
            let c2 = &p2[elem_off..elem_off + cnt];
            let c1 = &p1[elem_off..elem_off + cnt];
            let c0 = &p0[elem_off..elem_off + cnt];
            let prev_s = &previous[byte_off..byte_off + dst.len()];
            for (i, (o, p)) in dst
                .chunks_exact_mut(4)
                .zip(prev_s.chunks_exact(4))
                .enumerate()
            {
                let zz = u32::from_le_bytes([c0[i], c1[i], c2[i], c3[i]]);
                let diff = zigzag_decode_u32(zz) as u32;
                let op = float_to_ordered_u32(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
                let restored = ordered_to_float_u32(op.wrapping_add(diff)).to_le_bytes();
                o.copy_from_slice(&restored);
            }
        });
    } else {
        for (i, (o, p)) in out
            .chunks_exact_mut(4)
            .zip(previous.chunks_exact(4))
            .enumerate()
        {
            let zz = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
            let diff = zigzag_decode_u32(zz) as u32;
            let op = float_to_ordered_u32(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
            let restored = ordered_to_float_u32(op.wrapping_add(diff)).to_le_bytes();
            o.copy_from_slice(&restored);
        }
    }
    out
}

fn fused_ordered_zigzag_planes_u64(current: &[u8], previous: &[u8]) -> Vec<Vec<u8>> {
    let n = current.len() / 8;
    let mut planes: Vec<Vec<u8>> = (0..8).map(|_| vec![0u8; n]).collect();
    for (i, (c, p)) in current
        .chunks_exact(8)
        .zip(previous.chunks_exact(8))
        .enumerate()
    {
        let oc = float_to_ordered_u64(u64::from_le_bytes(c.try_into().unwrap()));
        let op = float_to_ordered_u64(u64::from_le_bytes(p.try_into().unwrap()));
        let zz = zigzag_encode_i64(oc.wrapping_sub(op) as i64).to_le_bytes();
        for b in 0..8 {
            planes[7 - b][i] = zz[b];
        }
    }
    planes
}

fn fused_decode_ordered_zigzag_planes_u64(planes: &[&[u8]], previous: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; previous.len()];
    for (i, (o, p)) in out
        .chunks_exact_mut(8)
        .zip(previous.chunks_exact(8))
        .enumerate()
    {
        let zz_bytes = [
            planes[7][i],
            planes[6][i],
            planes[5][i],
            planes[4][i],
            planes[3][i],
            planes[2][i],
            planes[1][i],
            planes[0][i],
        ];
        let diff = zigzag_decode_u64(u64::from_le_bytes(zz_bytes)) as u64;
        let op = float_to_ordered_u64(u64::from_le_bytes(p.try_into().unwrap()));
        let restored = ordered_to_float_u64(op.wrapping_add(diff)).to_le_bytes();
        o.copy_from_slice(&restored);
    }
    out
}

fn fused_xor_planes_u16(current: &[u8], previous: &[u8]) -> Vec<Vec<u8>> {
    let n = current.len() / 2;
    let mut p0 = vec![0u8; n];
    let mut p1 = vec![0u8; n];
    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 32 * 1024;
        p0.par_chunks_mut(CHUNK)
            .zip(p1.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (c0, c1))| {
                let off = idx * CHUNK * 2;
                let cur_s = &current[off..off + c0.len() * 2];
                let prev_s = &previous[off..off + c0.len() * 2];
                for (i, (c, p)) in cur_s
                    .chunks_exact(2)
                    .zip(prev_s.chunks_exact(2))
                    .enumerate()
                {
                    c0[i] = c[0] ^ p[0];
                    c1[i] = c[1] ^ p[1];
                }
            });
    } else {
        for (i, (c, p)) in current
            .chunks_exact(2)
            .zip(previous.chunks_exact(2))
            .enumerate()
        {
            p0[i] = c[0] ^ p[0];
            p1[i] = c[1] ^ p[1];
        }
    }
    vec![p0, p1]
}

fn fused_decode_xor_planes_u16(p0: &[u8], p1: &[u8], previous: &[u8]) -> Vec<u8> {
    let total = previous.len();
    let mut out = vec![0u8; total];
    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let byte_off = idx * CHUNK;
            let elem_off = byte_off / 2;
            let cnt = dst.len() / 2;
            let c0 = &p0[elem_off..elem_off + cnt];
            let c1 = &p1[elem_off..elem_off + cnt];
            let prev_s = &previous[byte_off..byte_off + dst.len()];
            for (i, (o, p)) in dst
                .chunks_exact_mut(2)
                .zip(prev_s.chunks_exact(2))
                .enumerate()
            {
                o[0] = c0[i] ^ p[0];
                o[1] = c1[i] ^ p[1];
            }
        });
    } else {
        for (i, (o, p)) in out
            .chunks_exact_mut(2)
            .zip(previous.chunks_exact(2))
            .enumerate()
        {
            o[0] = p0[i] ^ p[0];
            o[1] = p1[i] ^ p[1];
        }
    }
    out
}

fn fused_xor_planes_u32(current: &[u8], previous: &[u8]) -> Vec<Vec<u8>> {
    let n = current.len() / 4;
    let mut p0 = vec![0u8; n];
    let mut p1 = vec![0u8; n];
    let mut p2 = vec![0u8; n];
    let mut p3 = vec![0u8; n];
    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 16 * 1024;
        p0.par_chunks_mut(CHUNK)
            .zip(p1.par_chunks_mut(CHUNK))
            .zip(p2.par_chunks_mut(CHUNK))
            .zip(p3.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (((c0, c1), c2), c3))| {
                let off = idx * CHUNK * 4;
                let cur_s = &current[off..off + c0.len() * 4];
                let prev_s = &previous[off..off + c0.len() * 4];
                for (i, (c, p)) in cur_s
                    .chunks_exact(4)
                    .zip(prev_s.chunks_exact(4))
                    .enumerate()
                {
                    c0[i] = c[0] ^ p[0];
                    c1[i] = c[1] ^ p[1];
                    c2[i] = c[2] ^ p[2];
                    c3[i] = c[3] ^ p[3];
                }
            });
    } else {
        for (i, (c, p)) in current
            .chunks_exact(4)
            .zip(previous.chunks_exact(4))
            .enumerate()
        {
            p0[i] = c[0] ^ p[0];
            p1[i] = c[1] ^ p[1];
            p2[i] = c[2] ^ p[2];
            p3[i] = c[3] ^ p[3];
        }
    }
    vec![p0, p1, p2, p3]
}

fn fused_decode_xor_planes_u32(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    previous: &[u8],
) -> Vec<u8> {
    let total = previous.len();
    let mut out = vec![0u8; total];
    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let byte_off = idx * CHUNK;
            let elem_off = byte_off / 4;
            let cnt = dst.len() / 4;
            let c0 = &p0[elem_off..elem_off + cnt];
            let c1 = &p1[elem_off..elem_off + cnt];
            let c2 = &p2[elem_off..elem_off + cnt];
            let c3 = &p3[elem_off..elem_off + cnt];
            let prev_s = &previous[byte_off..byte_off + dst.len()];
            for (i, (o, p)) in dst
                .chunks_exact_mut(4)
                .zip(prev_s.chunks_exact(4))
                .enumerate()
            {
                o[0] = c0[i] ^ p[0];
                o[1] = c1[i] ^ p[1];
                o[2] = c2[i] ^ p[2];
                o[3] = c3[i] ^ p[3];
            }
        });
    } else {
        for (i, (o, p)) in out
            .chunks_exact_mut(4)
            .zip(previous.chunks_exact(4))
            .enumerate()
        {
            o[0] = p0[i] ^ p[0];
            o[1] = p1[i] ^ p[1];
            o[2] = p2[i] ^ p[2];
            o[3] = p3[i] ^ p[3];
        }
    }
    out
}

// --- 2-step ULPack adaptive trajectory predictor kernels ---

/// Shift-only momentum extrapolation `round(alpha_num / 8 * step)` for `alpha_num in {0,2,4,6,7,8}`.
#[inline(always)]
fn apply_alpha_i16(d: i16, alpha_num: u8) -> u16 {
    let v = match alpha_num {
        0 => 0,
        2 => d >> 2,
        4 => d >> 1,
        6 => d.wrapping_sub(d >> 2),
        7 => d.wrapping_sub(d >> 3),
        _ => d,
    };
    v as u16
}

#[inline(always)]
fn apply_alpha_i32(d: i32, alpha_num: u8) -> u32 {
    let v = match alpha_num {
        0 => 0,
        2 => d >> 2,
        4 => d >> 1,
        6 => d.wrapping_sub(d >> 2),
        7 => d.wrapping_sub(d >> 3),
        _ => d,
    };
    v as u32
}

/// Select optimal ULPack momentum coefficient `alpha = alpha_num / 8` from `{0, 1/4, 1/2, 3/4, 7/8, 1}`
/// minimizing total residual bit-length (exact log2 entropy proxy).
fn select_trajectory_alpha_u16(current: &[u8], prev: &[u8], prev2: &[u8]) -> u8 {
    let n = current.len() / 2;
    if n == 0 {
        return 0;
    }
    const ALPHAS: [u8; 6] = [0, 2, 4, 6, 7, 8];
    let stride = (n / 4096).max(1);
    let mut errs = [0u64; 6];
    let mut idx = 0usize;
    while idx < n {
        let b = idx * 2;
        let oc = float_to_ordered_u16(u16::from_le_bytes([current[b], current[b + 1]]));
        let op1 = float_to_ordered_u16(u16::from_le_bytes([prev[b], prev[b + 1]]));
        let op2 = float_to_ordered_u16(u16::from_le_bytes([prev2[b], prev2[b + 1]]));
        let d = op1.wrapping_sub(op2) as i16;
        for (slot, &a) in errs.iter_mut().zip(ALPHAS.iter()) {
            let pred = op1.wrapping_add(apply_alpha_i16(d, a));
            let z = zigzag_encode_i16(oc.wrapping_sub(pred) as i16);
            *slot += (16 - z.leading_zeros()) as u64;
        }
        idx += stride;
    }

    let mut best_idx = 0usize;
    for i in 1..6 {
        if errs[i] < errs[best_idx] {
            best_idx = i;
        }
    }
    ALPHAS[best_idx]
}

fn select_trajectory_alpha_u32(current: &[u8], prev: &[u8], prev2: &[u8]) -> u8 {
    let n = current.len() / 4;
    if n == 0 {
        return 0;
    }
    const ALPHAS: [u8; 6] = [0, 2, 4, 6, 7, 8];
    let stride = (n / 4096).max(1);
    let mut errs = [0u128; 6];
    let mut idx = 0usize;
    while idx < n {
        let b = idx * 4;
        let oc = float_to_ordered_u32(u32::from_le_bytes([
            current[b],
            current[b + 1],
            current[b + 2],
            current[b + 3],
        ]));
        let op1 = float_to_ordered_u32(u32::from_le_bytes([
            prev[b],
            prev[b + 1],
            prev[b + 2],
            prev[b + 3],
        ]));
        let op2 = float_to_ordered_u32(u32::from_le_bytes([
            prev2[b],
            prev2[b + 1],
            prev2[b + 2],
            prev2[b + 3],
        ]));
        let d = op1.wrapping_sub(op2) as i32;
        for (slot, &a) in errs.iter_mut().zip(ALPHAS.iter()) {
            let pred = op1.wrapping_add(apply_alpha_i32(d, a));
            let z = zigzag_encode_i32(oc.wrapping_sub(pred) as i32);
            *slot += (32 - z.leading_zeros()) as u128;
        }
        idx += stride;
    }

    let mut best_idx = 0usize;
    for i in 1..6 {
        if errs[i] < errs[best_idx] {
            best_idx = i;
        }
    }
    ALPHAS[best_idx]
}

fn fused_trajectory_planes_u16(
    current: &[u8],
    prev: &[u8],
    prev2: &[u8],
    full: bool,
) -> Vec<Vec<u8>> {
    let n = current.len() / 2;
    let mut p_hi = vec![0u8; n];
    let mut p_lo = vec![0u8; n];
    let shift = if full { 0u32 } else { 1u32 };

    let run = |hi: &mut [u8], lo: &mut [u8], cur_s: &[u8], p1_s: &[u8], p2_s: &[u8]| {
        for (i, ((c, p1), p2)) in cur_s
            .chunks_exact(2)
            .zip(p1_s.chunks_exact(2))
            .zip(p2_s.chunks_exact(2))
            .enumerate()
        {
            let oc = float_to_ordered_u16(u16::from_le_bytes([c[0], c[1]]));
            let op1 = float_to_ordered_u16(u16::from_le_bytes([p1[0], p1[1]]));
            let op2 = float_to_ordered_u16(u16::from_le_bytes([p2[0], p2[1]]));
            let pred = op1.wrapping_add(((op1.wrapping_sub(op2) as i16) >> shift) as u16);
            let zz = zigzag_encode_i16(oc.wrapping_sub(pred) as i16).to_le_bytes();
            hi[i] = zz[1];
            lo[i] = zz[0];
        }
    };

    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 32 * 1024;
        p_hi.par_chunks_mut(CHUNK)
            .zip(p_lo.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (hi, lo))| {
                let off = idx * CHUNK * 2;
                let len = hi.len() * 2;
                run(
                    hi,
                    lo,
                    &current[off..off + len],
                    &prev[off..off + len],
                    &prev2[off..off + len],
                );
            });
    } else {
        run(&mut p_hi, &mut p_lo, current, prev, prev2);
    }

    vec![p_hi, p_lo]
}

fn fused_decode_trajectory_planes_u16(
    p_hi: &[u8],
    p_lo: &[u8],
    prev: &[u8],
    prev2: &[u8],
    full: bool,
) -> Vec<u8> {
    let total = prev.len();
    let mut out = vec![0u8; total];
    let shift = if full { 0u32 } else { 1u32 };

    let run = |dst: &mut [u8], hi: &[u8], lo: &[u8], p1_s: &[u8], p2_s: &[u8]| {
        for (i, ((o, p1), p2)) in dst
            .chunks_exact_mut(2)
            .zip(p1_s.chunks_exact(2))
            .zip(p2_s.chunks_exact(2))
            .enumerate()
        {
            let zz = u16::from_le_bytes([lo[i], hi[i]]);
            let res = zigzag_decode_u16(zz) as u16;
            let op1 = float_to_ordered_u16(u16::from_le_bytes([p1[0], p1[1]]));
            let op2 = float_to_ordered_u16(u16::from_le_bytes([p2[0], p2[1]]));
            let pred = op1.wrapping_add(((op1.wrapping_sub(op2) as i16) >> shift) as u16);
            let restored = ordered_to_float_u16(pred.wrapping_add(res)).to_le_bytes();
            o[0] = restored[0];
            o[1] = restored[1];
        }
    };

    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let byte_off = idx * CHUNK;
            let elem_off = byte_off / 2;
            let cnt = dst.len() / 2;
            run(
                dst,
                &p_hi[elem_off..elem_off + cnt],
                &p_lo[elem_off..elem_off + cnt],
                &prev[byte_off..byte_off + dst.len()],
                &prev2[byte_off..byte_off + dst.len()],
            );
        });
    } else {
        run(&mut out, p_hi, p_lo, prev, prev2);
    }

    out
}

fn fused_trajectory_planes_u32(
    current: &[u8],
    prev: &[u8],
    prev2: &[u8],
    full: bool,
) -> Vec<Vec<u8>> {
    let n = current.len() / 4;
    let mut p3 = vec![0u8; n];
    let mut p2 = vec![0u8; n];
    let mut p1 = vec![0u8; n];
    let mut p0 = vec![0u8; n];
    let shift = if full { 0u32 } else { 1u32 };

    let run = |c3: &mut [u8],
               c2: &mut [u8],
               c1: &mut [u8],
               c0: &mut [u8],
               cur_s: &[u8],
               p1_s: &[u8],
               p2_s: &[u8]| {
        for (i, ((c, w1), w2)) in cur_s
            .chunks_exact(4)
            .zip(p1_s.chunks_exact(4))
            .zip(p2_s.chunks_exact(4))
            .enumerate()
        {
            let oc = float_to_ordered_u32(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            let op1 = float_to_ordered_u32(u32::from_le_bytes([w1[0], w1[1], w1[2], w1[3]]));
            let op2 = float_to_ordered_u32(u32::from_le_bytes([w2[0], w2[1], w2[2], w2[3]]));
            let pred = op1.wrapping_add(((op1.wrapping_sub(op2) as i32) >> shift) as u32);
            let zz = zigzag_encode_i32(oc.wrapping_sub(pred) as i32).to_le_bytes();
            c3[i] = zz[3];
            c2[i] = zz[2];
            c1[i] = zz[1];
            c0[i] = zz[0];
        }
    };

    if current.len() >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 16 * 1024;
        p3.par_chunks_mut(CHUNK)
            .zip(p2.par_chunks_mut(CHUNK))
            .zip(p1.par_chunks_mut(CHUNK))
            .zip(p0.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(idx, (((c3, c2), c1), c0))| {
                let off = idx * CHUNK * 4;
                let len = c3.len() * 4;
                run(
                    c3,
                    c2,
                    c1,
                    c0,
                    &current[off..off + len],
                    &prev[off..off + len],
                    &prev2[off..off + len],
                );
            });
    } else {
        run(&mut p3, &mut p2, &mut p1, &mut p0, current, prev, prev2);
    }

    vec![p3, p2, p1, p0]
}

fn fused_decode_trajectory_planes_u32(
    p3: &[u8],
    p2: &[u8],
    p1: &[u8],
    p0: &[u8],
    prev: &[u8],
    prev2: &[u8],
    full: bool,
) -> Vec<u8> {
    let total = prev.len();
    let mut out = vec![0u8; total];
    let shift = if full { 0u32 } else { 1u32 };

    let run = |dst: &mut [u8],
               c3: &[u8],
               c2: &[u8],
               c1: &[u8],
               c0: &[u8],
               p1_s: &[u8],
               p2_s: &[u8]| {
        for (i, ((o, w1), w2)) in dst
            .chunks_exact_mut(4)
            .zip(p1_s.chunks_exact(4))
            .zip(p2_s.chunks_exact(4))
            .enumerate()
        {
            let zz = u32::from_le_bytes([c0[i], c1[i], c2[i], c3[i]]);
            let res = zigzag_decode_u32(zz) as u32;
            let op1 = float_to_ordered_u32(u32::from_le_bytes([w1[0], w1[1], w1[2], w1[3]]));
            let op2 = float_to_ordered_u32(u32::from_le_bytes([w2[0], w2[1], w2[2], w2[3]]));
            let pred = op1.wrapping_add(((op1.wrapping_sub(op2) as i32) >> shift) as u32);
            let restored = ordered_to_float_u32(pred.wrapping_add(res)).to_le_bytes();
            o.copy_from_slice(&restored);
        }
    };

    if total >= PARALLEL_THRESHOLD {
        const CHUNK: usize = 64 * 1024;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(idx, dst)| {
            let byte_off = idx * CHUNK;
            let elem_off = byte_off / 4;
            let cnt = dst.len() / 4;
            run(
                dst,
                &p3[elem_off..elem_off + cnt],
                &p2[elem_off..elem_off + cnt],
                &p1[elem_off..elem_off + cnt],
                &p0[elem_off..elem_off + cnt],
                &prev[byte_off..byte_off + dst.len()],
                &prev2[byte_off..byte_off + dst.len()],
            );
        });
    } else {
        run(&mut out, p3, p2, p1, p0, prev, prev2);
    }

    out
}

// =============================================================================
// MDF2 Sub-Byte Bit-Packed Codecs: Adaptive Rice-Split & True FP16 Bit-Planes
// (arXiv:1209.2137 vectorized bit-packing + arXiv:2411.05239 ZipNN FP16 split)
// =============================================================================

/// Parallel chunk size in elements for `MDF2` bit-packing (must be a multiple of 64).
const MDF2_CHUNK_ELEMS: usize = 16 * 1024;

/// Exact packed byte length for `num_elems` values of `k` bits each (stored in 64-element
/// u64-aligned blocks + exact ceiling-byte tail).
#[inline]
fn bitpack_byte_len(num_elems: usize, k: usize) -> usize {
    if k == 0 || num_elems == 0 {
        return 0;
    }
    let full_blocks = num_elems / 64;
    let rem = num_elems % 64;
    full_blocks * k * 8 + (rem * k).div_ceil(8)
}

/// Pack 64 `k`-bit values (`1 <= k <= 31`) into `k` little-endian `u64` words (`8 * k` bytes).
#[cfg(test)]
#[inline]
fn pack_block_64(vals: &[u64; 64], k: usize, out: &mut [u8]) {
    let mut words = [0u64; 32];
    let mut bit_pos = 0usize;
    for &v in vals {
        let w = bit_pos >> 6;
        let off = bit_pos & 63;
        words[w] |= v << off;
        if off + k > 64 {
            words[w + 1] |= v >> (64 - off);
        }
        bit_pos += k;
    }
    for (i, chunk) in out[..k * 8].chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&words[i].to_le_bytes());
    }
}

/// Unpack 64 `k`-bit values (`1 <= k <= 31`) from `8 * k` little-endian bytes.
#[inline]
fn unpack_block_64(src: &[u8], k: usize, out: &mut [u64; 64]) {
    let mut words = [0u64; 32];
    for (i, chunk) in src[..k * 8].chunks_exact(8).enumerate() {
        words[i] = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    let mask = (1u64 << k) - 1;
    let mut bit_pos = 0usize;
    for dst in out.iter_mut() {
        let w = bit_pos >> 6;
        let off = bit_pos & 63;
        let mut v = words[w] >> off;
        if off + k > 64 {
            v |= words[w + 1] << (64 - off);
        }
        *dst = v & mask;
        bit_pos += k;
    }
}

/// Pack `count < 64` `k`-bit values into `(count * k).div_ceil(8)` bytes.
#[cfg(test)]
fn pack_tail(vals: &[u64], k: usize, out: &mut [u8]) {
    let mut words = [0u64; 32];
    let mut bit_pos = 0usize;
    for &v in vals {
        let w = bit_pos >> 6;
        let off = bit_pos & 63;
        words[w] |= v << off;
        if off + k > 64 {
            words[w + 1] |= v >> (64 - off);
        }
        bit_pos += k;
    }
    let needed = (vals.len() * k).div_ceil(8);
    let mut written = 0usize;
    for &word in &words {
        if written >= needed {
            break;
        }
        let bytes = word.to_le_bytes();
        let take = (needed - written).min(8);
        out[written..written + take].copy_from_slice(&bytes[..take]);
        written += take;
    }
}

/// Unpack `count < 64` `k`-bit values from `(count * k).div_ceil(8)` bytes.
fn unpack_tail(src: &[u8], count: usize, k: usize, out: &mut [u64]) {
    let mut words = [0u64; 32];
    let needed = (count * k).div_ceil(8);
    let mut read = 0usize;
    for word in &mut words {
        if read >= needed {
            break;
        }
        let mut buf = [0u8; 8];
        let take = (needed - read).min(8);
        buf[..take].copy_from_slice(&src[read..read + take]);
        *word = u64::from_le_bytes(buf);
        read += take;
    }
    let mask = (1u64 << k) - 1;
    let mut bit_pos = 0usize;
    for dst in out.iter_mut().take(count) {
        let w = bit_pos >> 6;
        let off = bit_pos & 63;
        let mut v = words[w] >> off;
        if off + k > 64 {
            v |= words[w + 1] << (64 - off);
        }
        *dst = v & mask;
        bit_pos += k;
    }
}

/// Parallel chunk size in elements for `MDF2` v2 chunk-parallel Exponent-Conditioned Rice+rANS.
const MDF2_V2_CHUNK_ELEMS: usize = 131_072;

/// Unbiased (Miller-Madow corrected) Shannon entropy estimate in bits/symbol.
#[inline]
fn histogram_entropy_unbiased(counts: &[u32; 256], total: f64) -> f64 {
    let inv_total = 1.0 / total;
    let mut h = 0.0f64;
    let mut active = 0usize;
    for &c in counts {
        if c > 0 {
            active += 1;
            let p = (c as f64) * inv_total;
            h -= p * p.log2();
        }
    }
    if active > 1 {
        h += ((active - 1) as f64) / (2.0 * total * std::f64::consts::LN_2);
    }
    h.min(8.0)
}

#[inline(always)]
fn exp_bucket_u16(bits: u16, dtype: DType) -> usize {
    match dtype {
        DType::Float16 => ((bits >> 10) & 0x1F) as usize,
        _ => ((bits >> 7) & 0xFF) as usize, // BFloat16
    }
}

#[inline(always)]
fn exp_bucket_u32(bits: u32) -> usize {
    ((bits >> 23) & 0xFF) as usize
}

/// Extrapolate fractional per-exponent Rice bit-widths `base_k_f64[e]` across all exponents
/// using the exact floating-point ULP scaling law (`k(e) = k(e_obs) + (e_obs - e)`), avoiding
/// integer `ilog2` truncation quantization error across exponents.
fn build_base_exp_k_f64(
    sum_z: &[u64],
    cnt: &[u32],
    max_k: f64,
    fallback_k: f64,
) -> Vec<f64> {
    let num_exps = cnt.len();
    let mut observed = vec![false; num_exps];
    let mut base_k = vec![fallback_k; num_exps];
    let mut any_obs = false;

    for e in 0..num_exps {
        if cnt[e] >= 8 {
            let mean = (sum_z[e] as f64) / (cnt[e] as f64);
            base_k[e] = if mean <= 0.5 {
                0.0
            } else {
                mean.log2().min(max_k)
            };
            observed[e] = true;
            any_obs = true;
        }
    }

    if !any_obs {
        return base_k;
    }

    for e in 0..num_exps {
        if observed[e] {
            continue;
        }
        let mut best_dist = usize::MAX;
        let mut best_obs = 0usize;
        for (oe, &is_obs) in observed.iter().enumerate() {
            if is_obs {
                let d = oe.abs_diff(e);
                if d < best_dist {
                    best_dist = d;
                    best_obs = oe;
                }
            }
        }
        base_k[e] = (base_k[best_obs] + (best_obs as f64 - e as f64)).clamp(0.0, max_k);
    }
    base_k
}

/// Test whether splitting `q = z >> k[e]` into 2 rANS contexts (`ctx = k_table[e] >> 7`)
/// strictly reduces Shannon entropy by at least `0.04 bits/elem`.
///
/// Evaluates both:
/// 1. `k == 0` vs `k > 0` split (captures unshifted discrete vs shifted geometric BF16 residuals)
/// 2. Fractional residual-excess split (`base_k_f64[e] - k[e]` around weighted median)
fn maybe_enable_dual_ctx<Z: Copy + Into<u64>>(
    samples: &[(u8, Z)],
    base_k: &[f64],
    mut table: Vec<u8>,
) -> (Vec<u8>, bool) {
    let total = samples.len();
    if total < 1024 {
        return (table, false);
    }
    let total_f = total as f64;

    let mut q_all = [0u32; 256];
    for &(e, z) in samples {
        let k = table[e as usize];
        let q = (z.into() >> k).min(255) as usize;
        q_all[q] += 1;
    }
    let h_all = histogram_entropy_unbiased(&q_all, total_f);

    let eval_split = |is_ctx1: &[bool]| -> Option<f64> {
        let mut c0 = [0u32; 256];
        let mut c1 = [0u32; 256];
        let (mut n0, mut n1) = (0usize, 0usize);
        for &(e, z) in samples {
            let k = table[e as usize];
            let q = (z.into() >> k).min(255) as usize;
            if is_ctx1[e as usize] {
                c1[q] += 1;
                n1 += 1;
            } else {
                c0[q] += 1;
                n0 += 1;
            }
        }
        if n0 < 512 || n1 < 512 {
            return None;
        }
        let h0 = histogram_entropy_unbiased(&c0, n0 as f64);
        let h1 = histogram_entropy_unbiased(&c1, n1 as f64);
        Some((n0 as f64 * h0 + n1 as f64 * h1) / total_f)
    };

    let num_exps = table.len();
    let mut best_h = h_all - 0.04;
    let mut best_split: Option<Vec<bool>> = None;

    // Candidate 1: k == 0 vs k > 0
    let split_k0: Vec<bool> = table.iter().map(|&k| k > 0).collect();
    if let Some(h) = eval_split(&split_k0) {
        if h < best_h {
            best_h = h;
            best_split = Some(split_k0);
        }
    }

    // Candidate 2: fractional excess (base_k[e] - k[e]) median split
    let mut fracs: Vec<f64> = samples
        .iter()
        .map(|&(e, _)| base_k[e as usize] - (table[e as usize] as f64))
        .collect();
    fracs.sort_unstable_by(|a, b| a.total_cmp(b));
    let med = fracs[fracs.len() / 2];
    let split_frac: Vec<bool> = (0..num_exps)
        .map(|e| (base_k[e] - (table[e] as f64)) >= med)
        .collect();
    if let Some(h) = eval_split(&split_frac) {
        if h < best_h {
            best_split = Some(split_frac);
        }
    }

    if let Some(split) = best_split {
        for (slot, &is1) in table.iter_mut().zip(split.iter()) {
            if is1 {
                *slot |= 0x80;
            }
        }
        (table, true)
    } else {
        (table, false)
    }
}

/// Choose optimal per-exponent Rice bit-width table `k_table` for 16-bit floats (BF16 / FP16).
fn choose_exp_rice_u16(
    current: &[u8],
    prev: &[u8],
    prev2: Option<&[u8]>,
    dtype: DType,
    alpha_num: u8,
) -> Option<(Vec<u8>, bool)> {
    let n = current.len() / 2;
    let num_exps = if dtype == DType::Float16 { 32 } else { 256 };
    let max_k = 12.0f64;
    let stride = (n / 8192).max(1);
    let mut samples: Vec<(u8, u16)> = Vec::with_capacity(8192);
    let mut sum_z = vec![0u64; num_exps];
    let mut exp_cnt = vec![0u32; num_exps];
    let mut zeros = 0usize;
    let mut total_z = 0u64;

    let mut idx = 0usize;
    while idx < n {
        let b = idx * 2;
        let p1_bits = u16::from_le_bytes([prev[b], prev[b + 1]]);
        let exp = exp_bucket_u16(p1_bits, dtype);
        let oc = float_to_ordered_u16(u16::from_le_bytes([current[b], current[b + 1]]));
        let op1 = float_to_ordered_u16(p1_bits);
        let pred = match (alpha_num, prev2) {
            (a, Some(p2)) if a > 0 => {
                let op2 = float_to_ordered_u16(u16::from_le_bytes([p2[b], p2[b + 1]]));
                op1.wrapping_add(apply_alpha_i16(op1.wrapping_sub(op2) as i16, a))
            }
            _ => op1,
        };
        let zz = zigzag_encode_i16(oc.wrapping_sub(pred) as i16);
        if zz == 0 {
            zeros += 1;
        }
        sum_z[exp] += zz as u64;
        exp_cnt[exp] += 1;
        total_z += zz as u64;
        samples.push((exp as u8, zz));
        idx += stride;
    }

    let total = samples.len();
    if total == 0 || zeros * 10 > total * 7 {
        return None;
    }
    let total_f = total as f64;

    let mut hi_cnt = [0u32; 256];
    let mut lo_cnt = [0u32; 256];
    for &(_, z) in &samples {
        hi_cnt[(z >> 8) as usize] += 1;
        lo_cnt[(z & 0xFF) as usize] += 1;
    }
    let h_hi = histogram_entropy_unbiased(&hi_cnt, total_f);
    let h_lo = histogram_entropy_unbiased(&lo_cnt, total_f);
    let mdf1_cost = (if h_hi > DEFAULT_ENTROPY_BYPASS_THRESHOLD { 8.0 } else { h_hi })
        + (if h_lo > DEFAULT_ENTROPY_BYPASS_THRESHOLD { 8.0 } else { h_lo });

    let mean_all = (total_z as f64) / total_f;
    let fallback_k = if mean_all <= 0.5 {
        0.0
    } else {
        mean_all.log2().min(max_k)
    };
    let base_k = build_base_exp_k_f64(&sum_z, &exp_cnt, max_k, fallback_k);

    let mut best_table: Option<Vec<u8>> = None;
    let mut best_cost = mdf1_cost - 0.12;

    let eval_candidate = |table: &[u8]| -> f64 {
        let mut q_cnt = [0u32; 256];
        let mut k_sum = 0u64;
        let mut ovf = 0u32;
        for &(e, z) in &samples {
            let k = table[e as usize];
            k_sum += k as u64;
            let q = z >> k;
            if q >= 255 {
                q_cnt[255] += 1;
                ovf += 1;
            } else {
                q_cnt[q as usize] += 1;
            }
        }
        (k_sum as f64) / total_f
            + histogram_entropy_unbiased(&q_cnt, total_f)
            + (ovf as f64) / total_f * 16.0
    };

    // 1. Fractional-bias sweep (-3.5..=+1.0 in 0.25 steps) around exact log2(mean_z[e])
    for step in -14i32..=4i32 {
        let bias = (step as f64) * 0.25;
        let cand: Vec<u8> = base_k
            .iter()
            .map(|&bk| (bk + bias).round().clamp(0.0, max_k) as u8)
            .collect();
        let cost = eval_candidate(&cand);
        if cost < best_cost {
            best_cost = cost;
            best_table = Some(cand);
        }
    }

    // 2. Uniform-k candidates (for relative/multiplicative updates)
    for k in 1u8..=12u8 {
        let cand = vec![k; num_exps];
        let cost = eval_candidate(&cand);
        if cost < best_cost {
            best_cost = cost;
            best_table = Some(cand);
        }
    }

    best_table.map(|t| maybe_enable_dual_ctx(&samples, &base_k, t))
}

/// Choose optimal per-exponent Rice bit-width table `k_table` for 32-bit floats (FP32).
fn choose_exp_rice_u32(
    current: &[u8],
    prev: &[u8],
    prev2: Option<&[u8]>,
    alpha_num: u8,
) -> Option<(Vec<u8>, bool)> {
    let n = current.len() / 4;
    let num_exps = 256usize;
    let max_k = 24.0f64;
    let stride = (n / 8192).max(1);
    let mut samples: Vec<(u8, u32)> = Vec::with_capacity(8192);
    let mut sum_z = vec![0u64; num_exps];
    let mut exp_cnt = vec![0u32; num_exps];
    let mut zeros = 0usize;
    let mut total_z = 0u64;

    let mut idx = 0usize;
    while idx < n {
        let b = idx * 4;
        let p1_bits = u32::from_le_bytes([prev[b], prev[b + 1], prev[b + 2], prev[b + 3]]);
        let exp = exp_bucket_u32(p1_bits);
        let oc = float_to_ordered_u32(u32::from_le_bytes([
            current[b],
            current[b + 1],
            current[b + 2],
            current[b + 3],
        ]));
        let op1 = float_to_ordered_u32(p1_bits);
        let pred = match (alpha_num, prev2) {
            (a, Some(p2)) if a > 0 => {
                let op2 = float_to_ordered_u32(u32::from_le_bytes([
                    p2[b],
                    p2[b + 1],
                    p2[b + 2],
                    p2[b + 3],
                ]));
                op1.wrapping_add(apply_alpha_i32(op1.wrapping_sub(op2) as i32, a))
            }
            _ => op1,
        };
        let zz = zigzag_encode_i32(oc.wrapping_sub(pred) as i32);
        if zz == 0 {
            zeros += 1;
        }
        sum_z[exp] += zz as u64;
        exp_cnt[exp] += 1;
        total_z += zz as u64;
        samples.push((exp as u8, zz));
        idx += stride;
    }

    let total = samples.len();
    if total == 0 || zeros * 10 > total * 7 {
        return None;
    }
    let total_f = total as f64;

    let mut c = [[0u32; 256]; 4];
    for &(_, z) in &samples {
        let b = z.to_le_bytes();
        c[0][b[0] as usize] += 1;
        c[1][b[1] as usize] += 1;
        c[2][b[2] as usize] += 1;
        c[3][b[3] as usize] += 1;
    }
    let mdf1_cost: f64 = c
        .iter()
        .map(|h| {
            let e = histogram_entropy_unbiased(h, total_f);
            if e > DEFAULT_ENTROPY_BYPASS_THRESHOLD {
                8.0
            } else {
                e
            }
        })
        .sum();

    let mean_all = (total_z as f64) / total_f;
    let fallback_k = if mean_all <= 0.5 {
        0.0
    } else {
        mean_all.log2().min(max_k)
    };
    let base_k = build_base_exp_k_f64(&sum_z, &exp_cnt, max_k, fallback_k);

    let mut best_table: Option<Vec<u8>> = None;
    let mut best_cost = mdf1_cost - 0.12;

    let eval_candidate = |table: &[u8]| -> f64 {
        let mut q_cnt = [0u32; 256];
        let mut k_sum = 0u64;
        let mut ovf = 0u32;
        for &(e, z) in &samples {
            let k = table[e as usize];
            k_sum += k as u64;
            let q = z >> k;
            if q >= 255 {
                q_cnt[255] += 1;
                ovf += 1;
            } else {
                q_cnt[q as usize] += 1;
            }
        }
        (k_sum as f64) / total_f
            + histogram_entropy_unbiased(&q_cnt, total_f)
            + (ovf as f64) / total_f * 32.0
    };

    for step in -14i32..=4i32 {
        let bias = (step as f64) * 0.25;
        let cand: Vec<u8> = base_k
            .iter()
            .map(|&bk| (bk + bias).round().clamp(0.0, max_k) as u8)
            .collect();
        let cost = eval_candidate(&cand);
        if cost < best_cost {
            best_cost = cost;
            best_table = Some(cand);
        }
    }

    for k in (2u8..=24u8).step_by(2) {
        let cand = vec![k; num_exps];
        let cost = eval_candidate(&cand);
        if cost < best_cost {
            best_cost = cost;
            best_table = Some(cand);
        }
    }

    best_table.map(|t| maybe_enable_dual_ctx(&samples, &base_k, t))
}

/// Assemble an `MDF2` v2 chunk-parallel frame from header metadata, `k_table`, and encoded chunks.
fn assemble_mdf2_v2_frame(
    mode_tag: u8,
    flags: u8,
    k_table: &[u8],
    chunks: Vec<Vec<u8>>,
) -> Result<Vec<u8>> {
    let table_len_byte: u8 = if k_table.len() == 256 {
        0
    } else {
        u8::try_from(k_table.len())
            .map_err(|_| MithrilError::Compression("MDF2 v2 k_table too large".into()))?
    };
    let num_chunks = chunks.len();
    let payload_bytes: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(16 + k_table.len() + num_chunks * 4 + payload_bytes);

    out.extend_from_slice(BITPACK_FRAME_MAGIC);
    out.push(MDF2_VERSION_EXP_RICE);
    out.push(mode_tag);
    out.push(table_len_byte);
    out.push(flags);
    out.extend_from_slice(&(MDF2_V2_CHUNK_ELEMS as u32).to_le_bytes());
    out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
    out.extend_from_slice(k_table);
    for ch in &chunks {
        let len_u32 = u32::try_from(ch.len())
            .map_err(|_| MithrilError::Compression("MDF2 v2 chunk exceeds u32::MAX".into()))?;
        out.extend_from_slice(&len_u32.to_le_bytes());
    }
    for ch in chunks {
        out.extend_from_slice(&ch);
    }
    Ok(out)
}

/// Serialize one L2-resident dual-context `MDF2` v2 chunk (`q0`/`q1` via 8-way rANS, raw `rem_bytes`, optional `ovf`).
fn pack_mdf2_v2_chunk_dual(
    q0: &[u8],
    q1: &[u8],
    rem_bytes: &[u8],
    ovf_raw: &[u8],
    ovf_count: usize,
) -> Result<Vec<u8>> {
    let q0_rans = crate::rans::compress_stripe(q0);
    let (q0_slice, q0_hdr): (&[u8], u32) = if q0_rans.len() < q0.len() {
        (&q0_rans, (q0_rans.len() as u32) | MDF2_CHUNK_FLAG_Q_RANS)
    } else {
        (q0, q0.len() as u32)
    };
    let q1_rans = crate::rans::compress_stripe(q1);
    let (q1_slice, q1_hdr): (&[u8], u32) = if q1_rans.len() < q1.len() {
        (&q1_rans, (q1_rans.len() as u32) | MDF2_CHUNK_FLAG_Q_RANS)
    } else {
        (q1, q1.len() as u32)
    };

    let q_total_len = 12 + q0_slice.len() + q1_slice.len();
    let ovf_comp_buf;
    let (ovf_slice, ovf_hdr_len): (&[u8], u32) = if ovf_raw.is_empty() {
        (&[], 0)
    } else if ovf_raw.len() >= 128 {
        let comp = zstd::bulk::compress(ovf_raw, 1)
            .map_err(|e| MithrilError::Compression(e.to_string()))?;
        if comp.len() < ovf_raw.len() {
            ovf_comp_buf = comp;
            (
                ovf_comp_buf.as_slice(),
                (ovf_comp_buf.len() as u32) | MDF2_CHUNK_FLAG_OVF_ZSTD,
            )
        } else {
            (ovf_raw, ovf_raw.len() as u32)
        }
    } else {
        (ovf_raw, ovf_raw.len() as u32)
    };

    let mut ch = Vec::with_capacity(16 + q_total_len + rem_bytes.len() + ovf_slice.len());
    ch.extend_from_slice(&(q_total_len as u32).to_le_bytes());
    ch.extend_from_slice(&(rem_bytes.len() as u32).to_le_bytes());
    ch.extend_from_slice(&(ovf_count as u32).to_le_bytes());
    ch.extend_from_slice(&ovf_hdr_len.to_le_bytes());
    ch.extend_from_slice(&(q0.len() as u32).to_le_bytes());
    ch.extend_from_slice(&q0_hdr.to_le_bytes());
    ch.extend_from_slice(&q1_hdr.to_le_bytes());
    ch.extend_from_slice(q0_slice);
    ch.extend_from_slice(q1_slice);
    ch.extend_from_slice(rem_bytes);
    ch.extend_from_slice(ovf_slice);
    Ok(ch)
}

/// Serialize one L2-resident `MDF2` v2 chunk (`q_plane` via 8-way rANS, raw `rem_bytes`, optional `ovf`).
fn pack_mdf2_v2_chunk(
    q_plane: &[u8],
    rem_bytes: &[u8],
    ovf_raw: &[u8],
    ovf_count: usize,
) -> Result<Vec<u8>> {
    let q_rans = crate::rans::compress_stripe(q_plane);
    let (q_slice, q_hdr_len): (&[u8], u32) = if q_rans.len() < q_plane.len() {
        (&q_rans, (q_rans.len() as u32) | MDF2_CHUNK_FLAG_Q_RANS)
    } else {
        (q_plane, q_plane.len() as u32)
    };

    let ovf_comp_buf;
    let (ovf_slice, ovf_hdr_len): (&[u8], u32) = if ovf_raw.is_empty() {
        (&[], 0)
    } else if ovf_raw.len() >= 128 {
        let comp = zstd::bulk::compress(ovf_raw, 1)
            .map_err(|e| MithrilError::Compression(e.to_string()))?;
        if comp.len() < ovf_raw.len() {
            ovf_comp_buf = comp;
            (
                ovf_comp_buf.as_slice(),
                (ovf_comp_buf.len() as u32) | MDF2_CHUNK_FLAG_OVF_ZSTD,
            )
        } else {
            (ovf_raw, ovf_raw.len() as u32)
        }
    } else {
        (ovf_raw, ovf_raw.len() as u32)
    };

    let mut ch = Vec::with_capacity(16 + q_slice.len() + rem_bytes.len() + ovf_slice.len());
    ch.extend_from_slice(&q_hdr_len.to_le_bytes());
    ch.extend_from_slice(&(rem_bytes.len() as u32).to_le_bytes());
    ch.extend_from_slice(&(ovf_count as u32).to_le_bytes());
    ch.extend_from_slice(&ovf_hdr_len.to_le_bytes());
    ch.extend_from_slice(q_slice);
    ch.extend_from_slice(rem_bytes);
    ch.extend_from_slice(ovf_slice);
    Ok(ch)
}

/// Chunk-parallel True ZipNN FP16 standalone codec (`MDF2` v2):
/// 5-bit exponent plane compressed at the Shannon limit via 4-way rANS + 11-bit raw sign+mantissa.
/// Returns `None` if mantissas are low-entropy (e.g., sparse/zero tensors where zstd excels).
fn compress_fp16_rans_standalone(data: &[u8]) -> Option<Vec<u8>> {
    let n = data.len() / 2;
    let stride = (n / 2048).max(1);
    let mut mant_cnt = [0u32; 256];
    let mut sampled = 0usize;
    let mut idx = 0usize;
    while idx < n {
        mant_cnt[data[idx * 2] as usize] += 1;
        sampled += 1;
        idx += stride;
    }
    if sampled == 0 || histogram_entropy_unbiased(&mant_cnt, sampled as f64) < 7.0 {
        return None;
    }

    let num_chunks = n.div_ceil(MDF2_V2_CHUNK_ELEMS);
    let encode_chunk = |cidx: usize| -> Result<Vec<u8>> {
        let elem_off = cidx * MDF2_V2_CHUNK_ELEMS;
        let count = (n - elem_off).min(MDF2_V2_CHUNK_ELEMS);
        let src = &data[elem_off * 2..(elem_off + count) * 2];
        let mut exp_buf = vec![0u8; count];
        let mut rem_bytes = Vec::with_capacity((count * 11).div_ceil(8) + 4);
        let mut bit_buf: u64 = 0;
        let mut bit_cnt: u32 = 0;

        for (i, pair) in src.chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            exp_buf[i] = ((bits >> 10) & 0x1F) as u8;
            let sign_mant = (((bits >> 15) as u64) << 10) | ((bits & 0x03FF) as u64);
            bit_buf |= sign_mant << bit_cnt;
            bit_cnt += 11;
            if bit_cnt >= 32 {
                rem_bytes.extend_from_slice(&(bit_buf as u32).to_le_bytes());
                bit_buf >>= 32;
                bit_cnt -= 32;
            }
        }
        while bit_cnt > 0 {
            rem_bytes.push(bit_buf as u8);
            bit_buf >>= 8;
            bit_cnt = bit_cnt.saturating_sub(8);
        }
        pack_mdf2_v2_chunk(&exp_buf, &rem_bytes, &[], 0)
    };

    let chunks: Result<Vec<Vec<u8>>> = if data.len() >= PARALLEL_THRESHOLD {
        (0..num_chunks).into_par_iter().map(encode_chunk).collect()
    } else {
        (0..num_chunks).map(encode_chunk).collect()
    };
    assemble_mdf2_v2_frame(MDF2_MODE_FP16_STANDALONE, 0, &[11u8], chunks.ok()?).ok()
}

/// Chunk-parallel Exponent-Conditioned Variable-k Rice-Split + 8-way rANS encoder for BF16/FP16.
fn compress_exp_rice_u16(
    current: &[u8],
    prev: &[u8],
    prev2: Option<&[u8]>,
    dtype: DType,
    mdf2_mode: u8,
    flags: u8,
    k_table: &[u8],
) -> Result<Vec<u8>> {
    let n = current.len() / 2;
    let num_chunks = n.div_ceil(MDF2_V2_CHUNK_ELEMS);
    let is_fp16 = dtype == DType::Float16;
    let alpha_flag = flags & 0x0F;
    let dual_ctx = (flags & MDF2_FLAG_DUAL_CTX) != 0;

    let encode_chunk = |cidx: usize| -> Result<Vec<u8>> {
        let elem_off = cidx * MDF2_V2_CHUNK_ELEMS;
        let count = (n - elem_off).min(MDF2_V2_CHUNK_ELEMS);
        let b_off = elem_off * 2;
        let b_end = b_off + count * 2;
        let cur_s = &current[b_off..b_end];
        let p1_s = &prev[b_off..b_end];
        let p2_s = prev2.map(|p2| &p2[b_off..b_end]);

        let mut rem_bytes = Vec::with_capacity(count);
        let mut ovf_raw = Vec::new();
        let mut ovf_count = 0usize;
        let mut bit_buf: u64 = 0;
        let mut bit_cnt: u32 = 0;

        if dual_ctx {
            let mut q0 = vec![0u8; count];
            let mut q1 = vec![0u8; count];
            let mut q_lens = [0usize; 2];
            {
                let q_bufs: [&mut [u8]; 2] = [&mut q0, &mut q1];
                for i in 0..count {
                    let off = i * 2;
                    let p1_bits = u16::from_le_bytes([p1_s[off], p1_s[off + 1]]);
                    let exp = if is_fp16 {
                        ((p1_bits >> 10) & 0x1F) as usize
                    } else {
                        ((p1_bits >> 7) & 0xFF) as usize
                    };
                    let entry = k_table[exp];
                    let k = (entry & 0x7F) as u32;
                    let ctx = (entry >> 7) as usize;

                    let oc = float_to_ordered_u16(u16::from_le_bytes([cur_s[off], cur_s[off + 1]]));
                    let op1 = float_to_ordered_u16(p1_bits);
                    let pred = match (mdf2_mode, p2_s) {
                        (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, Some(p2)) if alpha_flag > 0 => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(apply_alpha_i16(
                                op1.wrapping_sub(op2) as i16,
                                alpha_flag,
                            ))
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_HALF, Some(p2)) => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(((op1.wrapping_sub(op2) as i16) >> 1) as u16)
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_FULL, Some(p2)) => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(op1.wrapping_sub(op2))
                        }
                        _ => op1,
                    };
                    let zz = zigzag_encode_i16(oc.wrapping_sub(pred) as i16);
                    let q = zz >> k;
                    let qb = if q >= 255 {
                        ovf_raw.extend_from_slice(&q.to_le_bytes());
                        ovf_count += 1;
                        255u8
                    } else {
                        q as u8
                    };
                    let q_idx = q_lens[ctx];
                    q_bufs[ctx][q_idx] = qb;
                    q_lens[ctx] = q_idx + 1;

                    let rem = (zz as u64) & ((1u64 << k) - 1);
                    bit_buf |= rem << bit_cnt;
                    bit_cnt += k;
                    if bit_cnt >= 32 {
                        rem_bytes.extend_from_slice(&(bit_buf as u32).to_le_bytes());
                        bit_buf >>= 32;
                        bit_cnt -= 32;
                    }
                }
            }
            while bit_cnt > 0 {
                rem_bytes.push(bit_buf as u8);
                bit_buf >>= 8;
                bit_cnt = bit_cnt.saturating_sub(8);
            }
            pack_mdf2_v2_chunk_dual(&q0[..q_lens[0]], &q1[..q_lens[1]], &rem_bytes, &ovf_raw, ovf_count)
        } else {
            let mut q_buf = vec![0u8; count];
            for (i, q_slot) in q_buf.iter_mut().enumerate() {
                let off = i * 2;
                let p1_bits = u16::from_le_bytes([p1_s[off], p1_s[off + 1]]);
                let exp = if is_fp16 {
                    ((p1_bits >> 10) & 0x1F) as usize
                } else {
                    ((p1_bits >> 7) & 0xFF) as usize
                };
                let k = (k_table[exp] & 0x7F) as u32;

                let oc = float_to_ordered_u16(u16::from_le_bytes([cur_s[off], cur_s[off + 1]]));
                let op1 = float_to_ordered_u16(p1_bits);
                let pred = match (mdf2_mode, p2_s) {
                    (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, Some(p2)) if alpha_flag > 0 => {
                        let op2 = float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                        op1.wrapping_add(apply_alpha_i16(op1.wrapping_sub(op2) as i16, alpha_flag))
                    }
                    (MDF2_MODE_EXP_RICE_TRAJ_HALF, Some(p2)) => {
                        let op2 = float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                        op1.wrapping_add(((op1.wrapping_sub(op2) as i16) >> 1) as u16)
                    }
                    (MDF2_MODE_EXP_RICE_TRAJ_FULL, Some(p2)) => {
                        let op2 = float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                        op1.wrapping_add(op1.wrapping_sub(op2))
                    }
                    _ => op1,
                };
                let zz = zigzag_encode_i16(oc.wrapping_sub(pred) as i16);
                let q = zz >> k;
                if q >= 255 {
                    *q_slot = 255;
                    ovf_raw.extend_from_slice(&q.to_le_bytes());
                    ovf_count += 1;
                } else {
                    *q_slot = q as u8;
                }
                let rem = (zz as u64) & ((1u64 << k) - 1);
                bit_buf |= rem << bit_cnt;
                bit_cnt += k;
                if bit_cnt >= 32 {
                    rem_bytes.extend_from_slice(&(bit_buf as u32).to_le_bytes());
                    bit_buf >>= 32;
                    bit_cnt -= 32;
                }
            }
            while bit_cnt > 0 {
                rem_bytes.push(bit_buf as u8);
                bit_buf >>= 8;
                bit_cnt = bit_cnt.saturating_sub(8);
            }
            pack_mdf2_v2_chunk(&q_buf, &rem_bytes, &ovf_raw, ovf_count)
        }
    };

    let chunks: Result<Vec<Vec<u8>>> = if current.len() >= PARALLEL_THRESHOLD {
        (0..num_chunks).into_par_iter().map(encode_chunk).collect()
    } else {
        (0..num_chunks).map(encode_chunk).collect()
    };
    assemble_mdf2_v2_frame(mdf2_mode, flags, k_table, chunks?)
}

/// Chunk-parallel Exponent-Conditioned Variable-k Rice-Split + 8-way rANS encoder for FP32.
fn compress_exp_rice_u32(
    current: &[u8],
    prev: &[u8],
    prev2: Option<&[u8]>,
    mdf2_mode: u8,
    flags: u8,
    k_table: &[u8],
) -> Result<Vec<u8>> {
    let n = current.len() / 4;
    let num_chunks = n.div_ceil(MDF2_V2_CHUNK_ELEMS);
    let alpha_flag = flags & 0x0F;
    let dual_ctx = (flags & MDF2_FLAG_DUAL_CTX) != 0;

    let encode_chunk = |cidx: usize| -> Result<Vec<u8>> {
        let elem_off = cidx * MDF2_V2_CHUNK_ELEMS;
        let count = (n - elem_off).min(MDF2_V2_CHUNK_ELEMS);
        let b_off = elem_off * 4;
        let b_end = b_off + count * 4;
        let cur_s = &current[b_off..b_end];
        let p1_s = &prev[b_off..b_end];
        let p2_s = prev2.map(|p2| &p2[b_off..b_end]);

        let mut rem_bytes = Vec::with_capacity(count * 2);
        let mut ovf_raw = Vec::new();
        let mut ovf_count = 0usize;
        let mut bit_buf: u64 = 0;
        let mut bit_cnt: u32 = 0;

        if dual_ctx {
            let mut q0 = vec![0u8; count];
            let mut q1 = vec![0u8; count];
            let mut q_lens = [0usize; 2];
            {
                let q_bufs: [&mut [u8]; 2] = [&mut q0, &mut q1];
                for i in 0..count {
                    let off = i * 4;
                    let p1_bits = u32::from_le_bytes([
                        p1_s[off],
                        p1_s[off + 1],
                        p1_s[off + 2],
                        p1_s[off + 3],
                    ]);
                    let exp = ((p1_bits >> 23) & 0xFF) as usize;
                    let entry = k_table[exp];
                    let k = (entry & 0x7F) as u32;
                    let ctx = (entry >> 7) as usize;

                    let oc = float_to_ordered_u32(u32::from_le_bytes([
                        cur_s[off],
                        cur_s[off + 1],
                        cur_s[off + 2],
                        cur_s[off + 3],
                    ]));
                    let op1 = float_to_ordered_u32(p1_bits);
                    let pred = match (mdf2_mode, p2_s) {
                        (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, Some(p2)) if alpha_flag > 0 => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(apply_alpha_i32(
                                op1.wrapping_sub(op2) as i32,
                                alpha_flag,
                            ))
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_HALF, Some(p2)) => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(((op1.wrapping_sub(op2) as i32) >> 1) as u32)
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_FULL, Some(p2)) => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(op1.wrapping_sub(op2))
                        }
                        _ => op1,
                    };
                    let zz = zigzag_encode_i32(oc.wrapping_sub(pred) as i32);
                    let q = zz >> k;
                    let qb = if q >= 255 {
                        ovf_raw.extend_from_slice(&q.to_le_bytes());
                        ovf_count += 1;
                        255u8
                    } else {
                        q as u8
                    };
                    let q_idx = q_lens[ctx];
                    q_bufs[ctx][q_idx] = qb;
                    q_lens[ctx] = q_idx + 1;

                    let rem = (zz as u64) & ((1u64 << k) - 1);
                    bit_buf |= rem << bit_cnt;
                    bit_cnt += k;
                    if bit_cnt >= 32 {
                        rem_bytes.extend_from_slice(&(bit_buf as u32).to_le_bytes());
                        bit_buf >>= 32;
                        bit_cnt -= 32;
                    }
                }
            }
            while bit_cnt > 0 {
                rem_bytes.push(bit_buf as u8);
                bit_buf >>= 8;
                bit_cnt = bit_cnt.saturating_sub(8);
            }
            pack_mdf2_v2_chunk_dual(&q0[..q_lens[0]], &q1[..q_lens[1]], &rem_bytes, &ovf_raw, ovf_count)
        } else {
            let mut q_buf = vec![0u8; count];
            for (i, q_slot) in q_buf.iter_mut().enumerate() {
                let off = i * 4;
                let p1_bits =
                    u32::from_le_bytes([p1_s[off], p1_s[off + 1], p1_s[off + 2], p1_s[off + 3]]);
                let exp = ((p1_bits >> 23) & 0xFF) as usize;
                let k = (k_table[exp] & 0x7F) as u32;

                let oc = float_to_ordered_u32(u32::from_le_bytes([
                    cur_s[off],
                    cur_s[off + 1],
                    cur_s[off + 2],
                    cur_s[off + 3],
                ]));
                let op1 = float_to_ordered_u32(p1_bits);
                let pred = match (mdf2_mode, p2_s) {
                    (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, Some(p2)) if alpha_flag > 0 => {
                        let op2 = float_to_ordered_u32(u32::from_le_bytes([
                            p2[off],
                            p2[off + 1],
                            p2[off + 2],
                            p2[off + 3],
                        ]));
                        op1.wrapping_add(apply_alpha_i32(op1.wrapping_sub(op2) as i32, alpha_flag))
                    }
                    (MDF2_MODE_EXP_RICE_TRAJ_HALF, Some(p2)) => {
                        let op2 = float_to_ordered_u32(u32::from_le_bytes([
                            p2[off],
                            p2[off + 1],
                            p2[off + 2],
                            p2[off + 3],
                        ]));
                        op1.wrapping_add(((op1.wrapping_sub(op2) as i32) >> 1) as u32)
                    }
                    (MDF2_MODE_EXP_RICE_TRAJ_FULL, Some(p2)) => {
                        let op2 = float_to_ordered_u32(u32::from_le_bytes([
                            p2[off],
                            p2[off + 1],
                            p2[off + 2],
                            p2[off + 3],
                        ]));
                        op1.wrapping_add(op1.wrapping_sub(op2))
                    }
                    _ => op1,
                };
                let zz = zigzag_encode_i32(oc.wrapping_sub(pred) as i32);
                let q = zz >> k;
                if q >= 255 {
                    *q_slot = 255;
                    ovf_raw.extend_from_slice(&q.to_le_bytes());
                    ovf_count += 1;
                } else {
                    *q_slot = q as u8;
                }
                let rem = (zz as u64) & ((1u64 << k) - 1);
                bit_buf |= rem << bit_cnt;
                bit_cnt += k;
                if bit_cnt >= 32 {
                    rem_bytes.extend_from_slice(&(bit_buf as u32).to_le_bytes());
                    bit_buf >>= 32;
                    bit_cnt -= 32;
                }
            }
            while bit_cnt > 0 {
                rem_bytes.push(bit_buf as u8);
                bit_buf >>= 8;
                bit_cnt = bit_cnt.saturating_sub(8);
            }
            pack_mdf2_v2_chunk(&q_buf, &rem_bytes, &ovf_raw, ovf_count)
        }
    };

    let chunks: Result<Vec<Vec<u8>>> = if current.len() >= PARALLEL_THRESHOLD {
        (0..num_chunks).into_par_iter().map(encode_chunk).collect()
    } else {
        (0..num_chunks).map(encode_chunk).collect()
    };
    assemble_mdf2_v2_frame(mdf2_mode, flags, k_table, chunks?)
}

/// Decompress an `MDF2` v2 chunk-parallel Exponent-Conditioned Rice+rANS or FP16-rANS frame.
fn decompress_mdf2_v2_frame(
    framed: &[u8],
    dtype: DType,
    original_size: usize,
    previous: Option<&[u8]>,
    prev2: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let mode_tag = framed[5];
    let table_len = if framed[6] == 0 {
        256usize
    } else {
        framed[6] as usize
    };
    let flags = framed[7];
    let alpha_flag = flags & 0x0F;
    let dual_ctx = (flags & MDF2_FLAG_DUAL_CTX) != 0;
    let chunk_elems =
        u32::from_le_bytes([framed[8], framed[9], framed[10], framed[11]]) as usize;
    let num_chunks =
        u32::from_le_bytes([framed[12], framed[13], framed[14], framed[15]]) as usize;

    let elem_size = match dtype {
        DType::BFloat16 | DType::Float16 => 2usize,
        DType::Float32 => 4usize,
        _ => {
            return Err(MithrilError::Decompression(format!(
                "Unsupported dtype {dtype:?} for MDF2 v2 frame"
            )))
        }
    };
    if original_size % elem_size != 0 || chunk_elems == 0 {
        return Err(MithrilError::Decompression("Invalid MDF2 v2 header".into()));
    }
    let n = original_size / elem_size;
    if num_chunks != n.div_ceil(chunk_elems) {
        return Err(MithrilError::Decompression(
            "MDF2 v2 chunk count mismatch".into(),
        ));
    }

    let mut cursor = 16usize;
    if cursor + table_len + num_chunks * 4 > framed.len() {
        return Err(MithrilError::Decompression(
            "Truncated MDF2 v2 header tables".into(),
        ));
    }
    let k_table = &framed[cursor..cursor + table_len];
    cursor += table_len;

    let mut chunk_slices: Vec<&[u8]> = Vec::with_capacity(num_chunks);
    let mut clens = Vec::with_capacity(num_chunks);
    for c in 0..num_chunks {
        let off = cursor + c * 4;
        clens.push(u32::from_le_bytes(framed[off..off + 4].try_into().unwrap()) as usize);
    }
    cursor += num_chunks * 4;
    for clen in clens {
        let end = cursor + clen;
        if end > framed.len() {
            return Err(MithrilError::Decompression(
                "Truncated MDF2 v2 chunk payload".into(),
            ));
        }
        chunk_slices.push(&framed[cursor..end]);
        cursor = end;
    }

    struct ParsedMdf2Chunk<'a> {
        q_is_rans: bool,
        q_src: &'a [u8],
        rem_bytes: &'a [u8],
        ovf_count: usize,
        ovf_is_zstd: bool,
        ovf_src: &'a [u8],
    }

    #[inline(always)]
    fn parse_chunk(chunk: &[u8]) -> Result<ParsedMdf2Chunk<'_>> {
        if chunk.len() < 16 {
            return Err(MithrilError::Decompression(
                "Truncated MDF2 v2 chunk header".into(),
            ));
        }
        let q_hdr = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let q_is_rans = (q_hdr & MDF2_CHUNK_FLAG_Q_RANS) != 0;
        let q_len = (q_hdr & !MDF2_CHUNK_FLAG_Q_RANS) as usize;
        let rem_len = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
        let ovf_count = u32::from_le_bytes(chunk[8..12].try_into().unwrap()) as usize;
        let ovf_hdr = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
        let ovf_is_zstd = (ovf_hdr & MDF2_CHUNK_FLAG_OVF_ZSTD) != 0;
        let ovf_len = (ovf_hdr & !MDF2_CHUNK_FLAG_OVF_ZSTD) as usize;

        let q_start = 16;
        let rem_start = q_start + q_len;
        let ovf_start = rem_start + rem_len;
        let ovf_end = ovf_start + ovf_len;
        if ovf_end > chunk.len() {
            return Err(MithrilError::Decompression(
                "Truncated MDF2 v2 chunk streams".into(),
            ));
        }
        Ok(ParsedMdf2Chunk {
            q_is_rans,
            q_src: &chunk[q_start..rem_start],
            rem_bytes: &chunk[rem_start..ovf_start],
            ovf_count,
            ovf_is_zstd,
            ovf_src: &chunk[ovf_start..ovf_end],
        })
    }

    let mut out = vec![0u8; original_size];

    if mode_tag == MDF2_MODE_FP16_STANDALONE {
        let decode_fp16_chunk = |dst: &mut [u8], chunk: &[u8]| -> Result<()> {
            let count = dst.len() / 2;
            let pc = parse_chunk(chunk)?;
            let mut exp_buf = vec![0u8; count];
            if pc.q_is_rans {
                crate::rans::decompress_stripe_into(pc.q_src, &mut exp_buf)?;
            } else {
                if pc.q_src.len() != count {
                    return Err(MithrilError::Decompression(
                        "Invalid MDF2 v2 FP16 exp length".into(),
                    ));
                }
                exp_buf.copy_from_slice(pc.q_src);
            }

            let mut bit_buf: u64 = 0;
            let mut bit_cnt: u32 = 0;
            let mut rem_pos = 0usize;
            let rem_len = pc.rem_bytes.len();
            for (i, &exp_byte) in exp_buf.iter().enumerate() {
                if bit_cnt < 11 {
                    if rem_pos + 4 <= rem_len {
                        let w = u32::from_le_bytes([
                            pc.rem_bytes[rem_pos],
                            pc.rem_bytes[rem_pos + 1],
                            pc.rem_bytes[rem_pos + 2],
                            pc.rem_bytes[rem_pos + 3],
                        ]) as u64;
                        bit_buf |= w << bit_cnt;
                        bit_cnt += 32;
                        rem_pos += 4;
                    } else {
                        while bit_cnt < 11 && rem_pos < rem_len {
                            bit_buf |= (pc.rem_bytes[rem_pos] as u64) << bit_cnt;
                            bit_cnt += 8;
                            rem_pos += 1;
                        }
                    }
                }
                let v = bit_buf & 0x7FF;
                bit_buf >>= 11;
                bit_cnt -= 11;
                let sign = ((v >> 10) & 1) as u16;
                let mant = (v & 0x03FF) as u16;
                let exp = (exp_byte as u16) & 0x1F;
                let bits = (sign << 15) | (exp << 10) | mant;
                let bytes = bits.to_le_bytes();
                let off = i * 2;
                dst[off] = bytes[0];
                dst[off + 1] = bytes[1];
            }
            Ok(())
        };

        if original_size >= PARALLEL_THRESHOLD {
            out.par_chunks_mut(chunk_elems * 2)
                .zip(chunk_slices.par_iter())
                .try_for_each(|(dst, &ch)| decode_fp16_chunk(dst, ch))?;
        } else {
            for (dst, &ch) in out.chunks_mut(chunk_elems * 2).zip(chunk_slices.iter()) {
                decode_fp16_chunk(dst, ch)?;
            }
        }
        return Ok(out);
    }

    let prev = previous.ok_or_else(|| {
        MithrilError::Decompression("Reference checkpoint required for MDF2 v2 delta".into())
    })?;
    if prev.len() != original_size {
        return Err(MithrilError::Decompression(
            "Previous checkpoint size mismatch for MDF2 v2".into(),
        ));
    }
    let needs_prev2 = mode_tag == MDF2_MODE_EXP_RICE_TRAJ_HALF
        || mode_tag == MDF2_MODE_EXP_RICE_TRAJ_FULL
        || (mode_tag == MDF2_MODE_EXP_RICE_TRAJ_ALPHA && alpha_flag > 0);
    if needs_prev2 && !prev2.is_some_and(|p2| p2.len() == original_size) {
        return Err(MithrilError::Decompression(
            "Second reference checkpoint (t-2) required for MDF2 v2 trajectory".into(),
        ));
    }

    #[inline]
    fn decode_dual_q(q_src: &[u8], total_count: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        if q_src.len() < 12 {
            return Err(MithrilError::Decompression(
                "Truncated MDF2 v2 dual-ctx header".into(),
            ));
        }
        let q0_count = u32::from_le_bytes(q_src[0..4].try_into().unwrap()) as usize;
        if q0_count > total_count {
            return Err(MithrilError::Decompression(
                "Invalid MDF2 v2 dual-ctx q0_count".into(),
            ));
        }
        let q1_count = total_count - q0_count;
        let q0_hdr = u32::from_le_bytes(q_src[4..8].try_into().unwrap());
        let q1_hdr = u32::from_le_bytes(q_src[8..12].try_into().unwrap());
        let q0_rans = (q0_hdr & MDF2_CHUNK_FLAG_Q_RANS) != 0;
        let q1_rans = (q1_hdr & MDF2_CHUNK_FLAG_Q_RANS) != 0;
        let q0_len = (q0_hdr & !MDF2_CHUNK_FLAG_Q_RANS) as usize;
        let q1_len = (q1_hdr & !MDF2_CHUNK_FLAG_Q_RANS) as usize;
        if 12 + q0_len + q1_len > q_src.len() {
            return Err(MithrilError::Decompression(
                "Truncated MDF2 v2 dual-ctx payloads".into(),
            ));
        }
        let q0_src = &q_src[12..12 + q0_len];
        let q1_src = &q_src[12 + q0_len..12 + q0_len + q1_len];
        let mut q0 = vec![0u8; q0_count];
        let mut q1 = vec![0u8; q1_count];
        if q0_rans {
            crate::rans::decompress_stripe_into(q0_src, &mut q0)?;
        } else {
            if q0_src.len() != q0_count {
                return Err(MithrilError::Decompression("Invalid MDF2 v2 raw q0".into()));
            }
            q0.copy_from_slice(q0_src);
        }
        if q1_rans {
            crate::rans::decompress_stripe_into(q1_src, &mut q1)?;
        } else {
            if q1_src.len() != q1_count {
                return Err(MithrilError::Decompression("Invalid MDF2 v2 raw q1".into()));
            }
            q1.copy_from_slice(q1_src);
        }
        Ok((q0, q1))
    }

    match elem_size {
        2 => {
            let is_fp16 = dtype == DType::Float16;
            let expected_table = if is_fp16 { 32 } else { 256 };
            if k_table.len() != expected_table {
                return Err(MithrilError::Decompression(
                    "Invalid MDF2 v2 u16 k_table length".into(),
                ));
            }
            let decode_u16_chunk = |cidx: usize, dst: &mut [u8], chunk: &[u8]| -> Result<()> {
                let count = dst.len() / 2;
                let b_off = cidx * chunk_elems * 2;
                let p1_s = &prev[b_off..b_off + dst.len()];
                let p2_s = prev2.map(|p2| &p2[b_off..b_off + dst.len()]);

                let pc = parse_chunk(chunk)?;
                let (q0_buf, q1_buf) = if dual_ctx {
                    decode_dual_q(pc.q_src, count)?
                } else {
                    let mut q_buf = vec![0u8; count];
                    if pc.q_is_rans {
                        crate::rans::decompress_stripe_into(pc.q_src, &mut q_buf)?;
                    } else {
                        if pc.q_src.len() != count {
                            return Err(MithrilError::Decompression(
                                "Invalid MDF2 v2 raw q_buf length".into(),
                            ));
                        }
                        q_buf.copy_from_slice(pc.q_src);
                    }
                    (q_buf, Vec::new())
                };

                let ovf_decoded: std::borrow::Cow<'_, [u8]> = if pc.ovf_count == 0 {
                    std::borrow::Cow::Borrowed(&[])
                } else if pc.ovf_is_zstd {
                    let dec = zstd::bulk::decompress(pc.ovf_src, pc.ovf_count * 2)
                        .map_err(|e| MithrilError::Decompression(e.to_string()))?;
                    std::borrow::Cow::Owned(dec)
                } else {
                    std::borrow::Cow::Borrowed(pc.ovf_src)
                };
                if ovf_decoded.len() != pc.ovf_count * 2 {
                    return Err(MithrilError::Decompression(
                        "Invalid MDF2 v2 u16 overflow length".into(),
                    ));
                }
                let ovf_ref = ovf_decoded.as_ref();

                let mut bit_buf: u64 = 0;
                let mut bit_cnt: u32 = 0;
                let mut rem_pos = 0usize;
                let rem_bytes = pc.rem_bytes;
                let rem_len = rem_bytes.len();
                let mut ovf_idx = 0usize;
                let mut q_pos = [0usize; 2];
                let q_slices: [&[u8]; 2] = [&q0_buf, &q1_buf];

                for i in 0..count {
                    let off = i * 2;
                    let p1_bits = u16::from_le_bytes([p1_s[off], p1_s[off + 1]]);
                    let exp = if is_fp16 {
                        ((p1_bits >> 10) & 0x1F) as usize
                    } else {
                        ((p1_bits >> 7) & 0xFF) as usize
                    };
                    let entry = k_table[exp];
                    let k = (entry & 0x7F) as u32;
                    let qb = if dual_ctx {
                        let ctx = (entry >> 7) as usize;
                        let p = q_pos[ctx];
                        q_pos[ctx] = p + 1;
                        q_slices[ctx][p]
                    } else {
                        q_slices[0][i]
                    };
                    let q = if qb < 255 {
                        qb as u16
                    } else {
                        let o = ovf_idx * 2;
                        ovf_idx += 1;
                        u16::from_le_bytes([ovf_ref[o], ovf_ref[o + 1]])
                    };
                    // Branchless k extraction with hoisted 24-bit refill guard!
                    if bit_cnt < 24 {
                        if rem_pos + 4 <= rem_len {
                            let w = u32::from_le_bytes([
                                rem_bytes[rem_pos],
                                rem_bytes[rem_pos + 1],
                                rem_bytes[rem_pos + 2],
                                rem_bytes[rem_pos + 3],
                            ]) as u64;
                            bit_buf |= w << bit_cnt;
                            bit_cnt += 32;
                            rem_pos += 4;
                        } else {
                            while bit_cnt < 24 && rem_pos < rem_len {
                                bit_buf |= (rem_bytes[rem_pos] as u64) << bit_cnt;
                                bit_cnt += 8;
                                rem_pos += 1;
                            }
                        }
                    }
                    let rem = (bit_buf & ((1u64 << k) - 1)) as u16;
                    bit_buf >>= k;
                    bit_cnt = bit_cnt.saturating_sub(k);

                    let zz = (q << k) | rem;
                    let res = zigzag_decode_u16(zz) as u16;
                    let op1 = float_to_ordered_u16(p1_bits);
                    let pred = match (mode_tag, p2_s) {
                        (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, Some(p2)) if alpha_flag > 0 => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(apply_alpha_i16(
                                op1.wrapping_sub(op2) as i16,
                                alpha_flag,
                            ))
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_HALF, Some(p2)) => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(((op1.wrapping_sub(op2) as i16) >> 1) as u16)
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_FULL, Some(p2)) => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(op1.wrapping_sub(op2))
                        }
                        _ => op1,
                    };
                    let bytes = ordered_to_float_u16(pred.wrapping_add(res)).to_le_bytes();
                    dst[off] = bytes[0];
                    dst[off + 1] = bytes[1];
                }
                Ok(())
            };

            if original_size >= PARALLEL_THRESHOLD {
                out.par_chunks_mut(chunk_elems * 2)
                    .zip(chunk_slices.par_iter())
                    .enumerate()
                    .try_for_each(|(cidx, (dst, &ch))| decode_u16_chunk(cidx, dst, ch))?;
            } else {
                for (cidx, (dst, &ch)) in out
                    .chunks_mut(chunk_elems * 2)
                    .zip(chunk_slices.iter())
                    .enumerate()
                {
                    decode_u16_chunk(cidx, dst, ch)?;
                }
            }
        }
        4 => {
            if k_table.len() != 256 {
                return Err(MithrilError::Decompression(
                    "Invalid MDF2 v2 u32 k_table length".into(),
                ));
            }
            let decode_u32_chunk = |cidx: usize, dst: &mut [u8], chunk: &[u8]| -> Result<()> {
                let count = dst.len() / 4;
                let b_off = cidx * chunk_elems * 4;
                let p1_s = &prev[b_off..b_off + dst.len()];
                let p2_s = prev2.map(|p2| &p2[b_off..b_off + dst.len()]);

                let pc = parse_chunk(chunk)?;
                let (q0_buf, q1_buf) = if dual_ctx {
                    decode_dual_q(pc.q_src, count)?
                } else {
                    let mut q_buf = vec![0u8; count];
                    if pc.q_is_rans {
                        crate::rans::decompress_stripe_into(pc.q_src, &mut q_buf)?;
                    } else {
                        if pc.q_src.len() != count {
                            return Err(MithrilError::Decompression(
                                "Invalid MDF2 v2 raw q_buf length".into(),
                            ));
                        }
                        q_buf.copy_from_slice(pc.q_src);
                    }
                    (q_buf, Vec::new())
                };

                let ovf_decoded: std::borrow::Cow<'_, [u8]> = if pc.ovf_count == 0 {
                    std::borrow::Cow::Borrowed(&[])
                } else if pc.ovf_is_zstd {
                    let dec = zstd::bulk::decompress(pc.ovf_src, pc.ovf_count * 4)
                        .map_err(|e| MithrilError::Decompression(e.to_string()))?;
                    std::borrow::Cow::Owned(dec)
                } else {
                    std::borrow::Cow::Borrowed(pc.ovf_src)
                };
                if ovf_decoded.len() != pc.ovf_count * 4 {
                    return Err(MithrilError::Decompression(
                        "Invalid MDF2 v2 u32 overflow length".into(),
                    ));
                }
                let ovf_ref = ovf_decoded.as_ref();

                let mut bit_buf: u64 = 0;
                let mut bit_cnt: u32 = 0;
                let mut rem_pos = 0usize;
                let rem_bytes = pc.rem_bytes;
                let rem_len = rem_bytes.len();
                let mut ovf_idx = 0usize;
                let mut q_pos = [0usize; 2];
                let q_slices: [&[u8]; 2] = [&q0_buf, &q1_buf];

                for i in 0..count {
                    let off = i * 4;
                    let p1_bits = u32::from_le_bytes([
                        p1_s[off],
                        p1_s[off + 1],
                        p1_s[off + 2],
                        p1_s[off + 3],
                    ]);
                    let exp = ((p1_bits >> 23) & 0xFF) as usize;
                    let entry = k_table[exp];
                    let k = (entry & 0x7F) as u32;
                    let qb = if dual_ctx {
                        let ctx = (entry >> 7) as usize;
                        let p = q_pos[ctx];
                        q_pos[ctx] = p + 1;
                        q_slices[ctx][p]
                    } else {
                        q_slices[0][i]
                    };
                    let q = if qb < 255 {
                        qb as u32
                    } else {
                        let o = ovf_idx * 4;
                        ovf_idx += 1;
                        u32::from_le_bytes([
                            ovf_ref[o],
                            ovf_ref[o + 1],
                            ovf_ref[o + 2],
                            ovf_ref[o + 3],
                        ])
                    };
                    if bit_cnt < 24 {
                        if rem_pos + 4 <= rem_len {
                            let w = u32::from_le_bytes([
                                rem_bytes[rem_pos],
                                rem_bytes[rem_pos + 1],
                                rem_bytes[rem_pos + 2],
                                rem_bytes[rem_pos + 3],
                            ]) as u64;
                            bit_buf |= w << bit_cnt;
                            bit_cnt += 32;
                            rem_pos += 4;
                        } else {
                            while bit_cnt < 24 && rem_pos < rem_len {
                                bit_buf |= (rem_bytes[rem_pos] as u64) << bit_cnt;
                                bit_cnt += 8;
                                rem_pos += 1;
                            }
                        }
                    }
                    let rem = (bit_buf & ((1u64 << k) - 1)) as u32;
                    bit_buf >>= k;
                    bit_cnt = bit_cnt.saturating_sub(k);

                    let zz = (q << k) | rem;
                    let res = zigzag_decode_u32(zz) as u32;
                    let op1 = float_to_ordered_u32(p1_bits);
                    let pred = match (mode_tag, p2_s) {
                        (MDF2_MODE_EXP_RICE_TRAJ_ALPHA, Some(p2)) if alpha_flag > 0 => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(apply_alpha_i32(
                                op1.wrapping_sub(op2) as i32,
                                alpha_flag,
                            ))
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_HALF, Some(p2)) => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(((op1.wrapping_sub(op2) as i32) >> 1) as u32)
                        }
                        (MDF2_MODE_EXP_RICE_TRAJ_FULL, Some(p2)) => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(op1.wrapping_sub(op2))
                        }
                        _ => op1,
                    };
                    let bytes = ordered_to_float_u32(pred.wrapping_add(res)).to_le_bytes();
                    dst[off..off + 4].copy_from_slice(&bytes);
                }
                Ok(())
            };

            if original_size >= PARALLEL_THRESHOLD {
                out.par_chunks_mut(chunk_elems * 4)
                    .zip(chunk_slices.par_iter())
                    .enumerate()
                    .try_for_each(|(cidx, (dst, &ch))| decode_u32_chunk(cidx, dst, ch))?;
            } else {
                for (cidx, (dst, &ch)) in out
                    .chunks_mut(chunk_elems * 4)
                    .zip(chunk_slices.iter())
                    .enumerate()
                {
                    decode_u32_chunk(cidx, dst, ch)?;
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(out)
}

/// Decompress an `MDF2` bit-packed structured frame back to exact original bytes (100% lossless).
fn decompress_mdf2_frame(
    framed: &[u8],
    dtype: DType,
    original_size: usize,
    previous: Option<&[u8]>,
    prev2: Option<&[u8]>,
) -> Result<Vec<u8>> {
    if framed.len() < 16 || &framed[0..4] != BITPACK_FRAME_MAGIC {
        return Err(MithrilError::Decompression(
            "Invalid MDF2 frame magic".into(),
        ));
    }
    if framed[4] == MDF2_VERSION_EXP_RICE {
        return decompress_mdf2_v2_frame(framed, dtype, original_size, previous, prev2);
    }
    if framed[4] != STRUCTURED_FRAME_VERSION {
        return Err(MithrilError::Decompression(format!(
            "Unsupported MDF2 frame version: {}",
            framed[4]
        )));
    }

    let mode_tag = framed[5];
    let k_bits = framed[6] as usize;
    let flags = framed[7];
    let stripe_size =
        u32::from_le_bytes([framed[8], framed[9], framed[10], framed[11]]) as usize;
    let overflow_count =
        u32::from_le_bytes([framed[12], framed[13], framed[14], framed[15]]) as usize;

    let elem_size = match dtype {
        DType::BFloat16 | DType::Float16 => 2usize,
        DType::Float32 => 4usize,
        _ => {
            return Err(MithrilError::Decompression(format!(
                "Unsupported dtype {dtype:?} for MDF2 frame"
            )))
        }
    };
    if original_size % elem_size != 0 || k_bits == 0 || k_bits > 31 || stripe_size == 0 {
        return Err(MithrilError::Decompression("Invalid MDF2 header".into()));
    }
    let n = original_size / elem_size;
    let mut cursor = 16usize;

    // 1. Decode q_plane / exp_plane
    let q_plane: std::borrow::Cow<'_, [u8]> = if (flags & MDF2_FLAG_Q_COMPRESSED) == 0 {
        if cursor + 4 > framed.len() {
            return Err(MithrilError::Decompression("Truncated MDF2 raw q_plane".into()));
        }
        let len = u32::from_le_bytes(framed[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        let end = cursor + len;
        if end > framed.len() || len != n {
            return Err(MithrilError::Decompression("Invalid MDF2 raw q_plane length".into()));
        }
        let s = &framed[cursor..end];
        cursor = end;
        std::borrow::Cow::Borrowed(s)
    } else {
        if cursor + 4 > framed.len() {
            return Err(MithrilError::Decompression("Truncated MDF2 stripe count".into()));
        }
        let num_stripes =
            u32::from_le_bytes(framed[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if num_stripes != n.div_ceil(stripe_size) {
            return Err(MithrilError::Decompression("MDF2 stripe count mismatch".into()));
        }
        let table_bytes = num_stripes * 4;
        if cursor + table_bytes > framed.len() {
            return Err(MithrilError::Decompression("Truncated MDF2 stripe table".into()));
        }
        let mut slens = Vec::with_capacity(num_stripes);
        for s in 0..num_stripes {
            let off = cursor + s * 4;
            slens.push(u32::from_le_bytes(framed[off..off + 4].try_into().unwrap()) as usize);
        }
        cursor += table_bytes;
        let mut slices = Vec::with_capacity(num_stripes);
        for slen in slens {
            let end = cursor + slen;
            if end > framed.len() {
                return Err(MithrilError::Decompression("Truncated MDF2 stripe payload".into()));
            }
            slices.push(&framed[cursor..end]);
            cursor = end;
        }
        let mut decoded = vec![0u8; n];
        decoded
            .par_chunks_mut(stripe_size)
            .zip(slices.par_iter())
            .try_for_each(|(dst, src)| {
                let written = zstd::bulk::decompress_to_buffer(src, dst)
                    .map_err(|e| MithrilError::Decompression(e.to_string()))?;
                if written != dst.len() {
                    return Err(MithrilError::Decompression("MDF2 stripe size mismatch".into()));
                }
                Ok(())
            })?;
        std::borrow::Cow::Owned(decoded)
    };

    // 2. Borrow rem_packed zero-copy
    if cursor + 4 > framed.len() {
        return Err(MithrilError::Decompression("Truncated MDF2 rem_packed len".into()));
    }
    let rem_len = u32::from_le_bytes(framed[cursor..cursor + 4].try_into().unwrap()) as usize;
    cursor += 4;
    let expected_rem = bitpack_byte_len(n, k_bits);
    if rem_len != expected_rem || cursor + rem_len > framed.len() {
        return Err(MithrilError::Decompression("Invalid MDF2 rem_packed payload".into()));
    }
    let rem_packed = &framed[cursor..cursor + rem_len];
    cursor += rem_len;

    // 3. Decode overflow table if present
    let ovf_bytes: std::borrow::Cow<'_, [u8]> = if overflow_count > 0 {
        if cursor + 4 > framed.len() {
            return Err(MithrilError::Decompression("Truncated MDF2 overflow len".into()));
        }
        let ovf_len = u32::from_le_bytes(framed[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if cursor + ovf_len > framed.len() {
            return Err(MithrilError::Decompression("Truncated MDF2 overflow payload".into()));
        }
        let slice = &framed[cursor..cursor + ovf_len];
        let expected_raw = overflow_count * elem_size;
        if (flags & MDF2_FLAG_OVF_COMPRESSED) != 0 {
            let decoded = zstd::bulk::decompress(slice, expected_raw)
                .map_err(|e| MithrilError::Decompression(e.to_string()))?;
            if decoded.len() != expected_raw {
                return Err(MithrilError::Decompression("MDF2 overflow size mismatch".into()));
            }
            std::borrow::Cow::Owned(decoded)
        } else {
            if slice.len() != expected_raw {
                return Err(MithrilError::Decompression("MDF2 raw overflow size mismatch".into()));
            }
            std::borrow::Cow::Borrowed(slice)
        }
    } else {
        std::borrow::Cow::Borrowed(&[])
    };

    let q_ref = q_plane.as_ref();
    let chunk_packed_bytes = (MDF2_CHUNK_ELEMS / 64) * k_bits * 8;

    // Mode 0: FP16 standalone true bit-plane split
    if mode_tag == MDF2_MODE_FP16_STANDALONE {
        let mut out = vec![0u8; original_size];
        let decode_chunk = |dst: &mut [u8], exp_c: &[u8], rem_c: &[u8]| {
            let count = exp_c.len();
            let full = count / 64;
            let mut vals = [0u64; 64];
            for blk in 0..full {
                let p_off = blk * k_bits * 8;
                unpack_block_64(&rem_c[p_off..p_off + k_bits * 8], k_bits, &mut vals);
                let base = blk * 64;
                for j in 0..64 {
                    let sign = ((vals[j] >> 10) & 1) as u16;
                    let mant = (vals[j] & 0x03FF) as u16;
                    let exp = exp_c[base + j] as u16;
                    let bits = (sign << 15) | (exp << 10) | mant;
                    let off = (base + j) * 2;
                    let b = bits.to_le_bytes();
                    dst[off] = b[0];
                    dst[off + 1] = b[1];
                }
            }
            let tail_start = full * 64;
            let tail_len = count - tail_start;
            if tail_len > 0 {
                let p_off = full * k_bits * 8;
                unpack_tail(&rem_c[p_off..], tail_len, k_bits, &mut vals[..tail_len]);
                for j in 0..tail_len {
                    let sign = ((vals[j] >> 10) & 1) as u16;
                    let mant = (vals[j] & 0x03FF) as u16;
                    let exp = exp_c[tail_start + j] as u16;
                    let bits = (sign << 15) | (exp << 10) | mant;
                    let off = (tail_start + j) * 2;
                    let b = bits.to_le_bytes();
                    dst[off] = b[0];
                    dst[off + 1] = b[1];
                }
            }
        };

        if original_size >= PARALLEL_THRESHOLD {
            out.par_chunks_mut(MDF2_CHUNK_ELEMS * 2)
                .enumerate()
                .for_each(|(cidx, dst)| {
                    let elem_off = cidx * MDF2_CHUNK_ELEMS;
                    let cnt = dst.len() / 2;
                    let rem_off = cidx * chunk_packed_bytes;
                    let rem_end = (rem_off + bitpack_byte_len(cnt, k_bits)).min(rem_packed.len());
                    decode_chunk(
                        dst,
                        &q_ref[elem_off..elem_off + cnt],
                        &rem_packed[rem_off..rem_end],
                    );
                });
        } else {
            decode_chunk(&mut out, q_ref, rem_packed);
        }
        return Ok(out);
    }

    // Rice-Split delta / trajectory modes (1, 2, 3)
    let prev = previous.ok_or_else(|| {
        MithrilError::Decompression("Reference checkpoint (t-1) required for MDF2 delta".into())
    })?;
    if prev.len() != original_size {
        return Err(MithrilError::Decompression("Previous size mismatch".into()));
    }
    if matches!(mode_tag, MDF2_MODE_RICE_TRAJ_HALF | MDF2_MODE_RICE_TRAJ_FULL)
        && prev2.map_or(true, |p2| p2.len() != original_size)
    {
        return Err(MithrilError::Decompression(
            "Second reference checkpoint (t-2) required for MDF2 trajectory".into(),
        ));
    }

    // Precompute per-chunk overflow prefix offsets so all chunks decode 100% in parallel!
    let num_chunks = n.div_ceil(MDF2_CHUNK_ELEMS);
    let mut chunk_ovf_offsets = vec![0usize; num_chunks];
    if overflow_count > 0 {
        let mut acc = 0usize;
        for (cidx, qc) in q_ref.chunks(MDF2_CHUNK_ELEMS).enumerate() {
            chunk_ovf_offsets[cidx] = acc;
            acc += qc.iter().filter(|&&b| b == 255).count();
        }
        if acc != overflow_count {
            return Err(MithrilError::Decompression(
                "MDF2 overflow escape count mismatch".into(),
            ));
        }
    }

    let mut out = vec![0u8; original_size];
    let ovf_ref = ovf_bytes.as_ref();

    match elem_size {
        2 => {
            let decode_chunk = |dst: &mut [u8],
                                qc: &[u8],
                                rc: &[u8],
                                p1_s: &[u8],
                                p2_s: Option<&[u8]>,
                                mut ovf_idx: usize| {
                let count = qc.len();
                let full = count / 64;
                let mut vals = [0u64; 64];
                let mut restore = |idx: usize, rem: u64, dst_buf: &mut [u8]| {
                    let qb = qc[idx];
                    let q = if qb < 255 {
                        qb as u16
                    } else {
                        let o = ovf_idx * 2;
                        ovf_idx += 1;
                        u16::from_le_bytes([ovf_ref[o], ovf_ref[o + 1]])
                    };
                    let zz = (q << k_bits) | (rem as u16);
                    let res = zigzag_decode_u16(zz) as u16;
                    let off = idx * 2;
                    let op1 = float_to_ordered_u16(u16::from_le_bytes([p1_s[off], p1_s[off + 1]]));
                    let pred = match (mode_tag, p2_s) {
                        (MDF2_MODE_RICE_TRAJ_HALF, Some(p2)) => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(((op1.wrapping_sub(op2) as i16) >> 1) as u16)
                        }
                        (MDF2_MODE_RICE_TRAJ_FULL, Some(p2)) => {
                            let op2 =
                                float_to_ordered_u16(u16::from_le_bytes([p2[off], p2[off + 1]]));
                            op1.wrapping_add(op1.wrapping_sub(op2))
                        }
                        _ => op1,
                    };
                    let bytes = ordered_to_float_u16(pred.wrapping_add(res)).to_le_bytes();
                    dst_buf[off] = bytes[0];
                    dst_buf[off + 1] = bytes[1];
                };

                for blk in 0..full {
                    let p_off = blk * k_bits * 8;
                    unpack_block_64(&rc[p_off..p_off + k_bits * 8], k_bits, &mut vals);
                    let base = blk * 64;
                    for (j, &rem) in vals.iter().enumerate() {
                        restore(base + j, rem, dst);
                    }
                }
                let tail_start = full * 64;
                let tail_len = count - tail_start;
                if tail_len > 0 {
                    let p_off = full * k_bits * 8;
                    unpack_tail(&rc[p_off..], tail_len, k_bits, &mut vals[..tail_len]);
                    for (j, &rem) in vals.iter().enumerate().take(tail_len) {
                        restore(tail_start + j, rem, dst);
                    }
                }
            };

            if original_size >= PARALLEL_THRESHOLD {
                out.par_chunks_mut(MDF2_CHUNK_ELEMS * 2)
                    .enumerate()
                    .for_each(|(cidx, dst)| {
                        let elem_off = cidx * MDF2_CHUNK_ELEMS;
                        let cnt = dst.len() / 2;
                        let byte_off = elem_off * 2;
                        let rem_off = cidx * chunk_packed_bytes;
                        let rem_end =
                            (rem_off + bitpack_byte_len(cnt, k_bits)).min(rem_packed.len());
                        decode_chunk(
                            dst,
                            &q_ref[elem_off..elem_off + cnt],
                            &rem_packed[rem_off..rem_end],
                            &prev[byte_off..byte_off + dst.len()],
                            prev2.map(|p2| &p2[byte_off..byte_off + dst.len()]),
                            chunk_ovf_offsets[cidx],
                        );
                    });
            } else {
                decode_chunk(&mut out, q_ref, rem_packed, prev, prev2, 0);
            }
        }
        4 => {
            let decode_chunk = |dst: &mut [u8],
                                qc: &[u8],
                                rc: &[u8],
                                p1_s: &[u8],
                                p2_s: Option<&[u8]>,
                                mut ovf_idx: usize| {
                let count = qc.len();
                let full = count / 64;
                let mut vals = [0u64; 64];
                let mut restore = |idx: usize, rem: u64, dst_buf: &mut [u8]| {
                    let qb = qc[idx];
                    let q = if qb < 255 {
                        qb as u32
                    } else {
                        let o = ovf_idx * 4;
                        ovf_idx += 1;
                        u32::from_le_bytes([
                            ovf_ref[o],
                            ovf_ref[o + 1],
                            ovf_ref[o + 2],
                            ovf_ref[o + 3],
                        ])
                    };
                    let zz = (q << k_bits) | (rem as u32);
                    let res = zigzag_decode_u32(zz) as u32;
                    let off = idx * 4;
                    let op1 = float_to_ordered_u32(u32::from_le_bytes([
                        p1_s[off],
                        p1_s[off + 1],
                        p1_s[off + 2],
                        p1_s[off + 3],
                    ]));
                    let pred = match (mode_tag, p2_s) {
                        (MDF2_MODE_RICE_TRAJ_HALF, Some(p2)) => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(((op1.wrapping_sub(op2) as i32) >> 1) as u32)
                        }
                        (MDF2_MODE_RICE_TRAJ_FULL, Some(p2)) => {
                            let op2 = float_to_ordered_u32(u32::from_le_bytes([
                                p2[off],
                                p2[off + 1],
                                p2[off + 2],
                                p2[off + 3],
                            ]));
                            op1.wrapping_add(op1.wrapping_sub(op2))
                        }
                        _ => op1,
                    };
                    let bytes = ordered_to_float_u32(pred.wrapping_add(res)).to_le_bytes();
                    dst_buf[off..off + 4].copy_from_slice(&bytes);
                };

                for blk in 0..full {
                    let p_off = blk * k_bits * 8;
                    unpack_block_64(&rc[p_off..p_off + k_bits * 8], k_bits, &mut vals);
                    let base = blk * 64;
                    for (j, &rem) in vals.iter().enumerate() {
                        restore(base + j, rem, dst);
                    }
                }
                let tail_start = full * 64;
                let tail_len = count - tail_start;
                if tail_len > 0 {
                    let p_off = full * k_bits * 8;
                    unpack_tail(&rc[p_off..], tail_len, k_bits, &mut vals[..tail_len]);
                    for (j, &rem) in vals.iter().enumerate().take(tail_len) {
                        restore(tail_start + j, rem, dst);
                    }
                }
            };

            if original_size >= PARALLEL_THRESHOLD {
                out.par_chunks_mut(MDF2_CHUNK_ELEMS * 4)
                    .enumerate()
                    .for_each(|(cidx, dst)| {
                        let elem_off = cidx * MDF2_CHUNK_ELEMS;
                        let cnt = dst.len() / 4;
                        let byte_off = elem_off * 4;
                        let rem_off = cidx * chunk_packed_bytes;
                        let rem_end =
                            (rem_off + bitpack_byte_len(cnt, k_bits)).min(rem_packed.len());
                        decode_chunk(
                            dst,
                            &q_ref[elem_off..elem_off + cnt],
                            &rem_packed[rem_off..rem_end],
                            &prev[byte_off..byte_off + dst.len()],
                            prev2.map(|p2| &p2[byte_off..byte_off + dst.len()]),
                            chunk_ovf_offsets[cidx],
                        );
                    });
            } else {
                decode_chunk(&mut out, q_ref, rem_packed, prev, prev2, 0);
            }
        }
        _ => unreachable!(),
    }

    Ok(out)
}

// =============================================================================
// DeltaCompressor: Reference-tracked delta compression
// =============================================================================

use crate::pipeline::{CheckpointCompressor, CompressionConfig};
use mithril_core::types::DType;
use mithril_core::Result;

/// A checkpoint signature for reference tracking.
///
/// Stores metadata about a checkpoint for delta encoding decisions.
#[derive(Debug, Clone)]
pub struct CheckpointSignature {
    /// Content hash of the checkpoint data.
    pub hash: u64,
    /// Size in bytes.
    pub size: usize,
    /// The raw checkpoint data (kept for delta encoding).
    data: Vec<u8>,
}

impl CheckpointSignature {
    /// Create a new signature from checkpoint data.
    #[must_use]
    pub fn from_data(data: &[u8]) -> Self {
        Self {
            hash: hash_bytes(data),
            size: data.len(),
            data: data.to_vec(),
        }
    }

    /// Get the checkpoint data.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Statistics from delta compression.
#[derive(Debug, Clone)]
pub struct DeltaStats {
    /// Original size in bytes.
    pub original_size: usize,
    /// Compressed size in bytes.
    pub compressed_size: usize,
    /// Compression ratio (original / compressed).
    pub ratio: f64,
    /// Sparsity of delta (fraction of zero bytes).
    pub sparsity: f64,
    /// Whether delta encoding was used.
    pub used_delta: bool,
    /// Reference checkpoint key (if delta was used).
    pub reference_key: Option<String>,
}

/// Delta compressor with automatic reference management.
///
/// Tracks previous checkpoints and automatically uses delta encoding
/// when beneficial. This is the high-level API for checkpoint compression
/// during training.
///
/// # Example
///
/// ```rust
/// use mithril_checkpoint::delta::DeltaCompressor;
/// use mithril_checkpoint::pipeline::CompressionConfig;
///
/// let mut compressor = DeltaCompressor::new(CompressionConfig::default());
///
/// // First checkpoint (no delta available)
/// let data_step1: Vec<u8> = (0..50000).map(|i| (i % 256) as u8).collect();
/// let (_, stats1) = compressor.compress_checkpoint("step_100", &data_step1).unwrap();
/// assert!(!stats1.used_delta);
///
/// // Second checkpoint with only 1% changed (uses delta from step_100)
/// let mut data_step2 = data_step1.clone();
/// for i in (0..data_step2.len()).step_by(100) {
///     data_step2[i] = data_step2[i].wrapping_add(1);
/// }
/// let (_, stats2) = compressor.compress_checkpoint("step_200", &data_step2).unwrap();
/// assert!(stats2.used_delta);
/// assert!(stats2.sparsity > 0.9);  // High sparsity due to delta
/// ```
pub struct DeltaCompressor {
    config: CompressionConfig,
    compressor: CheckpointCompressor,
    /// Delta encoding mode (Xor vs FloatOrderedZigZag).
    delta_encoding: DeltaEncoding,
    /// Whether to bypass zstd on high-entropy byte planes.
    entropy_bypass: bool,
    /// Reference store: ordered list of (key, signature) pairs.
    /// Linear search is faster than HashMap for small collections (max_references <= ~10).
    references: Vec<(String, CheckpointSignature)>,
    /// Most recent checkpoint key for automatic delta chaining.
    latest_key: Option<String>,
    /// Maximum number of references to keep (for memory management).
    max_references: usize,
}

/// Evict the oldest non-latest reference when at capacity.
///
/// This is called rarely (only when the reference store is full and a new
/// non-duplicate key is being inserted), so it's marked cold to keep the
/// hot `store_reference` path compact in the instruction cache.
#[cold]
#[inline(never)]
fn evict_oldest_reference(
    references: &mut Vec<(String, CheckpointSignature)>,
    latest_key: &Option<String>,
) {
    if let Some(pos) = references
        .iter()
        .position(|(k, _)| Some(k) != latest_key.as_ref())
    {
        references.remove(pos);
    }
}

impl DeltaCompressor {
    /// Create a new delta compressor with the given config.
    #[must_use]
    pub fn new(config: CompressionConfig) -> Self {
        Self {
            compressor: CheckpointCompressor::new(config.clone()),
            config,
            delta_encoding: DeltaEncoding::Xor,
            entropy_bypass: false,
            references: Vec::new(),
            latest_key: None,
            max_references: 2,
        }
    }

    /// Create a delta compressor optimized for dense ML training updates (AdamW/SGD).
    ///
    /// Uses order-preserving IEEE-754 ULP ZigZag delta encoding with fused byte-plane
    /// splitting and Shannon-entropy bypass for incompressible mantissa planes.
    #[must_use]
    pub fn for_training(config: CompressionConfig) -> Self {
        Self::new(config)
            .with_delta_encoding(DeltaEncoding::FloatOrderedZigZag)
            .with_entropy_bypass(true)
    }

    /// Configure the delta encoding strategy.
    #[must_use]
    pub fn with_delta_encoding(mut self, encoding: DeltaEncoding) -> Self {
        self.delta_encoding = encoding;
        self
    }

    /// Enable or disable Shannon-entropy bypass for high-entropy mantissa planes.
    #[must_use]
    pub fn with_entropy_bypass(mut self, enabled: bool) -> Self {
        self.entropy_bypass = enabled;
        self
    }

    /// Get the active delta encoding strategy.
    #[must_use]
    pub fn delta_encoding(&self) -> DeltaEncoding {
        self.delta_encoding
    }

    /// Check whether high-entropy plane bypass is enabled.
    #[must_use]
    pub fn entropy_bypass(&self) -> bool {
        self.entropy_bypass
    }

    /// Set the maximum number of references to keep.
    ///
    /// Older references are evicted when this limit is exceeded.
    #[must_use]
    pub fn with_max_references(mut self, max: usize) -> Self {
        self.max_references = max;
        self
    }

    /// Get the compression configuration.
    #[must_use]
    pub fn config(&self) -> &CompressionConfig {
        &self.config
    }

    /// Compress a checkpoint with automatic delta encoding.
    ///
    /// Uses the most recent stored checkpoint as the delta reference.
    /// The compressed checkpoint is stored for future delta encoding.
    ///
    /// # Arguments
    /// * `key` - Unique identifier for this checkpoint (e.g., "step_100")
    /// * `data` - Raw checkpoint bytes
    ///
    /// # Returns
    /// Tuple of (compressed_data, stats).
    pub fn compress_checkpoint(&mut self, key: &str, data: &[u8]) -> Result<(Vec<u8>, DeltaStats)> {
        self.compress_checkpoint_with_dtype(key, data, DType::BFloat16)
    }

    /// Compress a checkpoint with specified dtype.
    pub fn compress_checkpoint_with_dtype(
        &mut self,
        key: &str,
        data: &[u8],
        dtype: DType,
    ) -> Result<(Vec<u8>, DeltaStats)> {
        // Try to find a suitable reference
        let reference = self
            .latest_key
            .as_ref()
            .and_then(|k| self.find_reference(k));

        let (compressed, stats) = if let Some(ref_sig) = reference {
            // Check if sizes match (required for delta encoding)
            if ref_sig.size == data.len() {
                let (compressed, sparsity) =
                    if self.delta_encoding == DeltaEncoding::FloatOrderedZigZag
                        || self.entropy_bypass
                    {
                        let compressed = compress_structured_delta(
                            data,
                            Some(ref_sig.data()),
                            dtype,
                            self.delta_encoding,
                            self.config.zstd_level,
                            self.entropy_bypass,
                        )?;
                        // Estimate sparsity cheaply or report 0.0 when fused without extra pass
                        let sparsity = 0.0;
                        (compressed, sparsity)
                    } else {
                        // Legacy XOR path: compute delta once, reuse for sparsity and compression
                        let delta = DeltaEncoder::encode(data, Some(ref_sig.data()));
                        let sparsity = DeltaEncoder::sparsity(&delta);
                        let compressed = self.compressor.compress(&delta, dtype)?;
                        (compressed, sparsity)
                    };

                let stats = DeltaStats {
                    original_size: data.len(),
                    compressed_size: compressed.len(),
                    ratio: data.len() as f64 / compressed.len() as f64,
                    sparsity,
                    used_delta: true,
                    reference_key: self.latest_key.clone(),
                };

                (compressed, stats)
            } else {
                // Size mismatch, compress without delta
                self.compress_standalone(data, dtype)?
            }
        } else {
            // No reference available
            self.compress_standalone(data, dtype)?
        };

        // Store this checkpoint as a reference
        self.store_reference(key, data);

        Ok((compressed, stats))
    }

    /// Compress a checkpoint with a specific reference.
    ///
    /// Use this when you want explicit control over the delta reference.
    pub fn compress_with_reference(
        &mut self,
        key: &str,
        data: &[u8],
        reference_key: &str,
        dtype: DType,
    ) -> Result<(Vec<u8>, DeltaStats)> {
        let reference = self.find_reference(reference_key);

        let (compressed, stats) = if let Some(ref_sig) = reference {
            if ref_sig.size == data.len() {
                let (compressed, sparsity) =
                    if self.delta_encoding == DeltaEncoding::FloatOrderedZigZag
                        || self.entropy_bypass
                    {
                        let compressed = compress_structured_delta(
                            data,
                            Some(ref_sig.data()),
                            dtype,
                            self.delta_encoding,
                            self.config.zstd_level,
                            self.entropy_bypass,
                        )?;
                        (compressed, 0.0)
                    } else {
                        let delta = DeltaEncoder::encode(data, Some(ref_sig.data()));
                        let sparsity = DeltaEncoder::sparsity(&delta);
                        let compressed = self.compressor.compress(&delta, dtype)?;
                        (compressed, sparsity)
                    };

                let stats = DeltaStats {
                    original_size: data.len(),
                    compressed_size: compressed.len(),
                    ratio: data.len() as f64 / compressed.len() as f64,
                    sparsity,
                    used_delta: true,
                    reference_key: Some(reference_key.to_string()),
                };

                (compressed, stats)
            } else {
                self.compress_standalone(data, dtype)?
            }
        } else {
            self.compress_standalone(data, dtype)?
        };

        // Store this checkpoint
        self.store_reference(key, data);

        Ok((compressed, stats))
    }

    /// Decompress a checkpoint.
    ///
    /// # Arguments
    /// * `data` - Compressed checkpoint bytes
    /// * `original_size` - Expected decompressed size
    /// * `reference_key` - Key of reference checkpoint (if delta was used)
    /// * `dtype` - Data type of the tensor
    pub fn decompress_checkpoint(
        &self,
        data: &[u8],
        original_size: usize,
        reference_key: Option<&str>,
        dtype: DType,
    ) -> Result<Vec<u8>> {
        let reference = reference_key.and_then(|k| self.find_reference(k));

        self.compressor.decompress_with_delta(
            data,
            dtype,
            original_size,
            reference.map(|r| r.data()),
        )
    }

    /// Compress a checkpoint using 2-step ULPack adaptive trajectory prediction
    /// given two stored references (`reference_key = t-1`, `prev2_key = t-2`).
    pub fn compress_with_trajectory(
        &mut self,
        key: &str,
        data: &[u8],
        reference_key: &str,
        prev2_key: Option<&str>,
        dtype: DType,
    ) -> Result<(Vec<u8>, DeltaStats)> {
        let ref1 = self.find_reference(reference_key);
        let ref2 = prev2_key.and_then(|k| self.find_reference(k));

        let (compressed, stats) = if let Some(r1) = ref1 {
            if r1.size == data.len() {
                let p2 = ref2.filter(|r| r.size == data.len()).map(|r| r.data());
                let compressed = compress_structured_trajectory(
                    data,
                    r1.data(),
                    p2,
                    dtype,
                    self.config.zstd_level,
                    self.entropy_bypass,
                )?;
                let stats = DeltaStats {
                    original_size: data.len(),
                    compressed_size: compressed.len(),
                    ratio: data.len() as f64 / compressed.len() as f64,
                    sparsity: 0.0,
                    used_delta: true,
                    reference_key: Some(reference_key.to_string()),
                };
                (compressed, stats)
            } else {
                self.compress_standalone(data, dtype)?
            }
        } else {
            self.compress_standalone(data, dtype)?
        };

        self.store_reference(key, data);
        Ok((compressed, stats))
    }

    /// Decompress a checkpoint compressed with [`compress_with_trajectory`](Self::compress_with_trajectory).
    pub fn decompress_checkpoint_trajectory(
        &self,
        data: &[u8],
        original_size: usize,
        reference_key: Option<&str>,
        prev2_key: Option<&str>,
        dtype: DType,
    ) -> Result<Vec<u8>> {
        let ref1 = reference_key.and_then(|k| self.find_reference(k)).map(|r| r.data());
        let ref2 = prev2_key.and_then(|k| self.find_reference(k)).map(|r| r.data());
        if is_structured_frame(data) {
            decompress_structured_trajectory(data, dtype, original_size, ref1, ref2)
        } else {
            self.compressor
                .decompress_with_delta(data, dtype, original_size, ref1)
        }
    }

    /// Find a reference by key (linear search over Vec of tuples).
    fn find_reference(&self, key: &str) -> Option<&CheckpointSignature> {
        self.references
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Store a reference checkpoint for future delta encoding.
    pub fn store_reference(&mut self, key: &str, data: &[u8]) {
        let has_key = self.references.iter().any(|(k, _)| k == key);

        // Evict if at capacity (unless we're updating an existing key)
        if self.references.len() >= self.max_references && !has_key {
            evict_oldest_reference(&mut self.references, &self.latest_key);
        }

        let signature = CheckpointSignature::from_data(data);

        // Update existing or insert new
        if let Some(entry) = self.references.iter_mut().find(|(k, _)| k == key) {
            entry.1 = signature;
        } else {
            self.references.push((key.to_string(), signature));
        }
        self.latest_key = Some(key.to_string());
    }

    /// Get a stored reference by key.
    #[must_use]
    pub fn get_reference(&self, key: &str) -> Option<&CheckpointSignature> {
        self.find_reference(key)
    }

    /// Check if a reference exists.
    #[must_use]
    pub fn has_reference(&self, key: &str) -> bool {
        self.references.iter().any(|(k, _)| k == key)
    }

    /// Get the number of stored references.
    #[must_use]
    pub fn reference_count(&self) -> usize {
        self.references.len()
    }

    /// Clear all stored references.
    pub fn clear_references(&mut self) {
        self.references.clear();
        self.latest_key = None;
    }

    /// Get the latest reference key.
    #[must_use]
    pub fn latest_reference(&self) -> Option<&str> {
        self.latest_key.as_deref()
    }

    /// Compress without delta encoding.
    ///
    /// This is only called on the first checkpoint (before any reference is available)
    /// or when sizes don't match, so it's a cold path after warmup.
    #[cold]
    #[inline(never)]
    fn compress_standalone(&self, data: &[u8], dtype: DType) -> Result<(Vec<u8>, DeltaStats)> {
        let compressed = if self.entropy_bypass {
            compress_structured_delta(
                data,
                None,
                dtype,
                self.delta_encoding,
                self.config.zstd_level,
                true,
            )?
        } else {
            self.compressor.compress(data, dtype)?
        };

        let stats = DeltaStats {
            original_size: data.len(),
            compressed_size: compressed.len(),
            ratio: data.len() as f64 / compressed.len() as f64,
            sparsity: 0.0,
            used_delta: false,
            reference_key: None,
        };

        Ok((compressed, stats))
    }
}

impl Default for DeltaCompressor {
    fn default() -> Self {
        Self::new(CompressionConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_no_previous() {
        let data = vec![1, 2, 3, 4, 5];
        let encoded = DeltaEncoder::encode(&data, None);
        assert_eq!(encoded, data);
    }

    #[test]
    fn test_encode_with_previous() {
        let previous = vec![1, 2, 3, 4];
        let current = vec![1, 2, 5, 4]; // Byte 2 changed: 3 ^ 5 = 6

        let delta = DeltaEncoder::encode(&current, Some(&previous));
        assert_eq!(delta, vec![0, 0, 6, 0]);
    }

    #[test]
    fn test_decode() {
        let previous = vec![1, 2, 3, 4];
        let delta = vec![0, 0, 6, 0];

        let recovered = DeltaEncoder::decode(&delta, &previous);
        assert_eq!(recovered, vec![1, 2, 5, 4]);
    }

    #[test]
    fn test_roundtrip() {
        let previous = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let current = vec![10, 21, 30, 41, 50, 61, 70, 81];

        let delta = DeltaEncoder::encode(&current, Some(&previous));
        let recovered = DeltaEncoder::decode(&delta, &previous);

        assert_eq!(recovered, current, "Roundtrip must be bit-exact");
    }

    #[test]
    fn test_identical_data_produces_zeros() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let delta = DeltaEncoder::encode(&data, Some(&data));

        assert!(
            delta.iter().all(|&b| b == 0),
            "XOR of identical data should be all zeros"
        );
    }

    #[test]
    fn test_empty_data() {
        let empty: Vec<u8> = vec![];
        let delta = DeltaEncoder::encode(&empty, Some(&empty));
        assert!(delta.is_empty());

        let recovered = DeltaEncoder::decode(&delta, &empty);
        assert!(recovered.is_empty());
    }

    #[test]
    #[should_panic(expected = "Checkpoint sizes must match")]
    fn test_encode_size_mismatch() {
        let previous = vec![1, 2, 3];
        let current = vec![1, 2, 3, 4];
        let _ = DeltaEncoder::encode(&current, Some(&previous));
    }

    #[test]
    #[should_panic(expected = "Delta and previous sizes must match")]
    fn test_decode_size_mismatch() {
        let previous = vec![1, 2, 3];
        let delta = vec![0, 0, 0, 0];
        let _ = DeltaEncoder::decode(&delta, &previous);
    }

    #[test]
    fn test_sparsity_all_zeros() {
        let delta = vec![0, 0, 0, 0, 0];
        assert_eq!(DeltaEncoder::sparsity(&delta), 1.0);
    }

    #[test]
    fn test_sparsity_no_zeros() {
        let delta = vec![1, 2, 3, 4, 5];
        assert_eq!(DeltaEncoder::sparsity(&delta), 0.0);
    }

    #[test]
    fn test_sparsity_half_zeros() {
        let delta = vec![0, 1, 0, 2];
        assert_eq!(DeltaEncoder::sparsity(&delta), 0.5);
    }

    #[test]
    fn test_sparsity_empty() {
        let delta: Vec<u8> = vec![];
        assert_eq!(DeltaEncoder::sparsity(&delta), 1.0);
    }

    #[test]
    fn test_large_data_parallel() {
        // Test with data larger than PARALLEL_THRESHOLD
        let size = PARALLEL_THRESHOLD + 1000;
        let previous: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();
        let current: Vec<u8> = (0..size).map(|i| ((i + 1) % 256) as u8).collect();

        let delta = DeltaEncoder::encode(&current, Some(&previous));
        let recovered = DeltaEncoder::decode(&delta, &previous);

        assert_eq!(recovered, current, "Parallel roundtrip must be bit-exact");
    }

    #[test]
    fn test_realistic_checkpoint_simulation() {
        // Simulate realistic checkpoint: mostly unchanged, few bytes differ
        let size = 10000;
        let previous: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();

        // Change only 1% of bytes
        let mut current = previous.clone();
        for i in (0..size).step_by(100) {
            current[i] = current[i].wrapping_add(1);
        }

        let delta = DeltaEncoder::encode(&current, Some(&previous));
        let sparsity = DeltaEncoder::sparsity(&delta);

        // Should have ~99% zeros
        assert!(
            sparsity > 0.98,
            "Expected sparsity > 0.98, got {}",
            sparsity
        );

        // Verify roundtrip
        let recovered = DeltaEncoder::decode(&delta, &previous);
        assert_eq!(recovered, current);
    }

    // =========================================================================
    // DeltaCompressor tests
    // =========================================================================

    #[test]
    fn test_delta_compressor_first_checkpoint() {
        let mut compressor = DeltaCompressor::default();
        let data = vec![0u8; 10000];

        let (compressed, stats) = compressor.compress_checkpoint("step_100", &data).unwrap();

        assert!(!stats.used_delta);
        assert!(stats.reference_key.is_none());
        assert!(compressed.len() < data.len());
        assert_eq!(compressor.reference_count(), 1);
        assert!(compressor.has_reference("step_100"));
    }

    #[test]
    fn test_delta_compressor_second_checkpoint() {
        let mut compressor = DeltaCompressor::default();

        // First checkpoint
        let data1: Vec<u8> = (0..10000).map(|i| (i % 256) as u8).collect();
        let (_, stats1) = compressor.compress_checkpoint("step_100", &data1).unwrap();
        assert!(!stats1.used_delta);

        // Second checkpoint with small changes
        let mut data2 = data1.clone();
        data2[0] = 255;
        data2[100] = 255;

        let (_, stats2) = compressor.compress_checkpoint("step_200", &data2).unwrap();
        assert!(stats2.used_delta);
        assert_eq!(stats2.reference_key, Some("step_100".to_string()));
        assert!(stats2.ratio > stats1.ratio, "Delta should compress better");
    }

    #[test]
    fn test_delta_compressor_identical_checkpoints() {
        let mut compressor = DeltaCompressor::default();

        let data: Vec<u8> = (0..50000).map(|i| (i % 256) as u8).collect();

        // First checkpoint
        let (_, stats1) = compressor.compress_checkpoint("step_100", &data).unwrap();

        // Second identical checkpoint
        let (_, stats2) = compressor.compress_checkpoint("step_200", &data).unwrap();

        assert!(stats2.used_delta);
        assert!(
            stats2.sparsity > 0.99,
            "Identical data should have ~100% sparsity"
        );
        assert!(
            stats2.ratio > stats1.ratio * 5.0,
            "Identical data should compress 5x+ better with delta"
        );
    }

    #[test]
    fn test_delta_compressor_roundtrip() {
        let mut compressor = DeltaCompressor::default();

        // First checkpoint
        let data1: Vec<u8> = (0..10000).map(|i| (i % 256) as u8).collect();
        let (compressed1, _) = compressor.compress_checkpoint("step_100", &data1).unwrap();

        // Decompress without delta
        let decompressed1 = compressor
            .decompress_checkpoint(&compressed1, data1.len(), None, DType::BFloat16)
            .unwrap();
        assert_eq!(data1, decompressed1);

        // Second checkpoint
        let mut data2 = data1.clone();
        data2[0] = 255;
        let (compressed2, stats2) = compressor.compress_checkpoint("step_200", &data2).unwrap();

        // Decompress with delta reference
        let decompressed2 = compressor
            .decompress_checkpoint(
                &compressed2,
                data2.len(),
                stats2.reference_key.as_deref(),
                DType::BFloat16,
            )
            .unwrap();
        assert_eq!(data2, decompressed2);
    }

    #[test]
    fn test_delta_compressor_explicit_reference() {
        let mut compressor = DeltaCompressor::default();

        // Store a reference
        let data1: Vec<u8> = (0..10000).map(|i| (i % 256) as u8).collect();
        compressor.store_reference("base", &data1);

        // Compress with explicit reference
        let mut data2 = data1.clone();
        data2[0] = 255;
        let (_, stats) = compressor
            .compress_with_reference("current", &data2, "base", DType::BFloat16)
            .unwrap();

        assert!(stats.used_delta);
        assert_eq!(stats.reference_key, Some("base".to_string()));
    }

    #[test]
    fn test_delta_compressor_max_references() {
        let mut compressor = DeltaCompressor::default().with_max_references(3);

        let data = vec![0u8; 1000];

        // Add 4 checkpoints, should evict oldest
        compressor.store_reference("step_1", &data);
        compressor.store_reference("step_2", &data);
        compressor.store_reference("step_3", &data);

        assert_eq!(compressor.reference_count(), 3);

        compressor.store_reference("step_4", &data);

        // Should still have 3 references, oldest evicted
        assert_eq!(compressor.reference_count(), 3);
        assert!(compressor.has_reference("step_4"));
        assert_eq!(compressor.latest_reference(), Some("step_4"));
    }

    #[test]
    fn test_delta_compressor_clear() {
        let mut compressor = DeltaCompressor::default();

        let data = vec![0u8; 1000];
        compressor.store_reference("step_1", &data);
        compressor.store_reference("step_2", &data);

        assert_eq!(compressor.reference_count(), 2);

        compressor.clear_references();

        assert_eq!(compressor.reference_count(), 0);
        assert!(compressor.latest_reference().is_none());
    }

    #[test]
    fn test_checkpoint_signature() {
        let data = vec![1, 2, 3, 4, 5];
        let sig = CheckpointSignature::from_data(&data);

        assert_eq!(sig.size, 5);
        assert_eq!(sig.data(), &data);
        assert!(sig.hash != 0);

        // Different data should have different hash
        let sig2 = CheckpointSignature::from_data(&[1, 2, 3, 4, 6]);
        assert_ne!(sig.hash, sig2.hash);
    }

    #[test]
    fn test_delta_compress_single_pass_equivalent() {
        // Verify our single-pass delta produces identical output to the old two-pass approach
        let mut compressor = DeltaCompressor::default();
        let data1: Vec<u8> = (0..10000).map(|i| (i % 256) as u8).collect();
        let (_, _) = compressor.compress_checkpoint("step_1", &data1).unwrap();

        let mut data2 = data1.clone();
        data2[0] = 255;
        data2[100] = 255;
        let (compressed, stats) = compressor.compress_checkpoint("step_2", &data2).unwrap();

        assert!(stats.used_delta);
        assert!(stats.sparsity > 0.99);
        assert!(stats.ratio > 5.0);

        // Verify roundtrip still works
        let decompressed = compressor
            .decompress_checkpoint(
                &compressed,
                data2.len(),
                stats.reference_key.as_deref(),
                DType::BFloat16,
            )
            .unwrap();
        assert_eq!(data2, decompressed);
    }

    #[test]
    fn test_vec_references_ordering() {
        let mut compressor = DeltaCompressor::default().with_max_references(3);
        let data = vec![0u8; 1000];

        compressor.store_reference("a", &data);
        compressor.store_reference("b", &data);
        compressor.store_reference("c", &data);
        assert_eq!(compressor.reference_count(), 3);

        // Adding 4th should evict oldest non-latest
        compressor.store_reference("d", &data);
        assert_eq!(compressor.reference_count(), 3);
        assert!(compressor.has_reference("d"));
        assert_eq!(compressor.latest_reference(), Some("d"));
    }

    // =========================================================================
    // Order-preserving IEEE-754 + ZigZag + Structured Plane Compression Tests
    // =========================================================================

    #[test]
    fn test_ordered_u16_and_zigzag_exhaustive_bijection() {
        // Verify 100% lossless roundtrip for EVERY SINGLE 16-bit pattern (all 65,536 bf16/fp16 values)
        for bits in 0..=u16::MAX {
            let ord = float_to_ordered_u16(bits);
            assert_eq!(ordered_to_float_u16(ord), bits, "failed for u16 {bits:#06x}");

            let signed = bits as i16;
            let zz = zigzag_encode_i16(signed);
            assert_eq!(zigzag_decode_u16(zz), signed, "zigzag failed for {signed}");
        }

        // Verify adjacency across power-of-2 boundaries and across -0.0 / +0.0:
        // bf16 0x3FFF (just below 2.0) -> 0x4000 (2.0): ordered diff = +1
        let d_pow2 = float_to_ordered_u16(0x4000).wrapping_sub(float_to_ordered_u16(0x3FFF)) as i16;
        assert_eq!(d_pow2, 1);
        assert_eq!(zigzag_encode_i16(d_pow2), 2);

        // -0.0 (0x8000) -> +0.0 (0x0000): ordered diff = +1
        let d_zero = float_to_ordered_u16(0x0000).wrapping_sub(float_to_ordered_u16(0x8000)) as i16;
        assert_eq!(d_zero, 1);
    }

    #[test]
    fn test_ordered_u32_edge_cases_and_monotonicity() {
        let specials: [u32; 14] = [
            f32::NEG_INFINITY.to_bits(),
            (-1e10f32).to_bits(),
            (-1.0f32).to_bits(),
            (-f32::MIN_POSITIVE).to_bits(),
            0x8000_0001, // -smallest subnormal
            (-0.0f32).to_bits(),
            (0.0f32).to_bits(),
            0x0000_0001, // +smallest subnormal
            f32::MIN_POSITIVE.to_bits(),
            1.0f32.to_bits(),
            1e10f32.to_bits(),
            f32::INFINITY.to_bits(),
            0x7FC0_1234, // +qNaN with payload
            0xFFC0_5678, // -qNaN with payload
        ];

        for &bits in &specials {
            assert_eq!(ordered_to_float_u32(float_to_ordered_u32(bits)), bits);
        }

        // Monotonicity on ordered finite/infinite sequence (indices 0..12)
        for pair in specials[..12].windows(2) {
            assert!(
                float_to_ordered_u32(pair[0]) < float_to_ordered_u32(pair[1]),
                "Order violation between {:#010x} and {:#010x}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn test_dense_adamw_bf16_ordered_zigzag_beats_xor_and_roundtrips() {
        // Simulate realistic dense AdamW weight updates on BF16 weights:
        // Every parameter is nudged by a small gradient step (+/- 1..4 ULPs, including
        // crossings across power-of-2 boundaries and zero).
        let num_params = 200_000usize;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut prev = Vec::with_capacity(num_params * 2);
        let mut curr = Vec::with_capacity(num_params * 2);

        for _ in 0..num_params {
            // Centered Gaussian-like weight ~ N(0, 0.05) using sum of uniforms
            let u = ((next_u64() as f64) / (u64::MAX as f64)
                + (next_u64() as f64) / (u64::MAX as f64)
                - 1.0) as f32
                * 0.08;
            let w_prev = (u.to_bits() >> 16) as u16;
            // Realistic AdamW step: small dense perturbation (~2e-4)
            let step = (((next_u64() as f64) / (u64::MAX as f64) - 0.5) as f32) * 8e-4;
            let w_curr = ((f32::from_bits((w_prev as u32) << 16) + step).to_bits() >> 16) as u16;

            prev.extend_from_slice(&w_prev.to_le_bytes());
            curr.extend_from_slice(&w_curr.to_le_bytes());
        }

        let legacy_comp = CheckpointCompressor::default();
        let xor_compressed = legacy_comp
            .compress_with_delta(&curr, DType::BFloat16, Some(&prev))
            .unwrap();

        let oz_compressed = compress_structured_delta(
            &curr,
            Some(&prev),
            DType::BFloat16,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            true,
        )
        .unwrap();

        // Verify 100% byte-for-byte lossless roundtrip
        let decoded = decompress_structured_delta(
            &oz_compressed,
            DType::BFloat16,
            curr.len(),
            Some(&prev),
        )
        .unwrap();
        assert_eq!(decoded, curr, "BF16 Ordered-ZigZag roundtrip must be bit-exact");

        // Ordered-ZigZag must compress strictly better than raw XOR on dense AdamW updates
        assert!(
            oz_compressed.len() < xor_compressed.len(),
            "Expected Ordered-ZigZag ({} B) < raw XOR ({} B) on dense AdamW bf16 updates",
            oz_compressed.len(),
            xor_compressed.len()
        );
    }

    #[test]
    fn test_dense_adamw_fp32_ordered_zigzag_beats_xor_and_roundtrips() {
        let num_params = 100_000usize;
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut next_f32 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / ((1u64 << 24) as f32)
        };

        let mut prev = Vec::with_capacity(num_params * 4);
        let mut curr = Vec::with_capacity(num_params * 4);
        for _ in 0..num_params {
            let w = (next_f32() + next_f32() - 1.0) * 0.05;
            let step = (next_f32() - 0.5) * 2e-4;
            let w2 = w + step;
            prev.extend_from_slice(&w.to_le_bytes());
            curr.extend_from_slice(&w2.to_le_bytes());
        }

        let legacy_comp = CheckpointCompressor::default();
        let xor_compressed = legacy_comp
            .compress_with_delta(&curr, DType::Float32, Some(&prev))
            .unwrap();

        let oz_compressed = compress_structured_delta(
            &curr,
            Some(&prev),
            DType::Float32,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            true,
        )
        .unwrap();

        let decoded = decompress_structured_delta(
            &oz_compressed,
            DType::Float32,
            curr.len(),
            Some(&prev),
        )
        .unwrap();
        assert_eq!(decoded, curr, "FP32 Ordered-ZigZag roundtrip must be bit-exact");
        assert!(
            oz_compressed.len() < xor_compressed.len(),
            "Expected Ordered-ZigZag ({} B) < raw XOR ({} B) on dense AdamW fp32 updates",
            oz_compressed.len(),
            xor_compressed.len()
        );
    }

    #[test]
    fn test_delta_compressor_for_training_roundtrip() {
        let mut compressor = DeltaCompressor::for_training(CompressionConfig::default());

        // Step 1 (standalone exponent-aligned with entropy bypass)
        let step1: Vec<u8> = (0..50_000u16)
            .flat_map(|i| {
                let w = ((i as f32 / 50_000.0) - 0.5) * 0.2;
                ((w.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let (c1, stats1) = compressor
            .compress_checkpoint_with_dtype("step_1", &step1, DType::BFloat16)
            .unwrap();
        assert!(!stats1.used_delta);
        assert!(is_structured_frame(&c1));

        let d1 = compressor
            .decompress_checkpoint(&c1, step1.len(), None, DType::BFloat16)
            .unwrap();
        assert_eq!(d1, step1);

        // Step 2 (dense small updates across power-of-2 boundaries)
        let step2: Vec<u8> = step1
            .chunks_exact(2)
            .enumerate()
            .flat_map(|(idx, pair)| {
                let b = u16::from_le_bytes([pair[0], pair[1]]);
                let o = float_to_ordered_u16(b);
                let delta = if idx % 2 == 0 { 1i16 } else { -1i16 };
                ordered_to_float_u16(o.wrapping_add(delta as u16)).to_le_bytes()
            })
            .collect();
        let (c2, stats2) = compressor
            .compress_checkpoint_with_dtype("step_2", &step2, DType::BFloat16)
            .unwrap();
        assert!(stats2.used_delta);
        assert!(stats2.ratio > 10.0, "Expected high ratio on 1-ULP dense updates, got {:.2}x", stats2.ratio);

        let d2 = compressor
            .decompress_checkpoint(
                &c2,
                step2.len(),
                stats2.reference_key.as_deref(),
                DType::BFloat16,
            )
            .unwrap();
        assert_eq!(d2, step2);
    }

    #[test]
    fn test_entropy_estimator_bounds() {
        let zeros = vec![0u8; 8192];
        assert!(estimate_plane_entropy(&zeros) < 0.01);

        // Pseudo-random uniform bytes should have entropy close to 8.0
        let mut s = 123456789u64;
        let random: Vec<u8> = (0..16384)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                (s >> 56) as u8
            })
            .collect();
        assert!(estimate_plane_entropy(&random) > 7.8);
    }

    #[test]
    fn test_trajectory_predictor_beats_one_step_on_momentum_updates() {
        // Simulate 3 steps of AdamW with beta1=0.9 momentum on 100K fp32 weights
        let num_params = 100_000usize;
        let mut rng = 0xDEAD_BEEF_1234_5678u64;
        let mut next_f32 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / ((1u64 << 24) as f32)
        };

        let mut step0 = Vec::with_capacity(num_params * 4);
        let mut step1 = Vec::with_capacity(num_params * 4);
        let mut step2 = Vec::with_capacity(num_params * 4);

        for _ in 0..num_params {
            let w0 = (next_f32() + next_f32() - 1.0) * 0.05;
            let vel = (next_f32() - 0.5) * 4e-4;
            let noise = (next_f32() - 0.5) * 4e-5;
            let w1 = w0 + vel;
            let w2 = w1 + vel * 0.9 + noise;
            step0.extend_from_slice(&w0.to_le_bytes());
            step1.extend_from_slice(&w1.to_le_bytes());
            step2.extend_from_slice(&w2.to_le_bytes());
        }

        let one_step = compress_structured_delta(
            &step2,
            Some(&step1),
            DType::Float32,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            true,
        )
        .unwrap();

        let traj = compress_structured_trajectory(
            &step2,
            &step1,
            Some(&step0),
            DType::Float32,
            3,
            true,
        )
        .unwrap();

        // Must roundtrip 100% byte-for-byte
        let decoded = decompress_structured_trajectory(
            &traj,
            DType::Float32,
            step2.len(),
            Some(&step1),
            Some(&step0),
        )
        .unwrap();
        assert_eq!(decoded, step2);

        // Trajectory prediction must beat 1-step Ordered-ZigZag on momentum updates
        assert!(
            traj.len() < one_step.len(),
            "Expected 2-step trajectory ({} B) < 1-step Ordered-ZigZag ({} B)",
            traj.len(),
            one_step.len()
        );
    }

    #[test]
    fn test_mdf2_bitpack_all_widths_and_tails() {
        for k in 1..=24usize {
            let mask = (1u64 << k) - 1;
            for &count in &[1usize, 7, 63, 64, 65, 130] {
                let input: Vec<u64> = (0..count)
                    .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9) ^ (k as u64)) & mask)
                    .collect();
                let mut packed = vec![0u8; bitpack_byte_len(count, k)];
                let full = count / 64;
                for blk in 0..full {
                    let mut arr = [0u64; 64];
                    arr.copy_from_slice(&input[blk * 64..(blk + 1) * 64]);
                    pack_block_64(&arr, k, &mut packed[blk * k * 8..(blk + 1) * k * 8]);
                }
                let rem = count % 64;
                if rem > 0 {
                    pack_tail(&input[full * 64..], k, &mut packed[full * k * 8..]);
                }

                let mut unpacked = vec![0u64; count];
                for blk in 0..full {
                    let mut arr = [0u64; 64];
                    unpack_block_64(&packed[blk * k * 8..(blk + 1) * k * 8], k, &mut arr);
                    unpacked[blk * 64..(blk + 1) * 64].copy_from_slice(&arr);
                }
                if rem > 0 {
                    unpack_tail(&packed[full * k * 8..], rem, k, &mut unpacked[full * 64..]);
                }
                assert_eq!(input, unpacked, "Bitpack mismatch for k={k}, count={count}");
            }
        }
    }

    #[test]
    fn test_fp16_true_bitplane_standalone_beats_legacy() {
        // Realistic FP16 weights: 1 sign, 5 exp (clustered in 10..15), 10 random mantissa bits
        let mut rng = 0x5555_AAAA_1111_9999u64;
        let data: Vec<u8> = (0..100_000)
            .flat_map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = (rng >> 32) as u16;
                let sign = (r >> 15) & 1;
                let exp = 10 + (r % 6);
                let mant = (r >> 3) & 0x03FF;
                ((sign << 15) | (exp << 10) | mant).to_le_bytes()
            })
            .collect();

        let legacy = CheckpointCompressor::default()
            .compress(&data, DType::Float16)
            .unwrap();
        let mdf2 = compress_structured_delta(
            &data,
            None,
            DType::Float16,
            DeltaEncoding::Xor,
            3,
            true,
        )
        .unwrap();

        assert_eq!(&mdf2[0..4], BITPACK_FRAME_MAGIC);
        let decoded = decompress_structured_delta(&mdf2, DType::Float16, data.len(), None).unwrap();
        assert_eq!(decoded, data, "FP16 MDF2 standalone roundtrip must be bit-exact");
        assert!(
            mdf2.len() < legacy.len(),
            "FP16 true bit-plane split ({} B) should beat legacy byte-group ({} B)",
            mdf2.len(),
            legacy.len()
        );
    }

    #[test]
    fn test_exp_conditioned_rice_rans_beats_byte_planes_and_roundtrips() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / ((1u64 << 24) as f32)
        };

        let n = 100_000usize;
        // Dense AdamW FP32 across multiple weight exponents (where ULP scales as 2^{-e})
        let mut prev_f32 = Vec::with_capacity(n * 4);
        let mut curr_f32 = Vec::with_capacity(n * 4);
        let mut prev_bf16 = Vec::with_capacity(n * 2);
        let mut curr_bf16 = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let w = (next_f32() + next_f32() - 1.0) * 0.08;
            let step = (next_f32() - 0.5) * 4e-4;
            prev_f32.extend_from_slice(&w.to_le_bytes());
            curr_f32.extend_from_slice(&(w + step).to_le_bytes());

            let wp = (w.to_bits() >> 16) as u16;
            let wc = ((f32::from_bits((wp as u32) << 16) + step).to_bits() >> 16) as u16;
            prev_bf16.extend_from_slice(&wp.to_le_bytes());
            curr_bf16.extend_from_slice(&wc.to_le_bytes());
        }

        // FP32: MDF2 v2 exp-conditioned Rice+rANS vs MDF1 byte-planes (entropy_bypass=false)
        let fp32_planes = compress_structured_delta(
            &curr_f32,
            Some(&prev_f32),
            DType::Float32,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            false,
        )
        .unwrap();
        let fp32_exp_rice = compress_structured_delta(
            &curr_f32,
            Some(&prev_f32),
            DType::Float32,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            true,
        )
        .unwrap();
        assert_eq!(&fp32_exp_rice[0..4], BITPACK_FRAME_MAGIC);
        assert_eq!(fp32_exp_rice[4], MDF2_VERSION_EXP_RICE);
        assert_eq!(
            decompress_structured_delta(&fp32_exp_rice, DType::Float32, curr_f32.len(), Some(&prev_f32))
                .unwrap(),
            curr_f32
        );
        assert!(
            fp32_exp_rice.len() < fp32_planes.len(),
            "FP32 exp-conditioned Rice+rANS ({} B) must beat byte-planes ({} B)",
            fp32_exp_rice.len(),
            fp32_planes.len()
        );

        // BF16: MDF2 v2 exp-conditioned Rice+rANS vs MDF1 byte-planes
        let bf16_planes = compress_structured_delta(
            &curr_bf16,
            Some(&prev_bf16),
            DType::BFloat16,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            false,
        )
        .unwrap();
        let bf16_exp_rice = compress_structured_delta(
            &curr_bf16,
            Some(&prev_bf16),
            DType::BFloat16,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            true,
        )
        .unwrap();
        assert_eq!(&bf16_exp_rice[0..4], BITPACK_FRAME_MAGIC);
        assert_eq!(
            decompress_structured_delta(&bf16_exp_rice, DType::BFloat16, curr_bf16.len(), Some(&prev_bf16))
                .unwrap(),
            curr_bf16
        );
        assert!(
            bf16_exp_rice.len() < bf16_planes.len(),
            "BF16 exp-conditioned Rice+rANS ({} B) must beat byte-planes ({} B)",
            bf16_exp_rice.len(),
            bf16_planes.len()
        );
    }
}
