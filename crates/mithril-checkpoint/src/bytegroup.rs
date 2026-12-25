//! Byte grouping for improved compression of floating-point data.
//!
//! bfloat16 and float16 values have their bytes interleaved: [h0,l0,h1,l1,...]
//! where h=high byte (exponent), l=low byte (mantissa).
//!
//! Grouping separates these: [h0,h1,...,l0,l1,...] so similar bytes are
//! adjacent, improving compression ratios by ~20% or more.
//!
//! ## Parallel Variants
//!
//! For large data (>1MB), use the `_par` suffixed functions which leverage
//! rayon for parallel processing to achieve higher throughput.

use rayon::prelude::*;

/// Threshold above which parallel processing is beneficial.
/// Below this, sequential is faster due to thread overhead.
pub const PARALLEL_THRESHOLD: usize = 1024 * 1024; // 1MB

/// Group bf16/fp16 bytes: [h0,l0,h1,l1,...] -> [h0,h1,...,l0,l1,...]
///
/// # Panics
/// Panics if data length is not even (must be pairs of bytes).
///
/// # Example
/// ```
/// use mithril_checkpoint::bytegroup::byte_group_bf16;
///
/// let data = vec![0xAA, 0x11, 0xBB, 0x22, 0xCC, 0x33];
/// let grouped = byte_group_bf16(&data);
/// assert_eq!(grouped, vec![0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33]);
/// ```
#[inline]
pub fn byte_group_bf16(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 2 == 0,
        "Data length must be even for bf16 grouping"
    );

    let n = data.len() / 2;
    let mut grouped = vec![0u8; data.len()];
    let (high, low) = grouped.split_at_mut(n);

    // chunks_exact gives the compiler stride info for auto-vectorization
    for (i, chunk) in data.chunks_exact(2).enumerate() {
        high[i] = chunk[0];
        low[i] = chunk[1];
    }

    grouped
}

/// Ungroup bf16/fp16 bytes: [h0,h1,...,l0,l1,...] -> [h0,l0,h1,l1,...]
///
/// Inverse of `byte_group_bf16`.
///
/// # Panics
/// Panics if data length is not even.
///
/// # Example
/// ```
/// use mithril_checkpoint::bytegroup::byte_ungroup_bf16;
///
/// let grouped = vec![0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
/// let ungrouped = byte_ungroup_bf16(&grouped);
/// assert_eq!(ungrouped, vec![0xAA, 0x11, 0xBB, 0x22, 0xCC, 0x33]);
/// ```
#[inline]
pub fn byte_ungroup_bf16(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 2 == 0,
        "Data length must be even for bf16 ungrouping"
    );

    let n = data.len() / 2;
    let mut ungrouped = vec![0u8; data.len()];

    // chunks_exact on output gives the compiler stride info for auto-vectorization
    for (i, chunk) in ungrouped.chunks_exact_mut(2).enumerate() {
        chunk[0] = data[i]; // high byte
        chunk[1] = data[n + i]; // low byte
    }

    ungrouped
}

/// Group fp32 bytes: [b0,b1,b2,b3,b4,b5,b6,b7,...] -> [b0,b4,...,b1,b5,...,b2,b6,...,b3,b7,...]
///
/// Groups 4-byte floats by byte position for better compression.
///
/// # Panics
/// Panics if data length is not a multiple of 4.
#[inline]
pub fn byte_group_fp32(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 4 == 0,
        "Data length must be multiple of 4 for fp32 grouping"
    );

    let n = data.len() / 4;
    let mut grouped = vec![0u8; data.len()];

    // chunks_exact gives the compiler stride info for auto-vectorization
    for (i, chunk) in data.chunks_exact(4).enumerate() {
        grouped[i] = chunk[0];
        grouped[n + i] = chunk[1];
        grouped[2 * n + i] = chunk[2];
        grouped[3 * n + i] = chunk[3];
    }

    grouped
}

/// Ungroup fp32 bytes: inverse of `byte_group_fp32`.
///
/// # Panics
/// Panics if data length is not a multiple of 4.
#[inline]
pub fn byte_ungroup_fp32(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 4 == 0,
        "Data length must be multiple of 4 for fp32 ungrouping"
    );

    let n = data.len() / 4;
    let mut ungrouped = vec![0u8; data.len()];

    // chunks_exact on output gives the compiler stride info for auto-vectorization
    for (i, chunk) in ungrouped.chunks_exact_mut(4).enumerate() {
        chunk[0] = data[i]; // byte 0 from section 0
        chunk[1] = data[n + i]; // byte 1 from section 1
        chunk[2] = data[2 * n + i]; // byte 2 from section 2
        chunk[3] = data[3 * n + i]; // byte 3 from section 3
    }

    ungrouped
}

// ============================================================================
// Parallel variants using rayon
// ============================================================================

/// Parallel byte grouping for bf16/fp16 data.
///
/// Uses rayon with cache-friendly 64KB chunks in a single input pass so each
/// thread reads contiguous input once and LLVM can vectorize the 2-way deinterleave.
/// Falls back to sequential for data smaller than [`PARALLEL_THRESHOLD`].
///
/// # Panics
/// Panics if data length is not even.
pub fn byte_group_bf16_par(data: &[u8]) -> Vec<u8> {
    if data.len() < PARALLEL_THRESHOLD {
        return byte_group_bf16(data);
    }

    assert!(
        data.len() % 2 == 0,
        "Data length must be even for bf16 grouping"
    );

    const CHUNK_ELEMS: usize = 32 * 1024; // 64KB input per task

    let n = data.len() / 2;
    let mut grouped = vec![0u8; data.len()];
    let (high, low) = grouped.split_at_mut(n);

    high.par_chunks_mut(CHUNK_ELEMS)
        .zip(low.par_chunks_mut(CHUNK_ELEMS))
        .enumerate()
        .for_each(|(chunk_idx, (hi_chunk, lo_chunk))| {
            let src_start = chunk_idx * CHUNK_ELEMS * 2;
            let src = &data[src_start..src_start + hi_chunk.len() * 2];
            for (i, pair) in src.chunks_exact(2).enumerate() {
                hi_chunk[i] = pair[0];
                lo_chunk[i] = pair[1];
            }
        });

    grouped
}

/// Parallel byte ungrouping for bf16/fp16 data.
///
/// Uses rayon with cache-friendly 64KB chunks. Falls back to sequential
/// for data smaller than [`PARALLEL_THRESHOLD`].
///
/// # Panics
/// Panics if data length is not even.
pub fn byte_ungroup_bf16_par(data: &[u8]) -> Vec<u8> {
    if data.len() < PARALLEL_THRESHOLD {
        return byte_ungroup_bf16(data);
    }

    assert!(
        data.len() % 2 == 0,
        "Data length must be even for bf16 ungrouping"
    );

    const CHUNK_BYTES: usize = 64 * 1024; // 32K elements per task

    let n = data.len() / 2;
    let (high, low) = data.split_at(n);
    let mut ungrouped = vec![0u8; data.len()];

    ungrouped
        .par_chunks_mut(CHUNK_BYTES)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let elem_start = chunk_idx * (CHUNK_BYTES / 2);
            let elem_count = out_chunk.len() / 2;
            let hi = &high[elem_start..elem_start + elem_count];
            let lo = &low[elem_start..elem_start + elem_count];
            for (i, pair) in out_chunk.chunks_exact_mut(2).enumerate() {
                pair[0] = hi[i];
                pair[1] = lo[i];
            }
        });

    ungrouped
}

/// Parallel byte grouping for fp32 data.
///
/// Uses rayon with cache-friendly chunks in a single input pass.
/// Falls back to sequential for data smaller than [`PARALLEL_THRESHOLD`].
///
/// # Panics
/// Panics if data length is not a multiple of 4.
pub fn byte_group_fp32_par(data: &[u8]) -> Vec<u8> {
    if data.len() < PARALLEL_THRESHOLD {
        return byte_group_fp32(data);
    }

    assert!(
        data.len() % 4 == 0,
        "Data length must be multiple of 4 for fp32 grouping"
    );

    const CHUNK_ELEMS: usize = 16 * 1024; // 64KB input per task

    let n = data.len() / 4;
    let mut grouped = vec![0u8; data.len()];

    let (section0, rest) = grouped.split_at_mut(n);
    let (section1, rest) = rest.split_at_mut(n);
    let (section2, section3) = rest.split_at_mut(n);

    section0
        .par_chunks_mut(CHUNK_ELEMS)
        .zip(section1.par_chunks_mut(CHUNK_ELEMS))
        .zip(section2.par_chunks_mut(CHUNK_ELEMS))
        .zip(section3.par_chunks_mut(CHUNK_ELEMS))
        .enumerate()
        .for_each(|(chunk_idx, (((s0, s1), s2), s3))| {
            let src_start = chunk_idx * CHUNK_ELEMS * 4;
            let src = &data[src_start..src_start + s0.len() * 4];
            for (i, quad) in src.chunks_exact(4).enumerate() {
                s0[i] = quad[0];
                s1[i] = quad[1];
                s2[i] = quad[2];
                s3[i] = quad[3];
            }
        });

    grouped
}

/// Parallel byte ungrouping for fp32 data.
///
/// Uses rayon with cache-friendly 64KB chunks. Falls back to sequential
/// for data smaller than [`PARALLEL_THRESHOLD`].
///
/// # Panics
/// Panics if data length is not a multiple of 4.
pub fn byte_ungroup_fp32_par(data: &[u8]) -> Vec<u8> {
    if data.len() < PARALLEL_THRESHOLD {
        return byte_ungroup_fp32(data);
    }

    assert!(
        data.len() % 4 == 0,
        "Data length must be multiple of 4 for fp32 ungrouping"
    );

    const CHUNK_BYTES: usize = 64 * 1024; // 16K elements per task

    let n = data.len() / 4;
    let (s0, rest) = data.split_at(n);
    let (s1, rest) = rest.split_at(n);
    let (s2, s3) = rest.split_at(n);
    let mut ungrouped = vec![0u8; data.len()];

    ungrouped
        .par_chunks_mut(CHUNK_BYTES)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let elem_start = chunk_idx * (CHUNK_BYTES / 4);
            let elem_count = out_chunk.len() / 4;
            let p0 = &s0[elem_start..elem_start + elem_count];
            let p1 = &s1[elem_start..elem_start + elem_count];
            let p2 = &s2[elem_start..elem_start + elem_count];
            let p3 = &s3[elem_start..elem_start + elem_count];
            for (i, quad) in out_chunk.chunks_exact_mut(4).enumerate() {
                quad[0] = p0[i];
                quad[1] = p1[i];
                quad[2] = p2[i];
                quad[3] = p3[i];
            }
        });

    ungrouped
}

/// Auto-selecting byte grouping for bf16/fp16 that picks parallel or sequential.
///
/// Automatically chooses the optimal implementation based on data size.
#[inline]
pub fn byte_group_bf16_auto(data: &[u8]) -> Vec<u8> {
    if data.len() >= PARALLEL_THRESHOLD {
        byte_group_bf16_par(data)
    } else {
        byte_group_bf16(data)
    }
}

/// Auto-selecting byte ungrouping for bf16/fp16 that picks parallel or sequential.
#[inline]
pub fn byte_ungroup_bf16_auto(data: &[u8]) -> Vec<u8> {
    if data.len() >= PARALLEL_THRESHOLD {
        byte_ungroup_bf16_par(data)
    } else {
        byte_ungroup_bf16(data)
    }
}

/// Auto-selecting byte grouping for fp32 that picks parallel or sequential.
#[inline]
pub fn byte_group_fp32_auto(data: &[u8]) -> Vec<u8> {
    if data.len() >= PARALLEL_THRESHOLD {
        byte_group_fp32_par(data)
    } else {
        byte_group_fp32(data)
    }
}

/// Auto-selecting byte ungrouping for fp32 that picks parallel or sequential.
#[inline]
pub fn byte_ungroup_fp32_auto(data: &[u8]) -> Vec<u8> {
    if data.len() >= PARALLEL_THRESHOLD {
        byte_ungroup_fp32_par(data)
    } else {
        byte_ungroup_fp32(data)
    }
}

// ============================================================================
// ZipNN-style Exponent-Aligned Bit-Rotation Byte Grouping (arXiv:2411.05239)
// ============================================================================
//
// In IEEE-754 BF16 (`1 sign | 8 exp | 7 mantissa`) and FP32 (`1 sign | 8 exp | 23 mantissa`),
// the 8-bit exponent straddles a byte boundary because the sign bit occupies the MSB.
// Rotating each element left by 1 bit (`v.rotate_left(1)`) packs all 8 exponent bits cleanly
// into the most-significant byte `[exp[7:0]]` and moves the sign bit to the LSB of the
// mantissa plane `[mantissa..., sign]`. This eliminates sign-bit splitting of the exponent
// alphabet and keeps `exp[0]` out of the high-entropy mantissa plane.

/// Exponent-aligned byte grouping for BF16 (`rotate_left(1)` then split into `[exp_plane, mant_sign_plane]`).
///
/// Output layout: `[exp_0, exp_1, ..., exp_{n-1}, mant_sign_0, mant_sign_1, ..., mant_sign_{n-1}]`.
///
/// # Panics
/// Panics if data length is not even.
pub fn byte_group_bf16_exponent_aligned(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 2 == 0,
        "Data length must be even for bf16 exponent-aligned grouping"
    );

    let n = data.len() / 2;
    let mut grouped = vec![0u8; data.len()];
    let (exp_plane, mant_plane) = grouped.split_at_mut(n);

    if data.len() >= PARALLEL_THRESHOLD {
        const CHUNK_ELEMS: usize = 32 * 1024;
        exp_plane
            .par_chunks_mut(CHUNK_ELEMS)
            .zip(mant_plane.par_chunks_mut(CHUNK_ELEMS))
            .enumerate()
            .for_each(|(chunk_idx, (exp_c, mant_c))| {
                let src_start = chunk_idx * CHUNK_ELEMS * 2;
                let src = &data[src_start..src_start + exp_c.len() * 2];
                for (i, pair) in src.chunks_exact(2).enumerate() {
                    let rot = u16::from_le_bytes([pair[0], pair[1]]).rotate_left(1);
                    let bytes = rot.to_le_bytes();
                    exp_c[i] = bytes[1]; // pure 8-bit exponent
                    mant_c[i] = bytes[0]; // 7-bit mantissa + sign bit
                }
            });
    } else {
        for (i, pair) in data.chunks_exact(2).enumerate() {
            let rot = u16::from_le_bytes([pair[0], pair[1]]).rotate_left(1);
            let bytes = rot.to_le_bytes();
            exp_plane[i] = bytes[1];
            mant_plane[i] = bytes[0];
        }
    }

    grouped
}

/// Inverse of [`byte_group_bf16_exponent_aligned`].
///
/// # Panics
/// Panics if data length is not even.
pub fn byte_ungroup_bf16_exponent_aligned(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 2 == 0,
        "Data length must be even for bf16 exponent-aligned ungrouping"
    );

    let n = data.len() / 2;
    let (exp_plane, mant_plane) = data.split_at(n);
    let mut ungrouped = vec![0u8; data.len()];

    if data.len() >= PARALLEL_THRESHOLD {
        const CHUNK_BYTES: usize = 64 * 1024;
        ungrouped
            .par_chunks_mut(CHUNK_BYTES)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let elem_start = chunk_idx * (CHUNK_BYTES / 2);
                let elem_count = out_chunk.len() / 2;
                let exp_c = &exp_plane[elem_start..elem_start + elem_count];
                let mant_c = &mant_plane[elem_start..elem_start + elem_count];
                for (i, pair) in out_chunk.chunks_exact_mut(2).enumerate() {
                    let val = u16::from_le_bytes([mant_c[i], exp_c[i]]).rotate_right(1);
                    let bytes = val.to_le_bytes();
                    pair[0] = bytes[0];
                    pair[1] = bytes[1];
                }
            });
    } else {
        for (i, pair) in ungrouped.chunks_exact_mut(2).enumerate() {
            let val = u16::from_le_bytes([mant_plane[i], exp_plane[i]]).rotate_right(1);
            let bytes = val.to_le_bytes();
            pair[0] = bytes[0];
            pair[1] = bytes[1];
        }
    }

    ungrouped
}

/// Exponent-aligned byte grouping for FP32 (`rotate_left(1)` then split into 4 planes).
///
/// Output layout: `[exp_plane (MSB), mant_hi, mant_mid, mant_lo_sign (LSB)]`.
///
/// # Panics
/// Panics if data length is not a multiple of 4.
pub fn byte_group_fp32_exponent_aligned(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 4 == 0,
        "Data length must be multiple of 4 for fp32 exponent-aligned grouping"
    );

    let n = data.len() / 4;
    let mut grouped = vec![0u8; data.len()];
    let (p_exp, rest) = grouped.split_at_mut(n);
    let (p_m2, rest) = rest.split_at_mut(n);
    let (p_m1, p_m0) = rest.split_at_mut(n);

    if data.len() >= PARALLEL_THRESHOLD {
        const CHUNK_ELEMS: usize = 16 * 1024;
        p_exp
            .par_chunks_mut(CHUNK_ELEMS)
            .zip(p_m2.par_chunks_mut(CHUNK_ELEMS))
            .zip(p_m1.par_chunks_mut(CHUNK_ELEMS))
            .zip(p_m0.par_chunks_mut(CHUNK_ELEMS))
            .enumerate()
            .for_each(|(chunk_idx, (((pe, pm2), pm1), pm0))| {
                let src_start = chunk_idx * CHUNK_ELEMS * 4;
                let src = &data[src_start..src_start + pe.len() * 4];
                for (i, quad) in src.chunks_exact(4).enumerate() {
                    let rot = u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]).rotate_left(1);
                    let b = rot.to_le_bytes();
                    pe[i] = b[3]; // pure 8-bit exponent
                    pm2[i] = b[2];
                    pm1[i] = b[1];
                    pm0[i] = b[0]; // lowest mantissa bits + sign bit
                }
            });
    } else {
        for (i, quad) in data.chunks_exact(4).enumerate() {
            let rot = u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]).rotate_left(1);
            let b = rot.to_le_bytes();
            p_exp[i] = b[3];
            p_m2[i] = b[2];
            p_m1[i] = b[1];
            p_m0[i] = b[0];
        }
    }

    grouped
}

/// Inverse of [`byte_group_fp32_exponent_aligned`].
///
/// # Panics
/// Panics if data length is not a multiple of 4.
pub fn byte_ungroup_fp32_exponent_aligned(data: &[u8]) -> Vec<u8> {
    assert!(
        data.len() % 4 == 0,
        "Data length must be multiple of 4 for fp32 exponent-aligned ungrouping"
    );

    let n = data.len() / 4;
    let (p_exp, rest) = data.split_at(n);
    let (p_m2, rest) = rest.split_at(n);
    let (p_m1, p_m0) = rest.split_at(n);
    let mut ungrouped = vec![0u8; data.len()];

    if data.len() >= PARALLEL_THRESHOLD {
        const CHUNK_BYTES: usize = 64 * 1024;
        ungrouped
            .par_chunks_mut(CHUNK_BYTES)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let elem_start = chunk_idx * (CHUNK_BYTES / 4);
                let elem_count = out_chunk.len() / 4;
                let pe = &p_exp[elem_start..elem_start + elem_count];
                let pm2 = &p_m2[elem_start..elem_start + elem_count];
                let pm1 = &p_m1[elem_start..elem_start + elem_count];
                let pm0 = &p_m0[elem_start..elem_start + elem_count];
                for (i, quad) in out_chunk.chunks_exact_mut(4).enumerate() {
                    let val = u32::from_le_bytes([pm0[i], pm1[i], pm2[i], pe[i]]).rotate_right(1);
                    let b = val.to_le_bytes();
                    quad[0] = b[0];
                    quad[1] = b[1];
                    quad[2] = b[2];
                    quad[3] = b[3];
                }
            });
    } else {
        for (i, quad) in ungrouped.chunks_exact_mut(4).enumerate() {
            let val =
                u32::from_le_bytes([p_m0[i], p_m1[i], p_m2[i], p_exp[i]]).rotate_right(1);
            let b = val.to_le_bytes();
            quad[0] = b[0];
            quad[1] = b[1];
            quad[2] = b[2];
            quad[3] = b[3];
        }
    }

    ungrouped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_group_bf16_basic() {
        let data = vec![0xAA, 0x11, 0xBB, 0x22, 0xCC, 0x33];
        let grouped = byte_group_bf16(&data);
        assert_eq!(grouped, vec![0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33]);
    }

    #[test]
    fn test_byte_ungroup_bf16_basic() {
        let grouped = vec![0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
        let ungrouped = byte_ungroup_bf16(&grouped);
        assert_eq!(ungrouped, vec![0xAA, 0x11, 0xBB, 0x22, 0xCC, 0x33]);
    }

    #[test]
    fn test_bf16_roundtrip() {
        let original: Vec<u8> = (0..256u16).flat_map(|x| x.to_le_bytes()).collect();
        let grouped = byte_group_bf16(&original);
        let ungrouped = byte_ungroup_bf16(&grouped);
        assert_eq!(original, ungrouped);
    }

    #[test]
    fn test_bf16_roundtrip_large() {
        // Simulate typical bf16 tensor data
        let original: Vec<u8> = (0..10000u16)
            .map(|i| {
                // Simulate bf16 values with varying exponents
                let exp = ((i % 32) as u16) << 7; // exponent bits
                let mant = i.wrapping_mul(7) & 0x7F; // mantissa bits
                exp | mant
            })
            .flat_map(|x| x.to_le_bytes())
            .collect();

        let grouped = byte_group_bf16(&original);
        let ungrouped = byte_ungroup_bf16(&grouped);
        assert_eq!(original, ungrouped);
    }

    #[test]
    fn test_bf16_empty() {
        let empty: Vec<u8> = vec![];
        assert_eq!(byte_group_bf16(&empty), empty);
        assert_eq!(byte_ungroup_bf16(&empty), empty);
    }

    #[test]
    #[should_panic(expected = "Data length must be even")]
    fn test_bf16_odd_length_panics() {
        byte_group_bf16(&[0x00, 0x01, 0x02]);
    }

    #[test]
    fn test_byte_group_fp32_basic() {
        // 2 floats: [a0,a1,a2,a3,b0,b1,b2,b3] -> [a0,b0,a1,b1,a2,b2,a3,b3]
        let data = vec![0x01, 0x02, 0x03, 0x04, 0x11, 0x12, 0x13, 0x14];
        let grouped = byte_group_fp32(&data);
        assert_eq!(
            grouped,
            vec![0x01, 0x11, 0x02, 0x12, 0x03, 0x13, 0x04, 0x14]
        );
    }

    #[test]
    fn test_fp32_roundtrip() {
        let original: Vec<u8> = (0..1000u32).flat_map(|x| x.to_le_bytes()).collect();
        let grouped = byte_group_fp32(&original);
        let ungrouped = byte_ungroup_fp32(&grouped);
        assert_eq!(original, ungrouped);
    }

    #[test]
    fn test_grouping_improves_compression() {
        // Create data that simulates real bf16 weights:
        // - Exponents clustered around bias (127)
        // - Most values are small (exponent 120-130)
        // - Mantissa varies more randomly
        let mut rng_state = 12345u64;
        let data: Vec<u8> = (0..10000)
            .flat_map(|_| {
                // Simple LCG for reproducibility
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let rand_val = (rng_state >> 33) as u16;

                // bf16: 1 sign, 8 exp, 7 mantissa
                // Exponents cluster around 127 (bias) for small weight values
                let exp = 124 + (rand_val % 8) as u8; // 124-131, clustered exponents
                let sign = ((rand_val >> 8) & 1) as u8;
                let mantissa = (rand_val & 0x7F) as u8; // 7-bit mantissa
                let bf16_val = ((sign as u16) << 15) | ((exp as u16) << 7) | (mantissa as u16);
                bf16_val.to_le_bytes()
            })
            .collect();

        // Compress original
        let orig_compressed = zstd::encode_all(&data[..], 3).unwrap();

        // Compress grouped
        let grouped = byte_group_bf16(&data);
        let grouped_compressed = zstd::encode_all(&grouped[..], 3).unwrap();

        // Grouped should compress better for realistic weight data
        // (high bytes become very similar when exponents cluster)
        assert!(
            grouped_compressed.len() <= orig_compressed.len(),
            "Grouped ({} bytes) should compress at least as well as ungrouped ({} bytes)",
            grouped_compressed.len(),
            orig_compressed.len()
        );
    }

    // ========================================================================
    // Parallel variant tests
    // ========================================================================

    #[test]
    fn test_bf16_par_roundtrip_large() {
        // Create data larger than PARALLEL_THRESHOLD to trigger parallel path
        let size = PARALLEL_THRESHOLD + 10000;
        let original: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();

        let grouped = byte_group_bf16_par(&original);
        let ungrouped = byte_ungroup_bf16_par(&grouped);

        assert_eq!(original, ungrouped);
    }

    #[test]
    fn test_fp32_par_roundtrip_large() {
        // Create data larger than PARALLEL_THRESHOLD (must be multiple of 4)
        let size = ((PARALLEL_THRESHOLD + 10000) / 4) * 4;
        let original: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();

        let grouped = byte_group_fp32_par(&original);
        let ungrouped = byte_ungroup_fp32_par(&grouped);

        assert_eq!(original, ungrouped);
    }

    #[test]
    fn test_par_matches_sequential_bf16() {
        // Ensure parallel and sequential produce identical results
        let size = PARALLEL_THRESHOLD + 10000;
        let data: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();

        let seq_grouped = byte_group_bf16(&data);
        let par_grouped = byte_group_bf16_par(&data);
        assert_eq!(seq_grouped, par_grouped);

        let seq_ungrouped = byte_ungroup_bf16(&seq_grouped);
        let par_ungrouped = byte_ungroup_bf16_par(&par_grouped);
        assert_eq!(seq_ungrouped, par_ungrouped);
    }

    #[test]
    fn test_par_matches_sequential_fp32() {
        // Ensure parallel and sequential produce identical results
        let size = ((PARALLEL_THRESHOLD + 10000) / 4) * 4;
        let data: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();

        let seq_grouped = byte_group_fp32(&data);
        let par_grouped = byte_group_fp32_par(&data);
        assert_eq!(seq_grouped, par_grouped);

        let seq_ungrouped = byte_ungroup_fp32(&seq_grouped);
        let par_ungrouped = byte_ungroup_fp32_par(&par_grouped);
        assert_eq!(seq_ungrouped, par_ungrouped);
    }

    #[test]
    fn test_auto_uses_sequential_for_small() {
        // Small data should use sequential (same result as explicit sequential)
        let small_data: Vec<u8> = (0..1000).map(|i| (i % 256) as u8).collect();

        let auto_result = byte_group_bf16_auto(&small_data);
        let seq_result = byte_group_bf16(&small_data);
        assert_eq!(auto_result, seq_result);
    }

    #[test]
    fn test_auto_uses_parallel_for_large() {
        // Large data should use parallel (same result as explicit parallel)
        let large_data: Vec<u8> = (0..PARALLEL_THRESHOLD + 10000)
            .map(|i| (i % 256) as u8)
            .collect();

        let auto_result = byte_group_bf16_auto(&large_data);
        let par_result = byte_group_bf16_par(&large_data);
        assert_eq!(auto_result, par_result);
    }

    #[test]
    fn test_bf16_grouping_uses_prealloc() {
        // Verify the optimization: grouped output should be the same regardless of implementation
        let data: Vec<u8> = (0..20000u16).flat_map(|x| x.to_le_bytes()).collect();
        let grouped = byte_group_bf16(&data);
        let ungrouped = byte_ungroup_bf16(&grouped);
        assert_eq!(data, ungrouped);

        // Also verify fp32
        let data32: Vec<u8> = (0..10000u32).flat_map(|x| x.to_le_bytes()).collect();
        let grouped32 = byte_group_fp32(&data32);
        let ungrouped32 = byte_ungroup_fp32(&grouped32);
        assert_eq!(data32, ungrouped32);
    }

    #[test]
    fn test_bf16_exponent_aligned_exhaustive_bijection() {
        // Test EVERY single possible u16 bit pattern (all 65,536 bf16 values including NaNs/Infs/-0.0)
        let original: Vec<u8> = (0..=u16::MAX).flat_map(|x| x.to_le_bytes()).collect();
        let grouped = byte_group_bf16_exponent_aligned(&original);
        let ungrouped = byte_ungroup_bf16_exponent_aligned(&grouped);
        assert_eq!(original, ungrouped);
    }

    #[test]
    fn test_bf16_exponent_aligned_beats_naive_grouping() {
        // Signed weights with clustered exponents: exponent alignment removes sign-bit splitting
        let mut rng_state = 98765u64;
        let data: Vec<u8> = (0..50_000)
            .flat_map(|_| {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = (rng_state >> 33) as u16;
                let exp = 123 + (r % 6) as u8;
                let sign = ((r >> 8) & 1) as u8;
                let mant = (r & 0x7F) as u8;
                let val = ((sign as u16) << 15) | ((exp as u16) << 7) | (mant as u16);
                val.to_le_bytes()
            })
            .collect();

        let naive = byte_group_bf16(&data);
        let aligned = byte_group_bf16_exponent_aligned(&data);

        let naive_zstd = zstd::encode_all(&naive[..], 3).unwrap();
        let aligned_zstd = zstd::encode_all(&aligned[..], 3).unwrap();

        assert!(
            aligned_zstd.len() < naive_zstd.len(),
            "Exponent-aligned ({} B) should compress strictly better than naive byte grouping ({} B)",
            aligned_zstd.len(),
            naive_zstd.len()
        );
    }

    #[test]
    fn test_fp32_exponent_aligned_roundtrip_and_parallel() {
        let size = ((PARALLEL_THRESHOLD + 4096) / 4) * 4;
        let original: Vec<u8> = (0..size / 4)
            .flat_map(|i| {
                let v = (i as f32 * 0.0001 - 10.0).to_bits();
                v.to_le_bytes()
            })
            .collect();

        let grouped = byte_group_fp32_exponent_aligned(&original);
        let ungrouped = byte_ungroup_fp32_exponent_aligned(&grouped);
        assert_eq!(original, ungrouped);
    }
}
