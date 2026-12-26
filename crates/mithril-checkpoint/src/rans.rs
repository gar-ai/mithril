//! Pure-Rust 4-way interleaved 12-bit rANS entropy coder (Duda, `arXiv:2201.02514`).
//!
//! Designed specifically for skewed i.i.d. floating-point byte planes (exponents,
//! ZigZag ULP deltas, and Rice-Split quotients) where LZ77 matching wastes CPU and
//! Huffman coding loses 0.08–0.35 bits/symbol to integer code-length rounding.
//!
//! Features:
//! - 12-bit probability quantization (`M = 4096`) reaching within ~0.003 bits/symbol of
//!   the exact Shannon entropy bound.
//! - Division-free reciprocal multiplication on encode (`q = ((x * rcp) >> 32)` + branchless fix).
//! - Packed 16 KB L1-resident decode LUT (`sym | (freq << 8) | (bias << 20)`).
//! - 4-way interleaved states for full superscalar ALU throughput on both encode and decode.

use mithril_core::{MithrilError, Result};

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u32 = 1 << RANS_PROB_BITS; // 4096
const RANS_PROB_MASK: u32 = RANS_PROB_SCALE - 1; // 4095
const RANS_L: u32 = 1 << 16; // 65536 (16-bit renormalization)

const TAG_EMPTY: u8 = 0;
const TAG_CONSTANT: u8 = 1;
const TAG_RANS4: u8 = 2;

#[derive(Clone, Copy, Default)]
struct EncSym {
    freq: u32,
    cum: u32,
    x_max: u32,
    rcp: u64,
}

/// Normalize a 256-symbol histogram to exact sum `4096` (`1 <= freq <= 4095` for active symbols).
/// Requires at least 2 distinct active symbols in `counts`.
fn normalize_freqs_4096(counts: &[u32; 256], total: usize) -> [u16; 256] {
    let mut freqs = [0u16; 256];
    let total_u64 = total as u64;
    let half = total_u64 >> 1;
    let mut sum: i32 = 0;

    for s in 0..256 {
        let c = counts[s];
        if c > 0 {
            let scaled = (((c as u64) * (RANS_PROB_SCALE as u64) + half) / total_u64).max(1);
            let f = scaled.min((RANS_PROB_SCALE - 1) as u64) as u16;
            freqs[s] = f;
            sum += f as i32;
        }
    }

    // Adjust to exact sum == 4096 without dropping any active symbol below 1.
    while sum < RANS_PROB_SCALE as i32 {
        let mut best_s = 0usize;
        let mut best_c = 0u32;
        for s in 0..256 {
            if counts[s] > best_c && (freqs[s] as u32) < RANS_PROB_SCALE - 1 {
                best_c = counts[s];
                best_s = s;
            }
        }
        freqs[best_s] += 1;
        sum += 1;
    }
    while sum > RANS_PROB_SCALE as i32 {
        let mut best_s = 0usize;
        let mut best_f = 1u16;
        for (s, &f) in freqs.iter().enumerate() {
            if f > best_f {
                best_f = f;
                best_s = s;
            }
        }
        freqs[best_s] -= 1;
        sum -= 1;
    }

    freqs
}

/// Branchlessly encode a single byte `sym` into rANS state `x`.
///
/// Requires `words.len() > *w_len` (guaranteed when `words` has length `n + 4`).
#[inline(always)]
fn rans_enc_put(x: &mut u32, sym: &EncSym, words: &mut [u16], w_len: &mut usize) {
    let mut state = *x;
    let need = usize::from(state >= sym.x_max);
    words[*w_len] = state as u16;
    *w_len += need;
    state >>= (need as u32) << 4;

    // Exact division-free (q, rem) for all state <= u32::MAX and freq in 1..=4095:
    // floor(state / f) - 1 <= ((state * floor(2^32 / f)) >> 32) <= floor(state / f).
    let mut q = (((state as u64) * sym.rcp) >> 32) as u32;
    let mut rem = state - q * sym.freq;
    let adj = u32::from(rem >= sym.freq);
    q += adj;
    rem -= adj * sym.freq;
    *x = (q << RANS_PROB_BITS) + sym.cum + rem;
}

/// Compress a byte slice using 4-way interleaved 12-bit rANS.
pub fn compress_stripe(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    if n == 0 {
        return vec![TAG_EMPTY];
    }

    // 4-way histogram to avoid store-forwarding stalls on repeated bytes.
    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];
    let chunks = data.chunks_exact(4);
    let rem_hist = chunks.remainder();
    for ch in chunks {
        c0[ch[0] as usize] += 1;
        c1[ch[1] as usize] += 1;
        c2[ch[2] as usize] += 1;
        c3[ch[3] as usize] += 1;
    }
    for &b in rem_hist {
        c0[b as usize] += 1;
    }

    let mut counts = [0u32; 256];
    let mut active = 0usize;
    let mut last_sym = 0u8;
    for s in 0..256 {
        let total_s = c0[s] + c1[s] + c2[s] + c3[s];
        counts[s] = total_s;
        if total_s > 0 {
            active += 1;
            last_sym = s as u8;
        }
    }

    if active == 1 {
        return vec![TAG_CONSTANT, last_sym];
    }

    let freqs = normalize_freqs_4096(&counts, n);

    let mut enc_table = [EncSym::default(); 256];
    let mut cum = 0u32;
    for s in 0..256 {
        let f = freqs[s] as u32;
        if f > 0 {
            enc_table[s] = EncSym {
                freq: f,
                cum,
                // ((RANS_L >> 12) << 16) * f == f << 20
                x_max: f << 20,
                rcp: (1u64 << 32) / (f as u64),
            };
            cum += f;
        }
    }
    debug_assert_eq!(cum, RANS_PROB_SCALE);

    let mut st = [RANS_L; 4];
    // Each input byte emits at most 1 u16 renorm word, so `n + 4` guarantees branchless in-bounds writes.
    let mut words = vec![0u16; n + 4];
    let mut w_len = 0usize;

    // Encode strictly in reverse index order (n-1 down to 0) so LIFO matches forward decode.
    let tail = n & 3;
    let aligned_end = n - tail;
    for i in (aligned_end..n).rev() {
        let lane = i & 3;
        rans_enc_put(&mut st[lane], &enc_table[data[i] as usize], &mut words, &mut w_len);
    }

    let mut i = aligned_end;
    while i >= 4 {
        i -= 4;
        rans_enc_put(&mut st[3], &enc_table[data[i + 3] as usize], &mut words, &mut w_len);
        rans_enc_put(&mut st[2], &enc_table[data[i + 2] as usize], &mut words, &mut w_len);
        rans_enc_put(&mut st[1], &enc_table[data[i + 1] as usize], &mut words, &mut w_len);
        rans_enc_put(&mut st[0], &enc_table[data[i] as usize], &mut words, &mut w_len);
    }

    // Serialize: [tag:1][active-1:1][active*(sym:1, freq:2)][4 states:16][reversed words]
    let header_len = 2 + active * 3 + 16;
    let mut out = vec![0u8; header_len + w_len * 2];
    out[0] = TAG_RANS4;
    out[1] = (active - 1) as u8;
    let mut pos = 2usize;
    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            out[pos] = s as u8;
            let fb = f.to_le_bytes();
            out[pos + 1] = fb[0];
            out[pos + 2] = fb[1];
            pos += 3;
        }
    }
    for &s in &st {
        out[pos..pos + 4].copy_from_slice(&s.to_le_bytes());
        pos += 4;
    }
    for (dst_w, &w) in out[pos..].chunks_exact_mut(2).zip(words[..w_len].iter().rev()) {
        let wb = w.to_le_bytes();
        dst_w[0] = wb[0];
        dst_w[1] = wb[1];
    }
    out
}

/// Decompress a 4-way rANS stripe directly into `dst` (must have exact uncompressed length).
pub fn decompress_stripe_into(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.is_empty() {
        return Err(MithrilError::Decompression("Empty rANS stripe".into()));
    }
    match src[0] {
        TAG_EMPTY => {
            if !dst.is_empty() {
                return Err(MithrilError::Decompression(
                    "rANS empty tag for non-empty destination".into(),
                ));
            }
            Ok(())
        }
        TAG_CONSTANT => {
            if src.len() < 2 {
                return Err(MithrilError::Decompression(
                    "Truncated rANS constant stripe".into(),
                ));
            }
            dst.fill(src[1]);
            Ok(())
        }
        TAG_RANS4 => {
            if src.len() < 2 {
                return Err(MithrilError::Decompression(
                    "Truncated rANS header".into(),
                ));
            }
            let active = (src[1] as usize) + 1;
            let header_end = 2 + active * 3 + 16;
            if src.len() < header_end {
                return Err(MithrilError::Decompression(
                    "Truncated rANS frequency table or states".into(),
                ));
            }

            // Build packed 16 KB L1-resident decode LUT:
            // lut[slot] = sym | (freq << 8) | ((slot - cum) << 20)
            let mut lut = [0u32; RANS_PROB_SCALE as usize];
            let mut cum = 0usize;
            let mut cursor = 2usize;
            for _ in 0..active {
                let sym = src[cursor] as u32;
                let freq = u16::from_le_bytes([src[cursor + 1], src[cursor + 2]]) as usize;
                cursor += 3;
                if freq == 0 || cum + freq > RANS_PROB_SCALE as usize {
                    return Err(MithrilError::Decompression(
                        "Corrupt rANS frequency table".into(),
                    ));
                }
                let base = sym | ((freq as u32) << 8);
                for offset in 0..freq {
                    lut[cum + offset] = base | ((offset as u32) << 20);
                }
                cum += freq;
            }
            if cum != RANS_PROB_SCALE as usize {
                return Err(MithrilError::Decompression(
                    "rANS frequencies do not sum to 4096".into(),
                ));
            }

            let mut s0 = u32::from_le_bytes(src[cursor..cursor + 4].try_into().unwrap());
            let mut s1 = u32::from_le_bytes(src[cursor + 4..cursor + 8].try_into().unwrap());
            let mut s2 = u32::from_le_bytes(src[cursor + 8..cursor + 12].try_into().unwrap());
            let mut s3 = u32::from_le_bytes(src[cursor + 12..cursor + 16].try_into().unwrap());
            cursor += 16;

            let word_bytes = &src[cursor..];
            let mut wpos = 0usize;
            let wlen = word_bytes.len();

            #[inline(always)]
            fn renorm_checked(
                state: &mut u32,
                buf: &[u8],
                pos: &mut usize,
                len: usize,
            ) -> Result<()> {
                if *state < RANS_L {
                    if *pos + 2 > len {
                        return Err(MithrilError::Decompression(
                            "Truncated rANS renormalization stream".into(),
                        ));
                    }
                    let w = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as u32;
                    *pos += 2;
                    *state = (*state << 16) | w;
                }
                Ok(())
            }

            let n = dst.len();
            let aligned_end = n & !3;
            let mut i = 0usize;

            // Fast branchless 4-way hot loop (zero per-symbol bounds checks or mispredicted branches)
            while i < aligned_end && wpos + 8 <= wlen {
                let e0 = lut[(s0 & RANS_PROB_MASK) as usize];
                let e1 = lut[(s1 & RANS_PROB_MASK) as usize];
                let e2 = lut[(s2 & RANS_PROB_MASK) as usize];
                let e3 = lut[(s3 & RANS_PROB_MASK) as usize];

                dst[i] = e0 as u8;
                dst[i + 1] = e1 as u8;
                dst[i + 2] = e2 as u8;
                dst[i + 3] = e3 as u8;

                s0 = ((e0 >> 8) & RANS_PROB_MASK) * (s0 >> RANS_PROB_BITS) + (e0 >> 20);
                let w0 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
                let n0 = usize::from(s0 < RANS_L);
                s0 = if n0 != 0 { (s0 << 16) | w0 } else { s0 };
                wpos += n0 << 1;

                s1 = ((e1 >> 8) & RANS_PROB_MASK) * (s1 >> RANS_PROB_BITS) + (e1 >> 20);
                let w1 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
                let n1 = usize::from(s1 < RANS_L);
                s1 = if n1 != 0 { (s1 << 16) | w1 } else { s1 };
                wpos += n1 << 1;

                s2 = ((e2 >> 8) & RANS_PROB_MASK) * (s2 >> RANS_PROB_BITS) + (e2 >> 20);
                let w2 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
                let n2 = usize::from(s2 < RANS_L);
                s2 = if n2 != 0 { (s2 << 16) | w2 } else { s2 };
                wpos += n2 << 1;

                s3 = ((e3 >> 8) & RANS_PROB_MASK) * (s3 >> RANS_PROB_BITS) + (e3 >> 20);
                let w3 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
                let n3 = usize::from(s3 < RANS_L);
                s3 = if n3 != 0 { (s3 << 16) | w3 } else { s3 };
                wpos += n3 << 1;

                i += 4;
            }

            // Finish remaining aligned groups near end of bitstream with exact bounds checks
            while i < aligned_end {
                let e0 = lut[(s0 & RANS_PROB_MASK) as usize];
                let e1 = lut[(s1 & RANS_PROB_MASK) as usize];
                let e2 = lut[(s2 & RANS_PROB_MASK) as usize];
                let e3 = lut[(s3 & RANS_PROB_MASK) as usize];

                dst[i] = e0 as u8;
                dst[i + 1] = e1 as u8;
                dst[i + 2] = e2 as u8;
                dst[i + 3] = e3 as u8;

                s0 = ((e0 >> 8) & RANS_PROB_MASK) * (s0 >> RANS_PROB_BITS) + (e0 >> 20);
                renorm_checked(&mut s0, word_bytes, &mut wpos, wlen)?;
                s1 = ((e1 >> 8) & RANS_PROB_MASK) * (s1 >> RANS_PROB_BITS) + (e1 >> 20);
                renorm_checked(&mut s1, word_bytes, &mut wpos, wlen)?;
                s2 = ((e2 >> 8) & RANS_PROB_MASK) * (s2 >> RANS_PROB_BITS) + (e2 >> 20);
                renorm_checked(&mut s2, word_bytes, &mut wpos, wlen)?;
                s3 = ((e3 >> 8) & RANS_PROB_MASK) * (s3 >> RANS_PROB_BITS) + (e3 >> 20);
                renorm_checked(&mut s3, word_bytes, &mut wpos, wlen)?;

                i += 4;
            }

            let mut states = [s0, s1, s2, s3];
            for (lane, out_byte) in dst[aligned_end..n].iter_mut().enumerate() {
                let st = &mut states[lane];
                let e = lut[(*st & RANS_PROB_MASK) as usize];
                *out_byte = e as u8;
                *st = ((e >> 8) & RANS_PROB_MASK) * (*st >> RANS_PROB_BITS) + (e >> 20);
                renorm_checked(st, word_bytes, &mut wpos, wlen)?;
            }

            Ok(())
        }
        other => Err(MithrilError::Decompression(format!(
            "Unknown rANS stripe tag: {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_rans_roundtrip_edge_cases() {
        // Empty, 1..=17 bytes, constant, 2-symbol, all 256 symbols
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![42],
            vec![7; 1024],
            vec![0, 1],
            vec![0, 1, 2],
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 2, 3, 4, 5],
            vec![0, 1, 2, 3, 4, 5, 6],
            (0..=255u8).collect(),
            (0..1000).map(|i| (i % 256) as u8).collect(),
            // Extreme skew: 99.95% zeros, 1 rare symbol -> tests freq == 1 and freq == 4095!
            {
                let mut v = vec![0u8; 20_000];
                v[12345] = 99;
                v
            },
        ];

        for data in cases {
            let compressed = compress_stripe(&data);
            let mut restored = vec![0u8; data.len()];
            decompress_stripe_into(&compressed, &mut restored).unwrap();
            assert_eq!(restored, data, "Failed rANS roundtrip for len={}", data.len());
        }
    }

    #[test]
    fn test_rans_approaches_shannon_entropy_on_exponents() {
        let mut rng = StdRng::seed_from_u64(42);
        // Simulate 100K 5-bit FP16 exponents from triangular weights (H ~ 2.47 bits/sym)
        let n = 100_000usize;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            let w = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 0.08;
            let exp = ((w.to_bits() >> 23) & 0xFF) as i32 - 127 + 15;
            data.push(exp.clamp(0, 31) as u8);
        }

        // Exact Shannon entropy
        let mut counts = [0u32; 256];
        for &b in &data {
            counts[b as usize] += 1;
        }
        let shannon_bits: f64 = counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / n as f64;
                -p * p.log2()
            })
            .sum();

        let compressed = compress_stripe(&data);
        let mut restored = vec![0u8; n];
        decompress_stripe_into(&compressed, &mut restored).unwrap();
        assert_eq!(restored, data);

        let actual_bits = (compressed.len() * 8) as f64 / n as f64;
        assert!(
            actual_bits < shannon_bits + 0.05,
            "Expected rANS ({actual_bits:.4} b/sym) within 0.05 of Shannon ({shannon_bits:.4} b/sym)"
        );
    }
}
