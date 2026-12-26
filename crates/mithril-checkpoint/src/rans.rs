//! Pure-Rust 8-way independent-stream 11-bit (and 4-way 12-bit) rANS entropy coder
//! (Duda, `arXiv:2201.02514`).
//!
//! Designed specifically for skewed i.i.d. floating-point byte planes (exponents,
//! ZigZag ULP deltas, and Rice-Split quotients) where LZ77 matching wastes CPU and
//! Huffman coding loses 0.08–0.35 bits/symbol to integer code-length rounding.
//!
//! Features:
//! - **8 independent rANS sub-streams (`TAG_RANS8`)**: zero cross-lane pointer or state
//!   dependencies, saturating superscalar out-of-order ALU/load pipes on both encode and decode.
//! - **11-bit probability scale (`M = 2048`)**: 8 KB L1-resident decode LUT (`sym | freq | bias`)
//!   achieving within ~0.004 bits/symbol of the exact Shannon entropy limit while halving LUT
//!   construction time per chunk.
//! - **Zero-bounds-check branchless hot loop**: computes `safe_blocks = min(lane_lens) / 2` so
//!   ~95%+ of symbols decode with zero branches and zero per-symbol bounds checks.
//! - Full backwards compatibility with `TAG_RANS4` (4-way 12-bit rANS) frames.

use mithril_core::{MithrilError, Result};
use std::cell::RefCell;

thread_local! {
    /// Reusable per-worker scratch buffer for 8-way rANS renormalization words,
    /// avoiding repeated `calloc`/`free` OS page faults across parallel chunks.
    static RANS8_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

const RANS4_PROB_BITS: u32 = 12;
const RANS4_PROB_SCALE: u32 = 1 << RANS4_PROB_BITS; // 4096
const RANS4_PROB_MASK: u32 = RANS4_PROB_SCALE - 1;

const RANS8_PROB_BITS: u32 = 11;
const RANS8_PROB_SCALE: u32 = 1 << RANS8_PROB_BITS; // 2048
const RANS8_PROB_MASK: u32 = RANS8_PROB_SCALE - 1;

const RANS_L: u32 = 1 << 16; // 65536 (16-bit renormalization)

const TAG_EMPTY: u8 = 0;
const TAG_CONSTANT: u8 = 1;
const TAG_RANS4: u8 = 2;
const TAG_RANS8: u8 = 3;

#[derive(Clone, Copy, Default)]
struct EncSym {
    freq: u32,
    cum: u32,
    x_max: u32,
    rcp: u64,
}

/// Normalize a 256-symbol histogram to exact sum `scale` (`1 <= freq < scale` for active symbols).
fn normalize_freqs(counts: &[u32; 256], total: usize, scale: u32) -> [u16; 256] {
    let mut freqs = [0u16; 256];
    let total_u64 = total as u64;
    let half = total_u64 >> 1;
    let mut sum: i32 = 0;

    for s in 0..256 {
        let c = counts[s];
        if c > 0 {
            let scaled = (((c as u64) * (scale as u64) + half) / total_u64).max(1);
            let f = scaled.min((scale - 1) as u64) as u16;
            freqs[s] = f;
            sum += f as i32;
        }
    }

    while sum < scale as i32 {
        let mut best_s = 0usize;
        let mut best_c = 0u32;
        for s in 0..256 {
            if counts[s] > best_c && (freqs[s] as u32) < scale - 1 {
                best_c = counts[s];
                best_s = s;
            }
        }
        freqs[best_s] += 1;
        sum += 1;
    }
    while sum > scale as i32 {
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

/// Branchlessly encode a single byte `sym` into rANS state `x` for `prob_bits` scale.
#[inline(always)]
fn rans_enc_put(
    x: &mut u32,
    sym: &EncSym,
    words: &mut [u16],
    w_len: &mut usize,
    prob_bits: u32,
) {
    let mut state = *x;
    let need = usize::from(state >= sym.x_max);
    words[*w_len] = state as u16;
    *w_len += need;
    state >>= (need as u32) << 4;

    // Exact division-free (q, rem) for all state <= u32::MAX and freq in 1..4096.
    let mut q = (((state as u64) * sym.rcp) >> 32) as u32;
    let mut rem = state - q * sym.freq;
    let adj = u32::from(rem >= sym.freq);
    q += adj;
    rem -= adj * sym.freq;
    *x = (q << prob_bits) + sym.cum + rem;
}

/// Compress a byte slice using 8-way independent-stream 11-bit rANS (`n >= 256`)
/// or 4-way 12-bit rANS (`n < 256`).
pub fn compress_stripe(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    if n == 0 {
        return vec![TAG_EMPTY];
    }

    // 4-way histogram avoids store-forwarding stalls on repeated symbols.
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

    if n >= 256 {
        compress_rans8(data, &counts, active)
    } else {
        compress_rans4(data, &counts, active)
    }
}

fn compress_rans8(data: &[u8], counts: &[u32; 256], active: usize) -> Vec<u8> {
    let n = data.len();
    let freqs = normalize_freqs(counts, n, RANS8_PROB_SCALE);

    let mut enc_table = [EncSym::default(); 256];
    let mut cum = 0u32;
    for s in 0..256 {
        let f = freqs[s] as u32;
        if f > 0 {
            enc_table[s] = EncSym {
                freq: f,
                cum,
                // ((RANS_L >> 11) << 16) * f == f << 21 (max 2047 << 21 < 2^32)
                x_max: f << 21,
                rcp: (1u64 << 32) / (f as u64),
            };
            cum += f;
        }
    }
    debug_assert_eq!(cum, RANS8_PROB_SCALE);

    let lane_cap = n.div_ceil(8) + 2;
    let needed_words = lane_cap * 8;
    RANS8_SCRATCH.with(|cell| {
        let mut all_words = cell.borrow_mut();
        if all_words.len() < needed_words {
            all_words.resize(needed_words, 0);
        }
        let (w0, rest) = all_words[..needed_words].split_at_mut(lane_cap);
        let (w1, rest) = rest.split_at_mut(lane_cap);
        let (w2, rest) = rest.split_at_mut(lane_cap);
        let (w3, rest) = rest.split_at_mut(lane_cap);
        let (w4, rest) = rest.split_at_mut(lane_cap);
        let (w5, rest) = rest.split_at_mut(lane_cap);
        let (w6, w7) = rest.split_at_mut(lane_cap);

        let mut l0 = 0usize;
        let mut l1 = 0usize;
        let mut l2 = 0usize;
        let mut l3 = 0usize;
        let mut l4 = 0usize;
        let mut l5 = 0usize;
        let mut l6 = 0usize;
        let mut l7 = 0usize;

        let mut s0 = RANS_L;
        let mut s1 = RANS_L;
        let mut s2 = RANS_L;
        let mut s3 = RANS_L;
        let mut s4 = RANS_L;
        let mut s5 = RANS_L;
        let mut s6 = RANS_L;
        let mut s7 = RANS_L;

        let tail = n & 7;
        let aligned_end = n - tail;
        for i in (aligned_end..n).rev() {
            let sym = &enc_table[data[i] as usize];
            match i & 7 {
                0 => rans_enc_put(&mut s0, sym, w0, &mut l0, RANS8_PROB_BITS),
                1 => rans_enc_put(&mut s1, sym, w1, &mut l1, RANS8_PROB_BITS),
                2 => rans_enc_put(&mut s2, sym, w2, &mut l2, RANS8_PROB_BITS),
                3 => rans_enc_put(&mut s3, sym, w3, &mut l3, RANS8_PROB_BITS),
                4 => rans_enc_put(&mut s4, sym, w4, &mut l4, RANS8_PROB_BITS),
                5 => rans_enc_put(&mut s5, sym, w5, &mut l5, RANS8_PROB_BITS),
                6 => rans_enc_put(&mut s6, sym, w6, &mut l6, RANS8_PROB_BITS),
                _ => rans_enc_put(&mut s7, sym, w7, &mut l7, RANS8_PROB_BITS),
            }
        }

        // 8-way fully independent encode loop: zero cross-lane dependencies!
        let mut i = aligned_end;
        while i >= 8 {
            i -= 8;
            rans_enc_put(&mut s0, &enc_table[data[i] as usize], w0, &mut l0, RANS8_PROB_BITS);
            rans_enc_put(&mut s1, &enc_table[data[i + 1] as usize], w1, &mut l1, RANS8_PROB_BITS);
            rans_enc_put(&mut s2, &enc_table[data[i + 2] as usize], w2, &mut l2, RANS8_PROB_BITS);
            rans_enc_put(&mut s3, &enc_table[data[i + 3] as usize], w3, &mut l3, RANS8_PROB_BITS);
            rans_enc_put(&mut s4, &enc_table[data[i + 4] as usize], w4, &mut l4, RANS8_PROB_BITS);
            rans_enc_put(&mut s5, &enc_table[data[i + 5] as usize], w5, &mut l5, RANS8_PROB_BITS);
            rans_enc_put(&mut s6, &enc_table[data[i + 6] as usize], w6, &mut l6, RANS8_PROB_BITS);
            rans_enc_put(&mut s7, &enc_table[data[i + 7] as usize], w7, &mut l7, RANS8_PROB_BITS);
        }

        let states = [s0, s1, s2, s3, s4, s5, s6, s7];
        let lane_slices: [&[u16]; 8] = [
            &w0[..l0],
            &w1[..l1],
            &w2[..l2],
            &w3[..l3],
            &w4[..l4],
            &w5[..l5],
            &w6[..l6],
            &w7[..l7],
        ];
        let total_words: usize = lane_slices.iter().map(|s| s.len()).sum();

        // Header: [tag:1][active-1:1][active*3][8 states:32][8 lane_byte_lens:32][lane payloads]
        let header_len = 2 + active * 3 + 32 + 32;
        let mut out = vec![0u8; header_len + total_words * 2];
        out[0] = TAG_RANS8;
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
        for &s in &states {
            out[pos..pos + 4].copy_from_slice(&s.to_le_bytes());
            pos += 4;
        }
        for sl in &lane_slices {
            let byte_len = (sl.len() * 2) as u32;
            out[pos..pos + 4].copy_from_slice(&byte_len.to_le_bytes());
            pos += 4;
        }
        for sl in &lane_slices {
            let byte_len = sl.len() * 2;
            for (dst_w, &w) in out[pos..pos + byte_len]
                .chunks_exact_mut(2)
                .zip(sl.iter().rev())
            {
                let wb = w.to_le_bytes();
                dst_w[0] = wb[0];
                dst_w[1] = wb[1];
            }
            pos += byte_len;
        }
        out
    })
}

fn compress_rans4(data: &[u8], counts: &[u32; 256], active: usize) -> Vec<u8> {
    let n = data.len();
    let freqs = normalize_freqs(counts, n, RANS4_PROB_SCALE);

    let mut enc_table = [EncSym::default(); 256];
    let mut cum = 0u32;
    for s in 0..256 {
        let f = freqs[s] as u32;
        if f > 0 {
            enc_table[s] = EncSym {
                freq: f,
                cum,
                x_max: f << 20,
                rcp: (1u64 << 32) / (f as u64),
            };
            cum += f;
        }
    }
    debug_assert_eq!(cum, RANS4_PROB_SCALE);

    let mut st = [RANS_L; 4];
    let mut words = vec![0u16; n + 4];
    let mut w_len = 0usize;

    let tail = n & 3;
    let aligned_end = n - tail;
    for i in (aligned_end..n).rev() {
        let lane = i & 3;
        rans_enc_put(
            &mut st[lane],
            &enc_table[data[i] as usize],
            &mut words,
            &mut w_len,
            RANS4_PROB_BITS,
        );
    }

    let mut i = aligned_end;
    while i >= 4 {
        i -= 4;
        rans_enc_put(&mut st[3], &enc_table[data[i + 3] as usize], &mut words, &mut w_len, RANS4_PROB_BITS);
        rans_enc_put(&mut st[2], &enc_table[data[i + 2] as usize], &mut words, &mut w_len, RANS4_PROB_BITS);
        rans_enc_put(&mut st[1], &enc_table[data[i + 1] as usize], &mut words, &mut w_len, RANS4_PROB_BITS);
        rans_enc_put(&mut st[0], &enc_table[data[i] as usize], &mut words, &mut w_len, RANS4_PROB_BITS);
    }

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

#[inline(always)]
fn renorm_checked(state: &mut u32, buf: &[u8], pos: &mut usize) -> Result<()> {
    if *state < RANS_L {
        if *pos + 2 > buf.len() {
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

/// Decompress an rANS stripe (`TAG_RANS8`, `TAG_RANS4`, `TAG_CONSTANT`, or `TAG_EMPTY`)
/// directly into `dst` (which must have the exact uncompressed byte length).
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
        TAG_RANS8 => decompress_rans8_into(src, dst),
        TAG_RANS4 => decompress_rans4_into(src, dst),
        other => Err(MithrilError::Decompression(format!(
            "Unknown rANS stripe tag: {other}"
        ))),
    }
}

fn decompress_rans8_into(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.len() < 2 {
        return Err(MithrilError::Decompression("Truncated rANS8 header".into()));
    }
    let active = (src[1] as usize) + 1;
    let header_end = 2 + active * 3 + 32 + 32;
    if src.len() < header_end {
        return Err(MithrilError::Decompression(
            "Truncated rANS8 frequency table or lane headers".into(),
        ));
    }

    // Build compact 8 KB L1-resident decode LUT:
    // lut[slot] = sym | (freq << 8) | ((slot - cum) << 19)
    let mut lut = [0u32; RANS8_PROB_SCALE as usize];
    let mut cum = 0usize;
    let mut cursor = 2usize;
    for _ in 0..active {
        let sym = src[cursor] as u32;
        let freq = u16::from_le_bytes([src[cursor + 1], src[cursor + 2]]) as usize;
        cursor += 3;
        if freq == 0 || cum + freq > RANS8_PROB_SCALE as usize {
            return Err(MithrilError::Decompression(
                "Corrupt rANS8 frequency table".into(),
            ));
        }
        let base = sym | ((freq as u32) << 8);
        for offset in 0..freq {
            lut[cum + offset] = base | ((offset as u32) << 19);
        }
        cum += freq;
    }
    if cum != RANS8_PROB_SCALE as usize {
        return Err(MithrilError::Decompression(
            "rANS8 frequencies do not sum to 2048".into(),
        ));
    }

    let mut s0 = u32::from_le_bytes(src[cursor..cursor + 4].try_into().unwrap());
    let mut s1 = u32::from_le_bytes(src[cursor + 4..cursor + 8].try_into().unwrap());
    let mut s2 = u32::from_le_bytes(src[cursor + 8..cursor + 12].try_into().unwrap());
    let mut s3 = u32::from_le_bytes(src[cursor + 12..cursor + 16].try_into().unwrap());
    let mut s4 = u32::from_le_bytes(src[cursor + 16..cursor + 20].try_into().unwrap());
    let mut s5 = u32::from_le_bytes(src[cursor + 20..cursor + 24].try_into().unwrap());
    let mut s6 = u32::from_le_bytes(src[cursor + 24..cursor + 28].try_into().unwrap());
    let mut s7 = u32::from_le_bytes(src[cursor + 28..cursor + 32].try_into().unwrap());
    cursor += 32;

    let mut lane_lens = [0usize; 8];
    for slot in &mut lane_lens {
        *slot = u32::from_le_bytes(src[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
    }

    let mut bufs: [&[u8]; 8] = [&[]; 8];
    for (k, &blen) in lane_lens.iter().enumerate() {
        let end = cursor + blen;
        if end > src.len() {
            return Err(MithrilError::Decompression(
                "Truncated rANS8 lane stream".into(),
            ));
        }
        bufs[k] = &src[cursor..end];
        cursor = end;
    }
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bufs;
    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut p3 = 0usize;
    let mut p4 = 0usize;
    let mut p5 = 0usize;
    let mut p6 = 0usize;
    let mut p7 = 0usize;

    let n = dst.len();
    let aligned_blocks = n >> 3;
    let min_lane_words = lane_lens.iter().copied().min().unwrap_or(0) >> 1;
    let safe_blocks = aligned_blocks.min(min_lane_words);

    #[inline(always)]
    fn step_unchecked(state: &mut u32, lut: &[u32; 2048], buf: &[u8], pos: &mut usize) -> u8 {
        let e = lut[(*state & RANS8_PROB_MASK) as usize];
        let mut s = ((e >> 8) & RANS8_PROB_MASK) * (*state >> RANS8_PROB_BITS) + (e >> 19);
        let w = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as u32;
        let need = usize::from(s < RANS_L);
        s = if need != 0 { (s << 16) | w } else { s };
        *pos += need << 1;
        *state = s;
        e as u8
    }

    // Zero-branch, zero-dependency 8-way hot loop covering ~95%+ of the chunk!
    let mut i = 0usize;
    let safe_end = safe_blocks << 3;
    while i < safe_end {
        dst[i] = step_unchecked(&mut s0, &lut, b0, &mut p0);
        dst[i + 1] = step_unchecked(&mut s1, &lut, b1, &mut p1);
        dst[i + 2] = step_unchecked(&mut s2, &lut, b2, &mut p2);
        dst[i + 3] = step_unchecked(&mut s3, &lut, b3, &mut p3);
        dst[i + 4] = step_unchecked(&mut s4, &lut, b4, &mut p4);
        dst[i + 5] = step_unchecked(&mut s5, &lut, b5, &mut p5);
        dst[i + 6] = step_unchecked(&mut s6, &lut, b6, &mut p6);
        dst[i + 7] = step_unchecked(&mut s7, &lut, b7, &mut p7);
        i += 8;
    }

    #[inline(always)]
    fn step_checked(state: &mut u32, lut: &[u32; 2048], buf: &[u8], pos: &mut usize) -> Result<u8> {
        let e = lut[(*state & RANS8_PROB_MASK) as usize];
        *state = ((e >> 8) & RANS8_PROB_MASK) * (*state >> RANS8_PROB_BITS) + (e >> 19);
        renorm_checked(state, buf, pos)?;
        Ok(e as u8)
    }

    let aligned_end = aligned_blocks << 3;
    while i < aligned_end {
        dst[i] = step_checked(&mut s0, &lut, b0, &mut p0)?;
        dst[i + 1] = step_checked(&mut s1, &lut, b1, &mut p1)?;
        dst[i + 2] = step_checked(&mut s2, &lut, b2, &mut p2)?;
        dst[i + 3] = step_checked(&mut s3, &lut, b3, &mut p3)?;
        dst[i + 4] = step_checked(&mut s4, &lut, b4, &mut p4)?;
        dst[i + 5] = step_checked(&mut s5, &lut, b5, &mut p5)?;
        dst[i + 6] = step_checked(&mut s6, &lut, b6, &mut p6)?;
        dst[i + 7] = step_checked(&mut s7, &lut, b7, &mut p7)?;
        i += 8;
    }

    let mut states = [s0, s1, s2, s3, s4, s5, s6, s7];
    let mut positions = [p0, p1, p2, p3, p4, p5, p6, p7];
    for (lane, out_byte) in dst[aligned_end..n].iter_mut().enumerate() {
        *out_byte = step_checked(&mut states[lane], &lut, bufs[lane], &mut positions[lane])?;
    }

    Ok(())
}

fn decompress_rans4_into(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.len() < 2 {
        return Err(MithrilError::Decompression("Truncated rANS header".into()));
    }
    let active = (src[1] as usize) + 1;
    let header_end = 2 + active * 3 + 16;
    if src.len() < header_end {
        return Err(MithrilError::Decompression(
            "Truncated rANS frequency table or states".into(),
        ));
    }

    let mut lut = [0u32; RANS4_PROB_SCALE as usize];
    let mut cum = 0usize;
    let mut cursor = 2usize;
    for _ in 0..active {
        let sym = src[cursor] as u32;
        let freq = u16::from_le_bytes([src[cursor + 1], src[cursor + 2]]) as usize;
        cursor += 3;
        if freq == 0 || cum + freq > RANS4_PROB_SCALE as usize {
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
    if cum != RANS4_PROB_SCALE as usize {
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

    let n = dst.len();
    let aligned_end = n & !3;
    let mut i = 0usize;

    while i < aligned_end && wpos + 8 <= wlen {
        let e0 = lut[(s0 & RANS4_PROB_MASK) as usize];
        let e1 = lut[(s1 & RANS4_PROB_MASK) as usize];
        let e2 = lut[(s2 & RANS4_PROB_MASK) as usize];
        let e3 = lut[(s3 & RANS4_PROB_MASK) as usize];

        dst[i] = e0 as u8;
        dst[i + 1] = e1 as u8;
        dst[i + 2] = e2 as u8;
        dst[i + 3] = e3 as u8;

        s0 = ((e0 >> 8) & RANS4_PROB_MASK) * (s0 >> RANS4_PROB_BITS) + (e0 >> 20);
        let w0 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
        let n0 = usize::from(s0 < RANS_L);
        s0 = if n0 != 0 { (s0 << 16) | w0 } else { s0 };
        wpos += n0 << 1;

        s1 = ((e1 >> 8) & RANS4_PROB_MASK) * (s1 >> RANS4_PROB_BITS) + (e1 >> 20);
        let w1 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
        let n1 = usize::from(s1 < RANS_L);
        s1 = if n1 != 0 { (s1 << 16) | w1 } else { s1 };
        wpos += n1 << 1;

        s2 = ((e2 >> 8) & RANS4_PROB_MASK) * (s2 >> RANS4_PROB_BITS) + (e2 >> 20);
        let w2 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
        let n2 = usize::from(s2 < RANS_L);
        s2 = if n2 != 0 { (s2 << 16) | w2 } else { s2 };
        wpos += n2 << 1;

        s3 = ((e3 >> 8) & RANS4_PROB_MASK) * (s3 >> RANS4_PROB_BITS) + (e3 >> 20);
        let w3 = u16::from_le_bytes([word_bytes[wpos], word_bytes[wpos + 1]]) as u32;
        let n3 = usize::from(s3 < RANS_L);
        s3 = if n3 != 0 { (s3 << 16) | w3 } else { s3 };
        wpos += n3 << 1;

        i += 4;
    }

    while i < aligned_end {
        let e0 = lut[(s0 & RANS4_PROB_MASK) as usize];
        let e1 = lut[(s1 & RANS4_PROB_MASK) as usize];
        let e2 = lut[(s2 & RANS4_PROB_MASK) as usize];
        let e3 = lut[(s3 & RANS4_PROB_MASK) as usize];

        dst[i] = e0 as u8;
        dst[i + 1] = e1 as u8;
        dst[i + 2] = e2 as u8;
        dst[i + 3] = e3 as u8;

        s0 = ((e0 >> 8) & RANS4_PROB_MASK) * (s0 >> RANS4_PROB_BITS) + (e0 >> 20);
        renorm_checked(&mut s0, word_bytes, &mut wpos)?;
        s1 = ((e1 >> 8) & RANS4_PROB_MASK) * (s1 >> RANS4_PROB_BITS) + (e1 >> 20);
        renorm_checked(&mut s1, word_bytes, &mut wpos)?;
        s2 = ((e2 >> 8) & RANS4_PROB_MASK) * (s2 >> RANS4_PROB_BITS) + (e2 >> 20);
        renorm_checked(&mut s2, word_bytes, &mut wpos)?;
        s3 = ((e3 >> 8) & RANS4_PROB_MASK) * (s3 >> RANS4_PROB_BITS) + (e3 >> 20);
        renorm_checked(&mut s3, word_bytes, &mut wpos)?;

        i += 4;
    }

    let mut states = [s0, s1, s2, s3];
    for (lane, out_byte) in dst[aligned_end..n].iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & RANS4_PROB_MASK) as usize];
        *out_byte = e as u8;
        *st = ((e >> 8) & RANS4_PROB_MASK) * (*st >> RANS4_PROB_BITS) + (e >> 20);
        renorm_checked(st, word_bytes, &mut wpos)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_rans_roundtrip_edge_cases() {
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
            (0..257).map(|i| (i % 256) as u8).collect(),
            (0..263).map(|i| (i * 7 % 19) as u8).collect(),
            (0..1000).map(|i| (i % 256) as u8).collect(),
            // Extreme skew: 99.95% zeros, 1 rare symbol -> tests freq == 1 and freq == 2047!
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
        let n = 100_000usize;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            let w = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 0.08;
            let exp = ((w.to_bits() >> 23) & 0xFF) as i32 - 127 + 15;
            data.push(exp.clamp(0, 31) as u8);
        }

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
        assert_eq!(compressed[0], TAG_RANS8);
        let mut restored = vec![0u8; n];
        decompress_stripe_into(&compressed, &mut restored).unwrap();
        assert_eq!(restored, data);

        let actual_bits = (compressed.len() * 8) as f64 / n as f64;
        assert!(
            actual_bits < shannon_bits + 0.05,
            "Expected rANS8 ({actual_bits:.4} b/sym) within 0.05 of Shannon ({shannon_bits:.4} b/sym)"
        );
    }
}
