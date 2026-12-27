//! End-to-end pipeline benchmarks for checkpoint compression.
//!
//! Tests full compress/decompress at realistic model sizes.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use mithril_checkpoint::compressed_safetensors::{CompressedSafetensors, MstReader, MstWriter};
use mithril_checkpoint::delta::{
    compress_structured_delta, compress_structured_trajectory, decompress_structured_delta,
    decompress_structured_trajectory, DeltaEncoder, DeltaEncoding,
};
use mithril_checkpoint::formats::SafetensorsWriter;
use mithril_checkpoint::pipeline::{CheckpointCompressor, CompressionConfig};
use mithril_checkpoint::streaming::StreamingCompressor;
use mithril_core::types::DType;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use tempfile::NamedTempFile;

/// Generate synthetic bf16 weights with realistic distribution.
fn generate_bf16_weights(rng: &mut StdRng, num_params: usize) -> Vec<u8> {
    let mut weights = Vec::with_capacity(num_params * 2);
    for _ in 0..num_params {
        let exp = (124 + rng.gen_range(0..8)) as u8;
        let sign = rng.gen_range(0u8..2);
        let mantissa = rng.gen_range(0u8..128);
        let val = ((sign as u16) << 15) | ((exp as u16) << 7) | (mantissa as u16);
        weights.extend_from_slice(&val.to_le_bytes());
    }
    weights
}

/// Generate synthetic fp32 weights.
fn generate_fp32_weights(rng: &mut StdRng, num_params: usize) -> Vec<u8> {
    let mut weights = Vec::with_capacity(num_params * 4);
    for _ in 0..num_params {
        let val: f32 = rng.gen_range(-0.1..0.1);
        weights.extend_from_slice(&val.to_le_bytes());
    }
    weights
}

/// Perturb 0.5% of weights (simulate gradient update).
fn perturb_weights(weights: &mut [u8], rng: &mut StdRng, bytes_per_param: usize) {
    let num_params = weights.len() / bytes_per_param;
    let num_to_change = num_params / 200; // 0.5%
    for _ in 0..num_to_change {
        let idx = rng.gen_range(0..num_params) * bytes_per_param;
        weights[idx] ^= rng.gen_range(1u8..=7);
    }
}

fn bench_standalone_compress(c: &mut Criterion) {
    let mut group = c.benchmark_group("standalone_compress");
    let compressor = CheckpointCompressor::new(CompressionConfig::default());
    let mut rng = StdRng::seed_from_u64(42);

    // ~33M params Float16 (66MB, like GTE-Small)
    let bf16_data = generate_bf16_weights(&mut rng, 33_000_000);
    group.throughput(Throughput::Bytes(bf16_data.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("bf16", "33M_params"),
        &bf16_data,
        |b, data| {
            b.iter(|| compressor.compress(data, DType::BFloat16).unwrap());
        },
    );

    // ~22M params Float32 (88MB, like DINOv2)
    let fp32_data = generate_fp32_weights(&mut rng, 22_000_000);
    group.throughput(Throughput::Bytes(fp32_data.len() as u64));
    group.bench_with_input(
        BenchmarkId::new("fp32", "22M_params"),
        &fp32_data,
        |b, data| {
            b.iter(|| compressor.compress(data, DType::Float32).unwrap());
        },
    );

    group.finish();
}

fn bench_delta_compress(c: &mut Criterion) {
    let mut group = c.benchmark_group("delta_compress");
    let compressor = CheckpointCompressor::new(CompressionConfig::default());
    let mut rng = StdRng::seed_from_u64(42);

    // 33M params bf16
    let baseline = generate_bf16_weights(&mut rng, 33_000_000);
    let mut step2 = baseline.clone();
    perturb_weights(&mut step2, &mut rng, 2);

    group.throughput(Throughput::Bytes(baseline.len() as u64));
    group.bench_function("bf16_33M_delta", |b| {
        b.iter(|| {
            compressor
                .compress_with_delta(&step2, DType::BFloat16, Some(&baseline))
                .unwrap()
        });
    });

    group.finish();
}

fn bench_xor_encode(c: &mut Criterion) {
    let mut group = c.benchmark_group("xor_encode");
    let mut rng = StdRng::seed_from_u64(42);

    for &size_mb in &[1, 10, 66, 256] {
        let size = size_mb * 1_000_000;
        let prev: Vec<u8> = (0..size).map(|_| rng.gen()).collect();
        let mut curr = prev.clone();
        perturb_weights(&mut curr, &mut rng, 1);

        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(
            BenchmarkId::new("xor", format!("{}MB", size_mb)),
            &(&prev, &curr),
            |b, &(prev, curr)| {
                b.iter(|| DeltaEncoder::encode(curr, Some(prev)));
            },
        );
    }

    group.finish();
}

fn bench_decompress(c: &mut Criterion) {
    let mut group = c.benchmark_group("decompress");
    let compressor = CheckpointCompressor::new(CompressionConfig::default());
    let mut rng = StdRng::seed_from_u64(42);

    let bf16_data = generate_bf16_weights(&mut rng, 33_000_000);
    let compressed = compressor.compress(&bf16_data, DType::BFloat16).unwrap();

    group.throughput(Throughput::Bytes(bf16_data.len() as u64));
    group.bench_function("bf16_33M", |b| {
        b.iter(|| {
            compressor
                .decompress(&compressed, DType::BFloat16, bf16_data.len())
                .unwrap()
        });
    });

    group.finish();
}

fn bench_xor_chunk_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("xor_chunk_size");
    let mut rng = StdRng::seed_from_u64(42);

    // Use 66MB (realistic GTE-Small size)
    let size = 66_000_000;
    let prev: Vec<u8> = (0..size).map(|_| rng.gen()).collect();
    let mut curr = prev.clone();
    // Perturb 0.5% of bytes
    for i in (0..size).step_by(200) {
        curr[i] ^= rng.gen_range(1u8..=7);
    }

    for &chunk_kb in &[16, 32, 64, 128, 256, 512, 1024] {
        let chunk_size = chunk_kb * 1024;
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(
            BenchmarkId::new("xor_par", format!("{}KB", chunk_kb)),
            &chunk_size,
            |b, &cs| {
                b.iter(|| {
                    let mut delta = vec![0u8; size];
                    delta
                        .par_chunks_mut(cs)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            let offset = chunk_idx * cs;
                            for (i, byte) in chunk.iter_mut().enumerate() {
                                *byte = curr[offset + i] ^ prev[offset + i];
                            }
                        });
                    delta
                });
            },
        );
    }

    group.finish();
}

/// Generate realistic dense AdamW weight pairs for bf16, fp16, and fp32.
///
/// Every weight is nudged by a small gradient update (`~N(0, lr)`), including crossings
/// across power-of-2 exponent boundaries and zero.
fn generate_dense_adamw_bf16(rng: &mut StdRng, num_params: usize) -> (Vec<u8>, Vec<u8>) {
    let mut prev = Vec::with_capacity(num_params * 2);
    let mut curr = Vec::with_capacity(num_params * 2);
    for _ in 0..num_params {
        let w = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 0.08;
        let w_prev = (w.to_bits() >> 16) as u16;
        let step = (rng.gen::<f32>() - 0.5) * 6e-4;
        let w_curr = ((f32::from_bits((w_prev as u32) << 16) + step).to_bits() >> 16) as u16;
        prev.extend_from_slice(&w_prev.to_le_bytes());
        curr.extend_from_slice(&w_curr.to_le_bytes());
    }
    (prev, curr)
}

/// Convert `f32` to IEEE-754 binary16 (FP16) bits for realistic benchmark generation.
#[inline]
fn f32_to_fp16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03FF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn generate_dense_adamw_fp16(rng: &mut StdRng, num_params: usize) -> (Vec<u8>, Vec<u8>) {
    let mut prev = Vec::with_capacity(num_params * 2);
    let mut curr = Vec::with_capacity(num_params * 2);
    for _ in 0..num_params {
        let w = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 0.08;
        let step = (rng.gen::<f32>() - 0.5) * 6e-4;
        prev.extend_from_slice(&f32_to_fp16_bits(w).to_le_bytes());
        curr.extend_from_slice(&f32_to_fp16_bits(w + step).to_le_bytes());
    }
    (prev, curr)
}

fn generate_dense_adamw_fp32(rng: &mut StdRng, num_params: usize) -> (Vec<u8>, Vec<u8>) {
    let mut prev = Vec::with_capacity(num_params * 4);
    let mut curr = Vec::with_capacity(num_params * 4);
    for _ in 0..num_params {
        let w = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 0.05;
        let step = (rng.gen::<f32>() - 0.5) * 2e-4;
        prev.extend_from_slice(&w.to_le_bytes());
        curr.extend_from_slice(&(w + step).to_le_bytes());
    }
    (prev, curr)
}

fn bench_dense_adamw_deltas(c: &mut Criterion) {
    let mut group = c.benchmark_group("dense_adamw_delta");
    group.sample_size(20);
    let compressor = CheckpointCompressor::new(CompressionConfig::default());
    let mut rng = StdRng::seed_from_u64(1337);

    // 10M params BF16 (20MB)
    let (bf16_prev, bf16_curr) = generate_dense_adamw_bf16(&mut rng, 10_000_000);
    // 10M params FP16 (20MB)
    let (fp16_prev, fp16_curr) = generate_dense_adamw_fp16(&mut rng, 10_000_000);
    // 5M params FP32 (20MB)
    let (fp32_prev, fp32_curr) = generate_dense_adamw_fp32(&mut rng, 5_000_000);

    // Report exact lossless compression ratios before timing
    for (label, dtype, prev, curr) in [
        ("bf16_20MB", DType::BFloat16, &bf16_prev, &bf16_curr),
        ("fp16_20MB", DType::Float16, &fp16_prev, &fp16_curr),
        ("fp32_20MB", DType::Float32, &fp32_prev, &fp32_curr),
    ] {
        let xor_c = compressor
            .compress_with_delta(curr, dtype, Some(prev))
            .unwrap();
        let oz_c = compress_structured_delta(
            curr,
            Some(prev),
            dtype,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            false,
        )
        .unwrap();
        let oz_bypass_c = compress_structured_delta(
            curr,
            Some(prev),
            dtype,
            DeltaEncoding::FloatOrderedZigZag,
            3,
            true,
        )
        .unwrap();

        // Verify byte-for-byte lossless roundtrips
        assert_eq!(
            decompress_structured_delta(&oz_c, dtype, curr.len(), Some(prev)).unwrap(),
            *curr
        );
        assert_eq!(
            decompress_structured_delta(&oz_bypass_c, dtype, curr.len(), Some(prev)).unwrap(),
            *curr
        );

        let orig = curr.len() as f64;
        eprintln!(
            "[dense_adamw {label}] XOR={:.2}x ({} B) | OrderedZigZag={:.2}x ({} B) | OrderedZigZag+Bypass={:.2}x ({} B)",
            orig / xor_c.len() as f64,
            xor_c.len(),
            orig / oz_c.len() as f64,
            oz_c.len(),
            orig / oz_bypass_c.len() as f64,
            oz_bypass_c.len()
        );
    }

    // Standalone ZipNN exponent-aligned comparison on 20MB BF16, FP16 & FP32
    for (label, dtype, data) in [
        ("bf16_20MB", DType::BFloat16, &bf16_curr),
        ("fp16_20MB", DType::Float16, &fp16_curr),
        ("fp32_20MB", DType::Float32, &fp32_curr),
    ] {
        let std_c = compressor.compress(data, dtype).unwrap();
        let zipnn_c = compressor
            .compress_exponent_aligned(data, dtype, true)
            .unwrap();
        assert_eq!(
            compressor.decompress(&zipnn_c, dtype, data.len()).unwrap(),
            *data
        );
        let orig = data.len() as f64;
        eprintln!(
            "[standalone {label}] Legacy={:.2}x ({} B) | ExpAligned+Bypass={:.2}x ({} B)",
            orig / std_c.len() as f64,
            std_c.len(),
            orig / zipnn_c.len() as f64,
            zipnn_c.len()
        );
    }

    // Throughput benchmarks
    group.throughput(Throughput::Bytes(bf16_curr.len() as u64));
    group.bench_function("bf16_xor_legacy", |b| {
        b.iter(|| {
            compressor
                .compress_with_delta(&bf16_curr, DType::BFloat16, Some(&bf16_prev))
                .unwrap()
        });
    });
    group.bench_function("bf16_ordered_zigzag_bypass", |b| {
        b.iter(|| {
            compress_structured_delta(
                &bf16_curr,
                Some(&bf16_prev),
                DType::BFloat16,
                DeltaEncoding::FloatOrderedZigZag,
                3,
                true,
            )
            .unwrap()
        });
    });
    let bf16_oz_frame = compress_structured_delta(
        &bf16_curr,
        Some(&bf16_prev),
        DType::BFloat16,
        DeltaEncoding::FloatOrderedZigZag,
        3,
        true,
    )
    .unwrap();
    group.bench_function("bf16_ordered_zigzag_decompress", |b| {
        b.iter(|| {
            decompress_structured_delta(
                &bf16_oz_frame,
                DType::BFloat16,
                bf16_curr.len(),
                Some(&bf16_prev),
            )
            .unwrap()
        });
    });

    group.throughput(Throughput::Bytes(fp32_curr.len() as u64));
    group.bench_function("fp32_xor_legacy", |b| {
        b.iter(|| {
            compressor
                .compress_with_delta(&fp32_curr, DType::Float32, Some(&fp32_prev))
                .unwrap()
        });
    });
    group.bench_function("fp32_ordered_zigzag_bypass", |b| {
        b.iter(|| {
            compress_structured_delta(
                &fp32_curr,
                Some(&fp32_prev),
                DType::Float32,
                DeltaEncoding::FloatOrderedZigZag,
                3,
                true,
            )
            .unwrap()
        });
    });

    // 2-step ULPack momentum trajectory benchmark (FP32, 5M params = 20MB, beta1 = 0.9)
    let mut traj_step0 = Vec::with_capacity(5_000_000 * 4);
    let mut traj_step1 = Vec::with_capacity(5_000_000 * 4);
    let mut traj_step2 = Vec::with_capacity(5_000_000 * 4);
    for _ in 0..5_000_000 {
        let w0 = (rng.gen::<f32>() + rng.gen::<f32>() - 1.0) * 0.05;
        let vel = (rng.gen::<f32>() - 0.5) * 4e-4;
        let noise = (rng.gen::<f32>() - 0.5) * 4e-5;
        let w1 = w0 + vel;
        let w2 = w1 + vel * 0.9 + noise;
        traj_step0.extend_from_slice(&w0.to_le_bytes());
        traj_step1.extend_from_slice(&w1.to_le_bytes());
        traj_step2.extend_from_slice(&w2.to_le_bytes());
    }
    let traj_xor = compressor
        .compress_with_delta(&traj_step2, DType::Float32, Some(&traj_step1))
        .unwrap();
    let traj_1step = compress_structured_delta(
        &traj_step2,
        Some(&traj_step1),
        DType::Float32,
        DeltaEncoding::FloatOrderedZigZag,
        3,
        true,
    )
    .unwrap();
    let traj_2step = compress_structured_trajectory(
        &traj_step2,
        &traj_step1,
        Some(&traj_step0),
        DType::Float32,
        3,
        true,
    )
    .unwrap();
    assert_eq!(
        decompress_structured_trajectory(
            &traj_2step,
            DType::Float32,
            traj_step2.len(),
            Some(&traj_step1),
            Some(&traj_step0)
        )
        .unwrap(),
        traj_step2
    );
    let orig_traj = traj_step2.len() as f64;
    eprintln!(
        "[momentum_traj fp32_20MB] XOR={:.2}x ({} B) | 1-step OrderedZigZag={:.2}x ({} B) | 2-step ULPack Trajectory={:.2}x ({} B)",
        orig_traj / traj_xor.len() as f64,
        traj_xor.len(),
        orig_traj / traj_1step.len() as f64,
        traj_1step.len(),
        orig_traj / traj_2step.len() as f64,
        traj_2step.len()
    );

    group.throughput(Throughput::Bytes(bf16_curr.len() as u64));
    group.bench_function("bf16_standalone_legacy", |b| {
        b.iter(|| compressor.compress(&bf16_curr, DType::BFloat16).unwrap());
    });
    group.bench_function("bf16_standalone_exp_aligned_bypass", |b| {
        b.iter(|| {
            compressor
                .compress_exponent_aligned(&bf16_curr, DType::BFloat16, true)
                .unwrap()
        });
    });

    group.throughput(Throughput::Bytes(traj_step2.len() as u64));
    group.bench_function("fp32_trajectory_2step", |b| {
        b.iter(|| {
            compress_structured_trajectory(
                &traj_step2,
                &traj_step1,
                Some(&traj_step0),
                DType::Float32,
                3,
                true,
            )
            .unwrap()
        });
    });

    group.finish();
}

fn bench_streaming_and_mst(c: &mut Criterion) {
    let mut group = c.benchmark_group("streaming_and_mst");
    group.sample_size(15);
    let mut rng = StdRng::seed_from_u64(2026);

    // 16 MB realistic BF16 tensor for streaming compression/decompression
    let bf16_16mb = generate_bf16_weights(&mut rng, 8_000_000);
    group.throughput(Throughput::Bytes(bf16_16mb.len() as u64));

    group.bench_function("streaming_bf16_16mb_compress", |b| {
        let mut sc =
            StreamingCompressor::new(CompressionConfig::default()).with_exponent_aligned(true);
        b.iter(|| {
            let mut w = sc.begin(DType::BFloat16);
            for chunk in bf16_16mb.chunks(256 * 1024) {
                w.write_chunk(chunk).unwrap();
            }
            w.finish().unwrap()
        });
    });

    let stream_compressed = {
        let mut sc =
            StreamingCompressor::new(CompressionConfig::default()).with_exponent_aligned(true);
        let mut w = sc.begin(DType::BFloat16);
        for chunk in bf16_16mb.chunks(256 * 1024) {
            w.write_chunk(chunk).unwrap();
        }
        w.finish().unwrap()
    };
    eprintln!(
        "[streaming bf16_16MB] ratio={:.2}x ({} B -> {} B)",
        bf16_16mb.len() as f64 / stream_compressed.len() as f64,
        bf16_16mb.len(),
        stream_compressed.len()
    );

    group.bench_function("streaming_bf16_16mb_decompress", |b| {
        b.iter(|| StreamingCompressor::decompress(&stream_compressed, DType::BFloat16).unwrap());
    });

    // Multi-tensor .safetensors -> .mst -> read_all benchmark (32 x 512 KB = 16 MB BF16)
    let st_file = NamedTempFile::new().unwrap();
    let mst_file = NamedTempFile::new().unwrap();
    let mut st_writer = SafetensorsWriter::new();
    for i in 0..32 {
        let slice = &bf16_16mb[i * 500_000..(i + 1) * 500_000];
        st_writer.add_tensor(
            format!("layers.{i}.mlp.weight"),
            slice.to_vec(),
            DType::BFloat16,
            vec![500, 500],
        );
    }
    st_writer.write_file(st_file.path()).unwrap();

    group.bench_function("mst_compress_file_32tensors_16mb", |b| {
        b.iter(|| {
            CompressedSafetensors::compress_file(
                st_file.path(),
                mst_file.path(),
                CompressionConfig::default(),
            )
            .unwrap()
        });
    });

    CompressedSafetensors::compress_file(
        st_file.path(),
        mst_file.path(),
        CompressionConfig::default(),
    )
    .unwrap();

    group.bench_function("mst_read_all_32tensors_16mb", |b| {
        b.iter(|| {
            let mut reader = MstReader::open(mst_file.path()).unwrap();
            reader.read_all().unwrap()
        });
    });

    // Also keep MstWriter imported cleanly
    let _ = MstWriter::new();

    group.finish();
}

criterion_group!(
    benches,
    bench_standalone_compress,
    bench_delta_compress,
    bench_xor_encode,
    bench_decompress,
    bench_xor_chunk_sizes,
    bench_dense_adamw_deltas,
    bench_streaming_and_mst,
);
criterion_main!(benches);
