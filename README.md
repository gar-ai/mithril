# Mithril

**High-performance ML infrastructure toolkit for checkpoint compression, dataset deduplication, and torch.compile caching.**

Built in Rust. Exposed to Python via PyO3. Designed for training pipelines where storage and I/O are the bottleneck.

---

## Why Mithril

Training large models produces enormous checkpoints every N steps. Mithril exploits the structure of floating-point weights -- separating exponent and mantissa bytes before compression, then XOR-encoding consecutive checkpoints to produce sparse delta buffers that compress to near-nothing. The result: **141x compression between training steps** with byte-for-byte lossless roundtrips.

## Key Features

- **Checkpoint compression** -- ZipNN-style exponent-aligned bit rotation (`rotate_left(1)`), pure-Rust branchless 8-way independent-stream 11-bit rANS (`arXiv:2201.02514`) with thread-local scratch reuse, and Shannon-entropy mantissa bypass achieving **1.52x @ 3.62 GiB/s** standalone BF16 compression (**13.4x faster** than legacy zstd)
- **Training-aware delta encoding** -- Branchless exponent-conditioned variable-$k$ Rice-Split + dual-context 8-way rANS over order-preserving IEEE-754 ULP ZigZag deltas + 6-point $\alpha$-grid ULPack momentum trajectory prediction (`arXiv:2610.14184`): **5.00x @ 1.94 GiB/s** on dense 100%-updated AdamW BF16 (**37.0% smaller than XOR**), **2.79x** on dense FP16, **1.80x @ 2.66 GiB/s** on dense FP32, **2.00x @ 2.22 GiB/s** on 2-step momentum FP32, plus **2.38 GiB/s** / 141x on sparse updates
- **Dataset deduplication** -- Single-pass printable-ASCII + SWAR lowercasing rolling shingling, ARM64 NEON / x86_64 AVX2 SIMD universal MinHash (**387 ns** / 128 perms) / One-Permutation Hashing + Optimal Densification / SuperMinHash, flat contiguous `u32` signature matrices, and fused L1-hot parallel verified compact open-addressed $O(B)$ LSH clustering at **5.28M–6.32M docs/sec**, plus bounded-memory streaming JSONL deduplication with zero-DOM extraction and band-parallel Bloom LSH (`arXiv:1903.12525`) at **2.75M docs/sec** (**17.3x** faster)
- **torch.compile caching** -- Manages TorchInductor and Triton compilation caches with parallel-Rayon BLAKE3 content-addressable storage (**19.4–20.2 GiB/s** 1 MB reads, **5.6–6.6 GiB/s** 1 MB puts/hashing, **12.5 µs** end-to-end keygen+CAS lookup), zero-alloc stack-hashed cache keys (**205 ns**), and a slab-allocated intrusive doubly-linked LRU cache with $O(1)$ stats (**24.8 ns**, **21.4x** faster)
- **Lossless guarantees** -- Every roundtrip is verified byte-for-byte identical
- **Python bindings** -- Full API exposed via PyO3 with `maturin develop`

## Benchmarks

All measurements on Apple Silicon, zstd level 3.

### Checkpoint Compression & Dense AdamW Deltas (20 MB Tensors, 100% Updated)

| Workload | Legacy / Raw XOR | Mithril SOTA (`MDF1` v2 / `MDF2` v2) | Gain |
|---|---|---|---|
| Standalone BF16 (`ExpAligned` + 8-way rANS + bypass) | 1.40x @ 278 MiB/s | **1.52x @ 3.62 GiB/s** | **13.4x faster, 7.9% smaller** |
| Standalone FP32 (`ExpAligned` + 8-way rANS + bypass) | 1.17x | **1.21x** | **3.2% smaller** |
| Dense AdamW BF16 delta (`ExpRice` + 8-way rANS) | 3.15x @ 294 MiB/s | **5.00x @ 1.94 GiB/s** | **6.8x faster, 37.0% smaller** |
| Dense AdamW BF16 decompress | — | **1.89 GiB/s** | 100% bit-exact |
| Dense AdamW FP16 delta (`ExpRice` + 8-way rANS) | 1.98x | **2.79x** | **29.0% smaller** |
| Dense AdamW FP32 delta (`ExpRice` + 8-way rANS) | 1.58x @ 449 MiB/s | **1.80x @ 2.66 GiB/s** | **6.1x faster, 12.1% smaller** |
| 2-step AdamW Momentum FP32 (6-pt `ULPack` + `ExpRice` + rANS) | 1.53x (XOR) / 1.71x (1-step) | **2.00x @ 2.22 GiB/s** | **23.9% smaller than XOR** |
| Sparse 0.5% BF16 delta (33M params / 66 MB) | 904 MiB/s | **2.38 GiB/s** | **2.69x faster** |
| Streaming BF16 (`MSTS` v2 8-way rANS + bypass, 16 MB in 256 KB chunks) | 1.38x @ 218 MiB/s (`577 MiB/s` dec) | **1.45x @ 1.15 GiB/s** (**3.43 GiB/s** dec) | **5.39x comp / 6.09x dec, 5.2% smaller** |
| Multi-tensor `.safetensors` → `.mst` / `read_all` (32 tensors, 16 MB BF16) | 141 MiB/s (`1.18 GiB/s` read) | **458 MiB/s** (**3.28 GiB/s** read) | **3.25x write / 2.77x read** |

### Hero Demo -- 256 MB bf16 Synthetic Model (10 Training Steps)

| Step | Naive (torch.save) | Mithril | Compression |
|---|---|---|---|
| Step 1 (standalone) | 256 MB | 197 MB | 1.3x |
| Steps 2-10 (delta) | 256 MB each | ~1.8 MB each | **141-142x** |
| **Total (10 steps)** | **2.68 GB** | **219 MB** | **12.2x overall** |

Delta steps achieve **99.3% storage savings**. All roundtrips byte-for-byte identical.

### Real Model Weights

| Model | Type | Standalone | Delta (0.5% perturbation) |
|---|---|---|---|
| GTE-Small (33M) | Float16 | 1.2-2.2x | 141-142x |
| DINOv2-Small (22M) | Float32 | 1.2-2.2x | 141-142x |
| MiniLM-L6 (22M) | Float32 | 1.2-2.2x | 141-142x |
| BGE-Small-EN (33M) | Float16 | 1.2-2.2x | 141-142x |

### Dataset Deduplication (`dedup_bench`, 128 Permutations)

| Benchmark | Baseline | Optimized | Speedup |
|---|---|---|---|
| `minhash/signature_128` (23w, NEON + SWAR) | 5.47 µs | **387 ns** | **14.1x** |
| `minhash/signature_256` (23w, NEON + SWAR) | 9.55 µs | **670 ns** | **14.3x** |
| `minhash/signature_128_long_500w` (NEON / `OPH+OD`) | — | **9.36 µs / 8.36 µs** | **3.8x NEON / $O(|T| + k)$** |
| `dedup_pipeline/1000` (30% duplicates) | 594K docs/sec | **4.05M docs/sec** | **6.82x** |
| `dedup_pipeline/10000` (30% duplicates) | 411K docs/sec | **5.28M docs/sec** | **12.9x** |
| `throughput/10k_docs` (flat `u32` + parallel open-addr LSH) | 337K docs/sec | **6.32M docs/sec** | **18.8x** |
| `streaming/jsonl_10k_docs` (zero-DOM JSONL + band-parallel Bloom LSH) | 159K docs/sec | **2.75M docs/sec** | **17.3x** |

### Compilation Cache (`cache_bench`)

| Benchmark | Baseline | Optimized | Speedup |
|---|---|---|---|
| `cache_key/to_storage_key` (stack-buffered BLAKE3) | 640 ns | **205 ns** | **3.12x** |
| `cache_key/serialization_roundtrip` | 418 ns | **91.4 ns** | **4.57x** |
| `lru_cache/put_1000_entries` (slab intrusive DLL + fast hash) | 429 µs | **140 µs** | **3.07x** |
| `lru_mixed_workload/hot_set_reuse_1000ops` | 538 µs | **81.1 µs** | **6.63x** |
| `cache_manager/stats` ($O(1)$ incremental `total_hits`) | 530 ns | **24.8 ns** | **21.4x** |
| `content_store_1mb/compute_address_1mb` (parallel Rayon BLAKE3) | 1.25 GiB/s | **6.60 GiB/s** | **5.27x** |
| `content_store_1mb/put_1mb` / `get_1mb` | 672 MiB/s / 3.29 GiB/s | **5.58 GiB/s / 19.37 GiB/s** | **8.50x / 5.88x** |
| `content_store/delete_256b` (race-free atomic rename) | 4.90 ms | **206 µs** | **23.8x** |
| `lookup_latency/keygen_then_cas_lookup` | 70.1 µs | **12.5 µs** | **5.60x** |

## Quick Start

### Build from Source (Rust)

```bash
git clone https://github.com/your-org/mithril.git
cd mithril
cargo build --release
```

### Python (via maturin)

```bash
cd crates/mithril-python
pip install maturin
maturin develop --release
```

After installation, `import mithril` is available in Python.

## Usage

### Python

```python
import mithril

# --- Checkpoint Compression ---
config = mithril.CompressionConfig(zstd_level=3, byte_grouping=True)
compressor = mithril.CheckpointCompressor(config)

# Compress raw tensor bytes with ZipNN exponent alignment + mantissa entropy bypass
compressed = compressor.compress_exponent_aligned(raw_bytes, "bf16", entropy_bypass=True)
decompressed = compressor.decompress(compressed, "bf16", len(raw_bytes))
assert decompressed == raw_bytes  # byte-for-byte identical

# Delta compression tuned for dense AdamW/SGD training updates
delta = mithril.DeltaCompressor.for_training()
_, stats1 = delta.compress_checkpoint("step_100", checkpoint_bytes, dtype="bf16")
_, stats2 = delta.compress_checkpoint("step_200", checkpoint_bytes_v2, dtype="bf16")
print(f"Delta ratio: {stats2.ratio:.2f}x")

# --- Dataset Deduplication ---
# strategy: "simd_linear" (default), "oph" (One-Permutation + Optimal Densification), or "super_minhash"
config = mithril.DedupConfig(threshold=0.85, strategy="simd_linear")
deduplicator = mithril.Deduplicator(config)
result = deduplicator.deduplicate(["doc1", "doc1 copy", "doc2"])
print(f"Keep: {result.keep_indices}")       # [0, 2]
print(f"Duplicates: {result.stats.duplicate_count}")  # 1

# --- Cache Management ---
config = mithril.CacheConfig("/tmp/mithril-cache")
config = config.with_inductor(True).with_triton(True)
manager = mithril.CacheManager(config)
print(manager.stats())
```

### Rust

```rust
use mithril_checkpoint::{CheckpointCompressor, CompressionConfig};
use mithril_checkpoint::delta::DeltaCompressor;
use mithril_dedup::{Deduplicator, DedupConfig};
use mithril_core::types::DType;

// Standalone compression
let config = CompressionConfig::default();
let compressor = CheckpointCompressor::new(config);
let compressed = compressor.compress(&data, DType::BFloat16)?;
let decompressed = compressor.decompress(&compressed, DType::BFloat16, data.len())?;
assert_eq!(data, decompressed);

// Dense AdamW/SGD training delta compression (ULPack Ordered-ZigZag + entropy bypass)
let mut delta = DeltaCompressor::for_training(CompressionConfig::default());
let (blob, stats) = delta.compress_checkpoint_with_dtype("step_0", &weights, DType::BFloat16)?;
// ... after training step ...
let (blob2, stats2) = delta.compress_checkpoint_with_dtype("step_1", &weights_v2, DType::BFloat16)?;
// Or 2-step momentum trajectory prediction when step_0 and step_1 are both stored:
let (blob3, stats3) = delta.compress_with_trajectory("step_2", &weights_v3, "step_1", Some("step_0"), DType::BFloat16)?;

// Dataset deduplication (SimdLinear, OnePermutationDensified, or SuperMinHash)
let config = DedupConfig::with_threshold(0.85);
let dedup = Deduplicator::new(config);
let result = dedup.deduplicate_texts(&["doc1", "doc2", "doc1 copy"]);
println!("Unique: {:?}", result.keep_indices);
```

## Architecture

```
mithril/
  crates/
    mithril-core/         Shared types, compression, hashing, storage
    mithril-checkpoint/   Checkpoint compression pipeline
    mithril-dedup/        Dataset deduplication (MinHash/LSH)
    mithril-cache/        torch.compile cache management
    mithril-python/       PyO3 Python bindings
  examples/
    demo.rs               Hero demo: synthetic 256MB model, 10 training steps
    real_checkpoint_demo.rs   Compression on real HuggingFace safetensors
    real_dedup_demo.rs        Dedup on real HF datasets (AG News, CC News, etc.)
```

### The Core Insight: Byte Grouping

Neural network weights in bf16/fp16/fp32 formats store bytes interleaved: `[high0, low0, high1, low1, ...]` where the high byte contains the exponent and the low byte contains the mantissa. Exponents in trained models cluster tightly (most weights are small values near zero), but interleaving destroys that locality.

Mithril's byte grouping separates the streams: `[high0, high1, ..., low0, low1, ...]`. Now the exponent bytes form a highly repetitive sequence that zstd compresses aggressively. For 4-byte fp32 values, the same principle applies across all four byte lanes.

Combined with delta encoding (XOR between consecutive checkpoints), unchanged bytes become zeros. A checkpoint where 0.5% of parameters changed becomes >99% zeros after XOR -- and those zeros compress to almost nothing.

### Performance Details

- SIMD auto-vectorization via `chunks_exact` patterns for byte grouping and XOR operations
- Parallel processing with rayon for data above 1 MB
- Zero-copy `Cow<[u8]>` paths for dtypes that skip byte grouping (u8, i8, bool)
- Blake3 content-addressable hashing for cache deduplication
- 484+ tests across the workspace including property-based tests with proptest

## Running the Demos

```bash
# Hero demo: 256MB synthetic model, 10 training steps
# Shows side-by-side comparison of naive vs Mithril compression
cargo run --release --example demo

# Real model weights: compress actual HuggingFace safetensors
# Requires: python scripts/download_hf_fixtures.py --all
cargo run --release --example real_checkpoint_demo

# Real dataset dedup: MinHash/LSH on AG News, CC News, etc.
# Requires: python scripts/download_hf_fixtures.py --all
cargo run --release --example real_dedup_demo
```

## Project Structure

| Crate | Description |
|---|---|
| `mithril-core` | Shared infrastructure: types, compression backends (zstd, lz4), hashing (xxhash3, blake3), cloud storage (S3/GCS) |
| `mithril-checkpoint` | Checkpoint compression pipeline: byte grouping, delta encoding, safetensors/ONNX/GGUF format support, CLI |
| `mithril-dedup` | Dataset deduplication: MinHash, LSH, Bloom filters, semantic dedup (HNSW + optional Candle embeddings), Parquet/JSONL I/O |
| `mithril-cache` | Compilation cache management: TorchInductor/Triton hooks, content-addressable storage, LRU eviction, vLLM/SGLang kernel caches |
| `mithril-python` | PyO3 bindings exposing the full API to Python |

## Testing

```bash
# Run all tests
cargo test --workspace

# Run benchmarks
cargo bench --workspace --exclude mithril-python

# Run with real HuggingFace fixtures (downloads models and datasets)
python scripts/download_hf_fixtures.py --all
cargo test --workspace -- --ignored
```

## License

MIT OR Apache-2.0
