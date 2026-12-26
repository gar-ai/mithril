# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Performance & Codecs

#### mithril-checkpoint
- Pure-Rust branchless **8-way independent-stream 11-bit rANS** (`rans.rs`, `arXiv:2201.02514`) with thread-local scratch reuse, 8 KB L1-resident decode LUT, and zero-bounds-check hot loop, plus `MDF1` v2 per-plane rANS coding (full `MDF1` v1 backwards compatibility)
- **Branchless Chunk-Parallel Exponent-Conditioned Variable-$k$ Rice-Split + Dual-Context rANS (`MDF2` v2)** over order-preserving IEEE-754 ULP ZigZag deltas (`oa:W1587231161`, `arXiv:2610.14184`), conditioning $k(e_{\text{prev}})$ via fractional-$\log_2$ unbiased Shannon estimation
- **6-point optimal $\alpha$-grid ULPack trajectory predictor** ($\alpha \in \{0, \frac{1}{4}, \frac{1}{2}, \frac{3}{4}, \frac{7}{8}, 1\}$): **2.00x @ 2.22 GiB/s** on 2-step momentum FP32, **5.00x @ 1.94 GiB/s** (`1.89 GiB/s` dec) on dense AdamW BF16, **2.79x** on dense FP16, **1.80x @ 2.66 GiB/s** on dense FP32
- ZipNN-style exponent-aligned bit rotation + mantissa entropy bypass + true FP16 bit-plane split (`arXiv:2411.05239`): **1.52x @ 3.62 GiB/s** standalone BF16 (**13.4x faster** than legacy zstd) and **2.38 GiB/s** on sparse 33M BF16 deltas

#### mithril-dedup
- Zero-allocation single-pass SWAR ASCII lowercasing + polynomial rolling shingling
- Explicit **ARM64 NEON** (`vmlaq_u32`/`vminq_u32`) and runtime-dispatched **x86_64 AVX2** SIMD MinHash permutations (`387 ns` for 128 perms, **14.1x** faster), plus One-Permutation Hashing + Optimal Densification (`arXiv:1703.04664`) and SuperMinHash (`arXiv:1706.05698`)
- Flat contiguous `u32` signature matrices, fused L1-hot band hashing, parallel verified open-addressed $O(B)$ LSH clustering, and zero-singleton `UnionFind::duplicate_clusters`: **5.28M–6.32M docs/sec** on 10k documents (**12.9x–18.8x** faster)

#### mithril-python
- Exposed `compress_exponent_aligned`, `DeltaCompressor.for_training()`, `MinHashStrategy` (`simd_linear` / `oph` / `super_minhash`), and GIL-releasing `py.allow_threads` + `PyBytes`

## [0.1.0] - 2024-12-27

### Added

#### mithril-checkpoint
- Lossless bf16/fp16 checkpoint compression at 2+ GiB/s throughput
- Delta encoding between training steps achieving 10-3500x compression ratios
- Lossy quantization support (INT8, FP16, FP8) with configurable error bounds
- PyTorch Distributed Checkpoint (DCP) integration for FSDP workloads
- S3-compatible storage backend (AWS S3, MinIO, etc.)
- Safetensors read support for HuggingFace model loading
- Byte grouping optimization for better compression of floating-point data

#### mithril-dedup
- MinHash/LSH near-duplicate detection at 400-600K documents/second
- Semantic deduplication with HNSW index for embedding-based similarity
- Optional Candle backend for native Rust embeddings (no Python required)
- Parquet input/output with HuggingFace Datasets compatibility
- JSON Lines (JSONL) input/output support
- CLI tool: `mithril-dedup --input data.jsonl --output deduped.jsonl`
- Configurable Jaccard similarity threshold (default 0.85)

#### mithril-cache
- TorchInductor cache directory management for torch.compile
- Triton kernel cache interception via environment variables
- vLLM kernel cache manager (`VllmCacheManager`)
- SGLang kernel cache manager (`SglangCacheManager`)
- Content-addressable storage with Blake3 hashing
- LRU eviction to prevent unbounded cache growth
- S3-compatible remote cache backend

#### mithril-python
- Python bindings for all modules via PyO3
- `CheckpointCompressor` for compress/decompress operations
- `DeltaCompressor` for delta encoding between checkpoints
- `Deduplicator` for text deduplication with MinHash/LSH
- `SemanticDeduplicator` for embedding-based deduplication
- `CacheManager` for torch.compile cache management
- `ContentStore` for content-addressable storage
- `save_compressed()` / `load_compressed()` for DCP integration
- Lazy loading for optional torch dependency

#### mithril-core
- Shared `LocalStorage` backend for all crates
- Zstd compression with configurable levels
- XxHash for fast hashing
- S3Storage backend with async operations
- Common error types and result handling

### Performance

| Component | Metric | Value |
|-----------|--------|-------|
| Checkpoint compress | Throughput | 2.0-2.4 GiB/s |
| Checkpoint decompress | Throughput | 2.0 GiB/s |
| Delta encoding | Compression ratio | 10-3500x |
| Deduplication | Throughput | 400-600K docs/sec |
| Content store | Write speed | 70+ MB/s |
| Cache key generation | Rate | 4M keys/sec |

### Technical Notes

- Minimum Rust version: 1.75
- Python support: 3.9+
- License: MIT OR Apache-2.0
