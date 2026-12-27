//! Streaming deduplication for large-scale datasets.
//!
//! Processes documents in a streaming fashion without loading the entire dataset
//! into memory. Ideal for TB-scale datasets.
//!
//! ## Usage
//!
//! ```rust,no_run
//! use mithril_dedup::streaming::{StreamingConfig, StreamingProcessor};
//!
//! let config = StreamingConfig::default();
//! let mut processor = StreamingProcessor::new(config);
//!
//! // Process a file
//! let stats = processor.process_jsonl("input.jsonl", "output.jsonl", "text").unwrap();
//! println!("Processed {} docs, found {} unique", stats.total, stats.unique);
//! ```
//!
//! ## Incremental Processing
//!
//! For append-only datasets, save and restore the index state:
//!
//! ```rust,no_run
//! use mithril_dedup::streaming::{StreamingConfig, StreamingProcessor, IncrementalIndex};
//!
//! // First run: process initial data
//! let mut processor = StreamingProcessor::new(StreamingConfig::default());
//! processor.process_jsonl("batch1.jsonl", "output1.jsonl", "text").unwrap();
//! processor.save_index("index.mdi").unwrap();
//!
//! // Later: load index and process new data
//! let mut processor = StreamingProcessor::load_index("index.mdi").unwrap();
//! processor.process_jsonl("batch2.jsonl", "output2.jsonl", "text").unwrap();
//! processor.save_index("index.mdi").unwrap();
//! ```

use crate::io::{extract_jsonl_text, IoError, Result};
use crate::lsh_bloom::{LshBloomBuilder, LshBloomIndex};
use crate::minhash::MinHasher;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Bounded batch size for streaming parallel JSONL processing (~4k lines ≈ few MB in RAM).
const STREAM_BATCH_SIZE: usize = 4096;

/// Buffer size (256 KiB) for file readers/writers in streaming mode.
const STREAM_IO_BUF_CAPACITY: usize = 256 * 1024;

/// Configuration for streaming deduplication.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingConfig {
    /// Number of MinHash permutations.
    pub num_permutations: usize,
    /// Similarity threshold (0.0 to 1.0).
    pub threshold: f64,
    /// Expected number of documents (for Bloom filter sizing).
    pub expected_docs: usize,
    /// False positive rate for Bloom filter.
    pub fp_rate: f64,
    /// Chunk size for progress reporting.
    pub report_interval: usize,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            num_permutations: 128,
            threshold: 0.85,
            expected_docs: 10_000_000, // 10M default
            fp_rate: 0.001,
            report_interval: 100_000,
        }
    }
}

impl StreamingConfig {
    /// Create config for a specific dataset size.
    #[must_use]
    pub fn for_size(expected_docs: usize) -> Self {
        Self {
            expected_docs,
            ..Default::default()
        }
    }

    /// Set the similarity threshold.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    /// Set the number of permutations.
    #[must_use]
    pub fn with_permutations(mut self, n: usize) -> Self {
        self.num_permutations = n;
        self
    }
}

/// Statistics from streaming deduplication.
#[derive(Debug, Clone, Default)]
pub struct StreamingStats {
    /// Total documents processed.
    pub total: usize,
    /// Number of unique documents.
    pub unique: usize,
    /// Number of duplicates found.
    pub duplicates: usize,
    /// Duplicate ratio.
    pub duplicate_ratio: f64,
    /// Memory used by index (bytes).
    pub memory_bytes: usize,
    /// Processing time in seconds.
    pub elapsed_secs: f64,
}

impl StreamingStats {
    /// Throughput in documents per second.
    #[must_use]
    pub fn throughput(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.total as f64 / self.elapsed_secs
        } else {
            0.0
        }
    }
}

/// Streaming deduplication processor.
///
/// Uses LSH with Bloom filters for memory-efficient deduplication.
/// Processes documents one at a time, immediately writing unique ones to output.
pub struct StreamingProcessor {
    config: StreamingConfig,
    index: LshBloomIndex,
    hasher: MinHasher,
    stats: StreamingStats,
    sig_buf: Vec<u64>,
}

impl StreamingProcessor {
    /// Create a new streaming processor.
    #[must_use]
    pub fn new(config: StreamingConfig) -> Self {
        let index = LshBloomBuilder::new()
            .num_permutations(config.num_permutations)
            .threshold(config.threshold)
            .expected_items(config.expected_docs)
            .fp_rate(config.fp_rate)
            .build();

        let hasher = MinHasher::new(config.num_permutations);
        let sig_buf = vec![0u64; config.num_permutations];

        Self {
            config,
            index,
            hasher,
            stats: StreamingStats::default(),
            sig_buf,
        }
    }

    /// Process a JSONL file in streaming mode.
    ///
    /// Reads bounded batches of documents, extracts text + MinHash signatures + LSH band hashes
    /// in parallel across CPU cores, and updates Bloom filters in parallel across bands while
    /// preserving exact deterministic input-order semantics and original JSON lines.
    pub fn process_jsonl<P: AsRef<Path>>(
        &mut self,
        input: P,
        output: P,
        text_field: &str,
    ) -> Result<StreamingStats> {
        let in_file = File::open(input)?;
        let reader = BufReader::with_capacity(STREAM_IO_BUF_CAPACITY, in_file);
        let out_file = File::create(output)?;
        let writer = BufWriter::with_capacity(STREAM_IO_BUF_CAPACITY, out_file);
        self.process_stream_inner(reader, writer, text_field, true)
    }

    /// Process documents from a reader, writing unique ones to a writer.
    ///
    /// This is the low-level API for custom input/output.
    pub fn process_stream<R, W>(
        &mut self,
        input: R,
        output: W,
        text_field: &str,
    ) -> Result<StreamingStats>
    where
        R: BufRead,
        W: Write,
    {
        self.process_stream_inner(input, output, text_field, false)
    }

    /// Shared bounded-memory batched parallel streaming engine.
    fn process_stream_inner<R, W>(
        &mut self,
        mut input: R,
        mut output: W,
        text_field: &str,
        report_progress: bool,
    ) -> Result<StreamingStats>
    where
        R: BufRead,
        W: Write,
    {
        let start = std::time::Instant::now();
        let num_bands = self.index.num_bands();
        let num_perms = self.config.num_permutations;

        // Reusable contiguous chunk buffer + (1-based line_num, start, end) offsets:
        // zero per-line String heap allocations across the entire stream.
        let mut chunk_buf: Vec<u8> = Vec::with_capacity(512 * 1024);
        let mut batch: Vec<(usize, usize, usize)> = Vec::with_capacity(STREAM_BATCH_SIZE);
        let mut line_num = 0usize;
        let mut eof = false;

        // Reusable flat buffer for batch band hashes: [doc * num_bands + band]
        let mut band_hashes: Vec<u64> = Vec::new();

        while !eof {
            chunk_buf.clear();
            batch.clear();
            while batch.len() < STREAM_BATCH_SIZE {
                let start_off = chunk_buf.len();
                let n = input.read_until(b'\n', &mut chunk_buf)?;
                if n == 0 {
                    eof = true;
                    break;
                }
                line_num += 1;
                let mut end_off = start_off + n;
                // Trim trailing CR/LF
                while end_off > start_off
                    && (chunk_buf[end_off - 1] == b'\n' || chunk_buf[end_off - 1] == b'\r')
                {
                    end_off -= 1;
                }
                if chunk_buf[start_off..end_off]
                    .iter()
                    .all(|b| b.is_ascii_whitespace())
                {
                    // Check for non-ASCII whitespace only if any byte >= 0x80; otherwise skip
                    if chunk_buf[start_off..end_off].is_ascii() {
                        chunk_buf.truncate(start_off);
                        continue;
                    }
                }
                let line_str = std::str::from_utf8(&chunk_buf[start_off..end_off]).map_err(|e| {
                    IoError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                })?;
                if line_str.trim().is_empty() {
                    chunk_buf.truncate(start_off);
                    continue;
                }
                batch.push((line_num, start_off, end_off));
            }

            if batch.is_empty() {
                break;
            }

            let batch_len = batch.len();

            if batch_len < 64 {
                // Fast serial path for tiny batches (avoids Rayon dispatch overhead)
                for &(ln, s, e) in &batch {
                    // SAFETY: UTF-8 was validated when pushing `(ln, s, e)` above.
                    let line = unsafe { std::str::from_utf8_unchecked(&chunk_buf[s..e]) };
                    let text = extract_jsonl_text(line, text_field, ln)?;
                    self.hasher.signature_u64_into(&text, &mut self.sig_buf);
                    let is_dup = self.index.check_and_insert_values(&self.sig_buf);
                    self.stats.total += 1;
                    if is_dup {
                        self.stats.duplicates += 1;
                    } else {
                        self.stats.unique += 1;
                        output.write_all(&chunk_buf[s..e])?;
                        output.write_all(b"\n")?;
                    }
                }
            } else {
                // Stage 1: Parallel zero-DOM JSON text extraction + MinHash + band hashing
                band_hashes.resize(batch_len * num_bands, 0);
                let hasher = &self.hasher;
                let index = &self.index;
                let buf_ref: &[u8] = &chunk_buf;

                let first_err: Option<IoError> = batch
                    .par_iter()
                    .zip(band_hashes.par_chunks_exact_mut(num_bands))
                    .map_init(
                        || vec![0u64; num_perms],
                        |sig_buf, (&(ln, s, e), out_bands)| {
                            // SAFETY: UTF-8 was validated when pushing `(ln, s, e)` above.
                            let line = unsafe { std::str::from_utf8_unchecked(&buf_ref[s..e]) };
                            match extract_jsonl_text(line, text_field, ln) {
                                Ok(text) => {
                                    hasher.signature_u64_into(&text, sig_buf);
                                    index.hash_bands_into(sig_buf, out_bands);
                                    None
                                }
                                Err(err) => Some((ln, err)),
                            }
                        },
                    )
                    .reduce(
                        || None,
                        |a, b| match (a, b) {
                            (Some((la, ea)), Some((lb, eb))) => {
                                if la <= lb {
                                    Some((la, ea))
                                } else {
                                    Some((lb, eb))
                                }
                            }
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        },
                    )
                    .map(|(_, e)| e);

                if let Some(err) = first_err {
                    return Err(err);
                }

                // Stage 2: Band-parallel Bloom filter check_and_set (exact sequential semantics)
                let dups = self.index.check_and_insert_batch(&band_hashes, batch_len);

                // Stage 3: Deterministic ordered output write + stats update
                let prev_total = self.stats.total;
                for (&(_, s, e), is_dup) in batch.iter().zip(dups) {
                    self.stats.total += 1;
                    if is_dup {
                        self.stats.duplicates += 1;
                    } else {
                        self.stats.unique += 1;
                        output.write_all(&chunk_buf[s..e])?;
                        output.write_all(b"\n")?;
                    }
                }

                if report_progress
                    && self.config.report_interval > 0
                    && (prev_total / self.config.report_interval)
                        < (self.stats.total / self.config.report_interval)
                {
                    let elapsed = start.elapsed().as_secs_f64();
                    eprintln!(
                        "Processed {} docs ({} unique, {:.1}% dups) - {:.0} docs/sec",
                        self.stats.total,
                        self.stats.unique,
                        self.stats.duplicates as f64 / self.stats.total as f64 * 100.0,
                        self.stats.total as f64 / elapsed
                    );
                }
            }
        }

        output.flush()?;

        self.stats.elapsed_secs = start.elapsed().as_secs_f64();
        self.stats.memory_bytes = self.index.memory_usage();
        self.stats.duplicate_ratio = if self.stats.total > 0 {
            self.stats.duplicates as f64 / self.stats.total as f64
        } else {
            0.0
        };

        Ok(self.stats.clone())
    }

    /// Check if a single document is a duplicate.
    ///
    /// Returns true if the document is a potential duplicate.
    /// The document is added to the index regardless.
    pub fn is_duplicate(&mut self, text: &str) -> bool {
        self.hasher.signature_u64_into(text, &mut self.sig_buf);
        self.index.check_and_insert_values(&self.sig_buf)
    }

    /// Get the current statistics.
    #[must_use]
    pub fn stats(&self) -> &StreamingStats {
        &self.stats
    }

    /// Get estimated memory usage in bytes.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        self.index.memory_usage()
    }

    /// Reset the processor for a new deduplication run.
    pub fn reset(&mut self) {
        self.index.clear();
        self.stats = StreamingStats::default();
    }

    /// Save the index to a file for incremental processing.
    ///
    /// The saved index can be loaded later with `load_index()` to continue
    /// deduplication on new batches of data.
    ///
    /// # File Format
    /// The index is saved as a compressed binary file with `.mdi` extension
    /// (Mithril Dedup Index).
    pub fn save_index<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let file = File::create(path.as_ref())?;
        let writer = BufWriter::new(file);

        let index_data = IncrementalIndex {
            version: 1,
            config: self.config.clone(),
            index: bincode_serialize(&self.index)?,
            cumulative_stats: CumulativeStats {
                total_processed: self.stats.total,
                total_unique: self.stats.unique,
                total_duplicates: self.stats.duplicates,
            },
        };

        // Use zstd compression with direct bincode serialization (avoiding JSON array bloat)
        let mut encoder = zstd::Encoder::new(writer, 3)?;
        bincode::serialize_into(&mut encoder, &index_data).map_err(|e| IoError::Parse {
            line: 0,
            message: format!("bincode serialize error: {}", e),
        })?;
        encoder.finish()?;

        Ok(())
    }

    /// Load a previously saved index to continue incremental processing.
    ///
    /// # Example
    /// ```rust,no_run
    /// use mithril_dedup::streaming::StreamingProcessor;
    ///
    /// // Load index from previous run
    /// let mut processor = StreamingProcessor::load_index("index.mdi").unwrap();
    ///
    /// // Continue processing new data
    /// processor.process_jsonl("new_batch.jsonl", "output.jsonl", "text").unwrap();
    ///
    /// // Save updated index
    /// processor.save_index("index.mdi").unwrap();
    /// ```
    pub fn load_index<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let reader = BufReader::new(file);

        let decoder = zstd::Decoder::new(reader)?;
        let mut decoded_reader = BufReader::new(decoder);

        // Support loading both binary bincode format and legacy JSON-encoded `.mdi` files
        let is_legacy_json = decoded_reader
            .fill_buf()?
            .iter()
            .find(|&&b| !b.is_ascii_whitespace())
            == Some(&b'{');

        let index_data: IncrementalIndex = if is_legacy_json {
            serde_json::from_reader(decoded_reader)?
        } else {
            bincode::deserialize_from(decoded_reader).map_err(|e| IoError::Parse {
                line: 0,
                message: format!("bincode deserialize error: {}", e),
            })?
        };

        if index_data.version != 1 {
            return Err(IoError::Parse {
                line: 0,
                message: format!(
                    "Unsupported index version: {} (expected 1)",
                    index_data.version
                ),
            });
        }

        let index: LshBloomIndex = bincode_deserialize(&index_data.index)?;
        let hasher = MinHasher::new(index_data.config.num_permutations);
        let sig_buf = vec![0u64; index_data.config.num_permutations];

        Ok(Self {
            config: index_data.config,
            index,
            hasher,
            stats: StreamingStats {
                total: index_data.cumulative_stats.total_processed,
                unique: index_data.cumulative_stats.total_unique,
                duplicates: index_data.cumulative_stats.total_duplicates,
                duplicate_ratio: if index_data.cumulative_stats.total_processed > 0 {
                    index_data.cumulative_stats.total_duplicates as f64
                        / index_data.cumulative_stats.total_processed as f64
                } else {
                    0.0
                },
                memory_bytes: 0,
                elapsed_secs: 0.0,
            },
            sig_buf,
        })
    }

    /// Get the configuration used by this processor.
    #[must_use]
    pub fn config(&self) -> &StreamingConfig {
        &self.config
    }
}

// =============================================================================
// Incremental Index Persistence
// =============================================================================

/// Persisted index data for incremental processing.
///
/// This structure is saved to disk and can be loaded later to continue
/// deduplication on new batches of data.
#[derive(Serialize, Deserialize)]
pub struct IncrementalIndex {
    /// Format version for forward compatibility.
    pub version: u32,
    /// Configuration used to create the index.
    pub config: StreamingConfig,
    /// Serialized LSH Bloom index (bincode format).
    pub index: Vec<u8>,
    /// Cumulative statistics from all processed batches.
    pub cumulative_stats: CumulativeStats,
}

/// Cumulative statistics across all processed batches.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CumulativeStats {
    /// Total documents processed across all batches.
    pub total_processed: usize,
    /// Total unique documents found.
    pub total_unique: usize,
    /// Total duplicates detected.
    pub total_duplicates: usize,
}

/// Serialize with bincode for compact binary format.
fn bincode_serialize<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    bincode::serialize(value).map_err(|e| IoError::Parse {
        line: 0,
        message: format!("bincode serialize error: {}", e),
    })
}

/// Deserialize from bincode.
fn bincode_deserialize<T: for<'de> Deserialize<'de>>(data: &[u8]) -> Result<T> {
    bincode::deserialize(data).map_err(|e| IoError::Parse {
        line: 0,
        message: format!("bincode deserialize error: {}", e),
    })
}

/// Process a JSONL file with default settings.
///
/// Convenience function for simple use cases.
pub fn deduplicate_jsonl<P: AsRef<Path>>(
    input: P,
    output: P,
    text_field: &str,
) -> Result<StreamingStats> {
    let config = StreamingConfig::default();
    let mut processor = StreamingProcessor::new(config);
    processor.process_jsonl(input, output, text_field)
}

/// Process a JSONL file with custom threshold.
pub fn deduplicate_jsonl_with_threshold<P: AsRef<Path>>(
    input: P,
    output: P,
    text_field: &str,
    threshold: f64,
) -> Result<StreamingStats> {
    let config = StreamingConfig::default().with_threshold(threshold);
    let mut processor = StreamingProcessor::new(config);
    processor.process_jsonl(input, output, text_field)
}

// =============================================================================
// Parquet streaming support
// =============================================================================

use crate::io::{read_parquet_full, write_parquet_full, RichDocument};

/// Process a Parquet file in streaming mode.
///
/// Note: Parquet files are read in batches, not truly streaming.
/// For very large files, consider splitting into chunks first.
pub fn deduplicate_parquet<P: AsRef<Path>>(
    input: P,
    output: P,
    text_column: &str,
    config: StreamingConfig,
) -> Result<StreamingStats> {
    let start = std::time::Instant::now();

    // Read all documents (Parquet requires full read for schema)
    let (docs, schema) = read_parquet_full(&input, text_column)?;

    let mut index = LshBloomBuilder::new()
        .num_permutations(config.num_permutations)
        .threshold(config.threshold)
        .expected_items(docs.len().max(config.expected_docs))
        .fp_rate(config.fp_rate)
        .build();

    let hasher = MinHasher::new(config.num_permutations);
    let num_bands = index.num_bands();
    let num_perms = config.num_permutations;
    let num_docs = docs.len();

    // Parallel MinHash + band hashing across all rows
    let mut band_hashes = vec![0u64; num_docs * num_bands];
    docs.par_iter()
        .zip(band_hashes.par_chunks_exact_mut(num_bands))
        .for_each_init(
            || vec![0u64; num_perms],
            |sig_buf, (doc, out_bands)| {
                hasher.signature_u64_into(&doc.text, sig_buf);
                index.hash_bands_into(sig_buf, out_bands);
            },
        );

    // Band-parallel Bloom filter check_and_set preserving deterministic order
    let dups = index.check_and_insert_batch(&band_hashes, num_docs);

    let mut unique_docs: Vec<RichDocument> = Vec::with_capacity(num_docs);
    let mut stats = StreamingStats::default();
    for (doc, is_duplicate) in docs.into_iter().zip(dups) {
        stats.total += 1;
        if is_duplicate {
            stats.duplicates += 1;
        } else {
            stats.unique += 1;
            unique_docs.push(doc);
        }
    }

    // Write unique documents
    write_parquet_full(&output, &unique_docs, &schema)?;

    stats.elapsed_secs = start.elapsed().as_secs_f64();
    stats.memory_bytes = index.memory_usage();
    stats.duplicate_ratio = if stats.total > 0 {
        stats.duplicates as f64 / stats.total as f64
    } else {
        0.0
    };

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use tempfile::NamedTempFile;

    #[test]
    fn test_streaming_processor_basic() {
        let mut processor = StreamingProcessor::new(StreamingConfig::default());

        // First doc is unique
        assert!(!processor.is_duplicate("The quick brown fox jumps over the lazy dog"));

        // Same doc is duplicate
        assert!(processor.is_duplicate("The quick brown fox jumps over the lazy dog"));

        // Different doc is unique
        assert!(!processor.is_duplicate("A completely different document about something else"));
    }

    #[test]
    fn test_streaming_process_stream() {
        let input = r#"{"id": 1, "text": "Document one about topic A"}
{"id": 2, "text": "Document two about topic B"}
{"id": 3, "text": "Document one about topic A"}
{"id": 4, "text": "Document three about topic C"}"#;

        let mut output = Vec::new();
        let mut processor = StreamingProcessor::new(StreamingConfig::default());

        let stats = processor
            .process_stream(Cursor::new(input), &mut output, "text")
            .unwrap();

        assert_eq!(stats.total, 4);
        assert_eq!(stats.unique, 3);
        assert_eq!(stats.duplicates, 1);

        // Check output has 3 lines
        let output_str = String::from_utf8(output).unwrap();
        let lines: Vec<_> = output_str.lines().collect();
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn test_streaming_process_jsonl_file() {
        let input_content = r#"{"id": 1, "text": "First document"}
{"id": 2, "text": "Second document"}
{"id": 3, "text": "First document"}
{"id": 4, "text": "Third document"}"#;

        let input_file = NamedTempFile::new().unwrap();
        std::fs::write(input_file.path(), input_content).unwrap();

        let output_file = NamedTempFile::new().unwrap();

        let mut processor = StreamingProcessor::new(StreamingConfig::default());
        let stats = processor
            .process_jsonl(input_file.path(), output_file.path(), "text")
            .unwrap();

        assert_eq!(stats.total, 4);
        assert_eq!(stats.unique, 3);
        assert_eq!(stats.duplicates, 1);

        // Verify output file
        let output_content = std::fs::read_to_string(output_file.path()).unwrap();
        let lines: Vec<_> = output_content.lines().collect();
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn test_streaming_config() {
        let config = StreamingConfig::for_size(1_000_000)
            .with_threshold(0.9)
            .with_permutations(256);

        assert_eq!(config.expected_docs, 1_000_000);
        assert_eq!(config.threshold, 0.9);
        assert_eq!(config.num_permutations, 256);
    }

    #[test]
    fn test_streaming_stats() {
        let stats = StreamingStats {
            total: 1000,
            unique: 800,
            duplicates: 200,
            duplicate_ratio: 0.2,
            memory_bytes: 1024,
            elapsed_secs: 2.0,
        };

        assert_eq!(stats.throughput(), 500.0);
    }

    #[test]
    fn test_streaming_reset() {
        let mut processor = StreamingProcessor::new(StreamingConfig::default());

        assert!(!processor.is_duplicate("Test document"));
        assert!(processor.is_duplicate("Test document"));

        processor.reset();

        // After reset, same doc should be unique again
        assert!(!processor.is_duplicate("Test document"));
    }

    #[test]
    fn test_streaming_empty_lines() {
        let input = r#"{"id": 1, "text": "Document one"}

{"id": 2, "text": "Document two"}

"#;

        let mut output = Vec::new();
        let mut processor = StreamingProcessor::new(StreamingConfig::default());

        let stats = processor
            .process_stream(Cursor::new(input), &mut output, "text")
            .unwrap();

        assert_eq!(stats.total, 2);
        assert_eq!(stats.unique, 2);
    }

    #[test]
    fn test_convenience_function() {
        let input_content = r#"{"text": "Doc A"}
{"text": "Doc B"}
{"text": "Doc A"}"#;

        let input_file = NamedTempFile::new().unwrap();
        std::fs::write(input_file.path(), input_content).unwrap();

        let output_file = NamedTempFile::new().unwrap();

        let stats = deduplicate_jsonl(input_file.path(), output_file.path(), "text").unwrap();

        assert_eq!(stats.total, 3);
        assert_eq!(stats.unique, 2);
    }

    #[test]
    fn test_incremental_save_load() {
        let index_file = NamedTempFile::new().unwrap();

        // Process first batch
        let mut processor = StreamingProcessor::new(StreamingConfig::default());
        assert!(!processor.is_duplicate("Document one"));
        assert!(!processor.is_duplicate("Document two"));
        assert!(processor.is_duplicate("Document one")); // Duplicate

        // Save index
        processor.save_index(index_file.path()).unwrap();

        // Load index and continue
        let mut processor2 = StreamingProcessor::load_index(index_file.path()).unwrap();

        // Previous docs should still be detected as duplicates
        assert!(processor2.is_duplicate("Document one"));
        assert!(processor2.is_duplicate("Document two"));

        // New doc should be unique
        assert!(!processor2.is_duplicate("Document three"));
    }

    #[test]
    fn test_incremental_stats_preserved() {
        let index_file = NamedTempFile::new().unwrap();

        let mut processor = StreamingProcessor::new(StreamingConfig::default());
        processor.is_duplicate("Doc A");
        processor.is_duplicate("Doc B");
        processor.is_duplicate("Doc A"); // Duplicate

        // Manually update stats (normally done by process_stream)
        processor.stats.total = 3;
        processor.stats.unique = 2;
        processor.stats.duplicates = 1;

        processor.save_index(index_file.path()).unwrap();

        let loaded = StreamingProcessor::load_index(index_file.path()).unwrap();

        // Stats should be preserved
        assert_eq!(loaded.stats().total, 3);
        assert_eq!(loaded.stats().unique, 2);
        assert_eq!(loaded.stats().duplicates, 1);
    }

    #[test]
    fn test_incremental_config_preserved() {
        let index_file = NamedTempFile::new().unwrap();

        let config = StreamingConfig::for_size(500_000)
            .with_threshold(0.9)
            .with_permutations(64);

        let mut processor = StreamingProcessor::new(config.clone());
        processor.is_duplicate("Test doc");
        processor.save_index(index_file.path()).unwrap();

        let loaded = StreamingProcessor::load_index(index_file.path()).unwrap();

        assert_eq!(loaded.config().expected_docs, 500_000);
        assert_eq!(loaded.config().threshold, 0.9);
        assert_eq!(loaded.config().num_permutations, 64);
    }

    #[test]
    fn test_incremental_multi_batch() {
        let index_file = NamedTempFile::new().unwrap();

        // Batch 1
        let batch1 = r#"{"text": "First batch doc 1"}
{"text": "First batch doc 2"}"#;

        let mut output1 = Vec::new();
        let mut processor = StreamingProcessor::new(StreamingConfig::default());
        processor
            .process_stream(Cursor::new(batch1), &mut output1, "text")
            .unwrap();
        processor.save_index(index_file.path()).unwrap();

        // Batch 2 - includes a duplicate from batch 1
        let batch2 = r#"{"text": "Second batch doc 1"}
{"text": "First batch doc 1"}
{"text": "Second batch doc 2"}"#;

        let mut output2 = Vec::new();
        let mut processor2 = StreamingProcessor::load_index(index_file.path()).unwrap();
        let stats = processor2
            .process_stream(Cursor::new(batch2), &mut output2, "text")
            .unwrap();

        // Should have 5 total (2 from batch 1 + 3 from batch 2)
        assert_eq!(stats.total, 5);
        // 4 unique (2 from batch 1 + 2 new from batch 2)
        assert_eq!(stats.unique, 4);
        // 1 duplicate ("First batch doc 1" seen again)
        assert_eq!(stats.duplicates, 1);

        // Output should only have 2 lines (the new unique docs from batch 2)
        let output_str = String::from_utf8(output2).unwrap();
        let lines: Vec<_> = output_str.lines().collect();
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn test_index_file_compressed() {
        let index_file = NamedTempFile::new().unwrap();

        let mut processor = StreamingProcessor::new(StreamingConfig::default());
        for i in 0..1000 {
            processor.is_duplicate(&format!("Document number {} with some text", i));
        }
        processor.stats.total = 1000;
        processor.stats.unique = 1000;

        processor.save_index(index_file.path()).unwrap();

        // File should be compressed and relatively small
        let file_size = std::fs::metadata(index_file.path()).unwrap().len();
        assert!(
            file_size < 600_000,
            "Index file should be compressed, was {} bytes",
            file_size
        );

        // Verify the decompressed payload is binary bincode (not JSON)
        let raw_file = File::open(index_file.path()).unwrap();
        let mut decoder = zstd::Decoder::new(raw_file).unwrap();
        let mut first_byte = [0u8; 1];
        std::io::Read::read_exact(&mut decoder, &mut first_byte).unwrap();
        assert_ne!(
            first_byte[0], b'{',
            "Index should be serialized with bincode, not JSON"
        );
    }

    #[test]
    fn test_load_legacy_json_index() {
        let index_file = NamedTempFile::new().unwrap();

        let config = StreamingConfig::for_size(1_000);
        let mut processor = StreamingProcessor::new(config.clone());
        assert!(!processor.is_duplicate("Legacy document one"));
        processor.stats.total = 1;
        processor.stats.unique = 1;

        // Write in legacy zstd-compressed JSON format
        let legacy_data = IncrementalIndex {
            version: 1,
            config,
            index: bincode_serialize(&processor.index).unwrap(),
            cumulative_stats: CumulativeStats {
                total_processed: 1,
                total_unique: 1,
                total_duplicates: 0,
            },
        };
        let file = File::create(index_file.path()).unwrap();
        let mut encoder = zstd::Encoder::new(file, 3).unwrap();
        serde_json::to_writer(&mut encoder, &legacy_data).unwrap();
        encoder.finish().unwrap();

        // load_index should transparently load the legacy format
        let mut loaded = StreamingProcessor::load_index(index_file.path()).unwrap();
        assert_eq!(loaded.stats().total, 1);
        assert_eq!(loaded.stats().unique, 1);
        assert!(loaded.is_duplicate("Legacy document one"));
        assert!(!loaded.is_duplicate("Brand new document"));
    }

    #[test]
    fn test_streaming_parallel_batch_parity_and_errors() {
        // Build 300 docs (> 64 parallel threshold) with duplicates, escaped quotes, and extra fields
        let mut jsonl = String::new();
        let mut texts = Vec::new();
        for i in 0..300 {
            let text = if i % 3 == 0 && i >= 30 {
                format!(
                    "Document number {} with \"quotes\" and repeated content for parity check",
                    i - 30
                )
            } else {
                format!(
                    "Document number {} with \"quotes\" and repeated content for parity check",
                    i
                )
            };
            let escaped = serde_json::to_string(&text).unwrap();
            jsonl.push_str(&format!(
                "{{\"id\":{},\"meta\":{{\"nested\":[1,2,3]}},\"text\":{}}}\n",
                i, escaped
            ));
            texts.push(text);
        }

        let config = StreamingConfig::for_size(1_000);
        let mut par_proc = StreamingProcessor::new(config.clone());
        let mut out = Vec::new();
        let par_stats = par_proc
            .process_stream(Cursor::new(jsonl.as_bytes()), &mut out, "text")
            .unwrap();

        // Compare bit-for-bit against strictly sequential `is_duplicate`
        let mut seq_proc = StreamingProcessor::new(config.clone());
        let mut seq_unique = 0usize;
        let mut seq_dups = 0usize;
        for t in &texts {
            if seq_proc.is_duplicate(t) {
                seq_dups += 1;
            } else {
                seq_unique += 1;
            }
        }

        assert_eq!(par_stats.total, 300);
        assert_eq!(par_stats.unique, seq_unique);
        assert_eq!(par_stats.duplicates, seq_dups);
        assert_eq!(par_proc.index.to_bytes().unwrap(), seq_proc.index.to_bytes().unwrap());

        // Verify deterministic first-line error reporting inside a parallel batch (> 64 lines)
        let mut bad_jsonl = String::new();
        for i in 0..80 {
            if i == 25 {
                bad_jsonl.push_str("{not valid json}\n");
            } else if i == 50 {
                bad_jsonl.push_str("{\"id\": 50}\n");
            } else {
                bad_jsonl.push_str(&format!("{{\"id\":{},\"text\":\"doc {}\"}}\n", i, i));
            }
        }
        let mut err_proc = StreamingProcessor::new(config);
        let mut err_out = Vec::new();
        let err = err_proc
            .process_stream(Cursor::new(bad_jsonl.as_bytes()), &mut err_out, "text")
            .unwrap_err();
        match err {
            IoError::Parse { line, .. } => assert_eq!(line, 26),
            other => panic!("Expected Parse error at line 26, got {:?}", other),
        }
    }
}
