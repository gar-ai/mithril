use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use mithril_dedup::{
    lsh::LshIndex,
    minhash::{MinHashStrategy, MinHasher},
    streaming::{StreamingConfig, StreamingProcessor},
    Deduplicator,
};
use std::io::Cursor;

fn generate_documents(count: usize) -> Vec<String> {
    (0..count)
        .map(|i| {
            format!(
                "Document number {} contains information about topic {} with various keywords and text content for testing deduplication algorithms effectively",
                i,
                i % 10
            )
        })
        .collect()
}

fn generate_documents_with_duplicates(count: usize, dup_ratio: f64) -> Vec<String> {
    let unique_count = ((1.0 - dup_ratio) * count as f64) as usize;
    let mut docs: Vec<String> = (0..unique_count)
        .map(|i| {
            format!(
                "Document number {} contains information about topic {} with various keywords and text content for testing",
                i,
                i % 10
            )
        })
        .collect();

    // Add duplicates
    let dup_count = count - unique_count;
    for i in 0..dup_count {
        docs.push(docs[i % unique_count].clone());
    }

    docs
}

fn bench_minhash(c: &mut Criterion) {
    let mut group = c.benchmark_group("minhash");

    let hasher = MinHasher::new(128);
    let text = "The quick brown fox jumps over the lazy dog and this is some additional text to make it longer for realistic benchmarking purposes";

    group.bench_function("signature_128", |b| {
        b.iter(|| hasher.signature_from_text(black_box(text)))
    });

    let hasher_256 = MinHasher::new(256);
    group.bench_function("signature_256", |b| {
        b.iter(|| hasher_256.signature_from_text(black_box(text)))
    });

    // Benchmark tokenization
    group.bench_function("tokenize", |b| b.iter(|| hasher.tokenize(black_box(text))));

    // Benchmark similarity computation
    let sig1 = hasher.signature_from_text(text);
    let sig2 =
        hasher.signature_from_text("Different text with some overlap jumps over the lazy dog");

    group.bench_function("similarity", |b| {
        b.iter(|| MinHasher::similarity(black_box(&sig1), black_box(&sig2)))
    });

    // Benchmark longer document (500 words): SimdLinear vs OnePermutationDensified
    let long_text: String = (0..500)
        .map(|i| format!("token{i}"))
        .collect::<Vec<_>>()
        .join(" ");

    group.bench_function("signature_128_long_500w_simd", |b| {
        b.iter(|| hasher.signature_from_text(black_box(&long_text)))
    });

    let hasher_oph = MinHasher::new(128).with_strategy(MinHashStrategy::OnePermutationDensified);
    group.bench_function("signature_128_long_500w_oph", |b| {
        b.iter(|| hasher_oph.signature_from_text(black_box(&long_text)))
    });

    group.bench_function("signature_128_short_oph", |b| {
        b.iter(|| hasher_oph.signature_from_text(black_box(text)))
    });

    let hasher_super = MinHasher::new(128).with_strategy(MinHashStrategy::SuperMinHash);
    group.bench_function("signature_128_long_500w_super", |b| {
        b.iter(|| hasher_super.signature_from_text(black_box(&long_text)))
    });
    group.bench_function("signature_128_short_super", |b| {
        b.iter(|| hasher_super.signature_from_text(black_box(text)))
    });

    group.finish();
}

fn bench_lsh(c: &mut Criterion) {
    let mut group = c.benchmark_group("lsh");

    let hasher = MinHasher::new(128);
    let docs = generate_documents(1000);
    let signatures: Vec<_> = docs.iter().map(|d| hasher.signature_from_text(d)).collect();

    group.bench_function("insert_1000", |b| {
        b.iter(|| {
            let mut lsh = LshIndex::with_threshold(128, 0.85);
            for (i, sig) in signatures.iter().enumerate() {
                lsh.insert(i as u64, sig);
            }
            lsh
        })
    });

    // Benchmark candidate generation
    let mut lsh = LshIndex::with_threshold(128, 0.85);
    for (i, sig) in signatures.iter().enumerate() {
        lsh.insert(i as u64, sig);
    }

    group.bench_function("candidates_1000", |b| b.iter(|| lsh.candidates_vec()));

    // Benchmark large boilerplate cluster (2000 identical documents): O(B) star-linking + UF
    let boiler_sig =
        hasher.signature_from_text("Standard boilerplate privacy policy repeated across crawl");
    let mut boiler_lsh = LshIndex::with_threshold_and_capacity(128, 0.85, 2000);
    let boiler_sigs = vec![boiler_sig; 2000];
    for (i, sig) in boiler_sigs.iter().enumerate() {
        boiler_lsh.insert(i as u64, sig);
    }

    group.bench_function("cluster_boilerplate_2000_star_uf", |b| {
        b.iter(|| {
            boiler_lsh.cluster_with_verifier(boiler_sigs.len(), |a, b| {
                MinHasher::similarity(&boiler_sigs[a as usize], &boiler_sigs[b as usize]) >= 0.85
            })
        })
    });

    group.finish();
}

fn bench_dedup_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("dedup_pipeline");
    group.sample_size(10);

    for size in [100, 1000, 10000] {
        let docs = generate_documents_with_duplicates(size, 0.3);
        let texts: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();

        group.throughput(Throughput::Elements(size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &texts, |b, texts| {
            let dedup = Deduplicator::default();
            b.iter(|| dedup.deduplicate_texts(black_box(texts)))
        });
    }

    group.finish();
}

fn bench_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("throughput");
    group.sample_size(10);

    // Benchmark to verify 100K docs/sec target
    let docs = generate_documents(10000);
    let texts: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();

    group.throughput(Throughput::Elements(10000));
    group.bench_function("10k_docs", |b| {
        let dedup = Deduplicator::default();
        b.iter(|| dedup.deduplicate_texts(black_box(&texts)))
    });

    group.finish();
}

fn bench_streaming(c: &mut Criterion) {
    let mut group = c.benchmark_group("streaming");
    group.sample_size(10);

    let docs = generate_documents_with_duplicates(10_000, 0.3);
    let mut jsonl = String::with_capacity(docs.len() * 180);
    for (i, doc) in docs.iter().enumerate() {
        jsonl.push_str(&format!(
            "{{\"id\":{},\"source\":\"commoncrawl\",\"score\":0.92,\"text\":\"{}\"}}\n",
            i, doc
        ));
    }
    let jsonl_bytes = jsonl.into_bytes();

    group.throughput(Throughput::Elements(10_000));
    group.bench_function("jsonl_10k_docs", |b| {
        let config = StreamingConfig::for_size(20_000);
        b.iter(|| {
            let mut proc = StreamingProcessor::new(config.clone());
            let mut out = Vec::with_capacity(jsonl_bytes.len());
            let stats = proc
                .process_stream(Cursor::new(black_box(&jsonl_bytes)), &mut out, "text")
                .unwrap();
            black_box((stats.unique, out.len()))
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_minhash,
    bench_lsh,
    bench_dedup_pipeline,
    bench_throughput,
    bench_streaming
);
criterion_main!(benches);
