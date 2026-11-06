//! Dependency-free measurements of the public encoding and estimation APIs.
//!
//! Run `cargo bench -p tarn-index --bench rabitq`. Configure with:
//! `RBQ_BENCH_DIMS=128,767,768,1536`, `RBQ_BENCH_CODES=4096`,
//! `RBQ_BENCH_SAMPLES=5`, `RBQ_BENCH_MS=100`, `RBQ_BENCH_WARMUP_MS=50`,
//! and `RBQ_BENCH_LABEL=baseline`. The default workload takes about 10 seconds.
//! Reuse the same configuration with `RUSTFLAGS="-C target-cpu=native"` to
//! compare compiler targets; this does not introduce explicit SIMD kernels.

use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

use tarn_index::rabitq::{EncodedVector, Metric, PreparedQuery, RaBitQ};

struct Config {
    dimensions: Vec<usize>,
    codes: usize,
    samples: usize,
    sample_duration: Duration,
    warmup_duration: Duration,
    label: String,
}

impl Config {
    fn from_env() -> Result<Self, String> {
        let dimensions = env_or("RBQ_BENCH_DIMS", "128,768,1536")?
            .split(',')
            .map(|text| positive_usize(text, "RBQ_BENCH_DIMS"))
            .collect::<Result<Vec<_>, _>>()?;
        let codes = positive_usize(&env_or("RBQ_BENCH_CODES", "4096")?, "RBQ_BENCH_CODES")?;
        if codes < 4096 {
            return Err("RBQ_BENCH_CODES must be at least 4096 distinct vectors".into());
        }
        let samples = positive_usize(&env_or("RBQ_BENCH_SAMPLES", "5")?, "RBQ_BENCH_SAMPLES")?;
        let sample_duration = milliseconds("RBQ_BENCH_MS", "100")?;
        let warmup_duration = milliseconds("RBQ_BENCH_WARMUP_MS", "50")?;
        let label = env_or("RBQ_BENCH_LABEL", "baseline")?;
        if label.contains([',', '\n', '\r']) {
            return Err("RBQ_BENCH_LABEL must not contain commas or line breaks".into());
        }
        Ok(Self {
            dimensions,
            codes,
            samples,
            sample_duration,
            warmup_duration,
            label,
        })
    }
}

fn env_or(name: &str, default: &str) -> Result<String, String> {
    match env::var(name) {
        Ok(value) => Ok(value),
        Err(env::VarError::NotPresent) => Ok(default.into()),
        Err(error) => Err(format!("{name}: {error}")),
    }
}

fn positive_usize(text: &str, name: &str) -> Result<usize, String> {
    text.trim()
        .parse::<usize>()
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{name} must contain positive integers, got {text:?}"))
}

fn milliseconds(name: &str, default: &str) -> Result<Duration, String> {
    let value = env_or(name, default)?;
    value
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|value| *value > 0)
        .map(Duration::from_millis)
        .ok_or_else(|| format!("{name} must be a positive number of milliseconds"))
}

/// Deterministic input generation, entirely outside the measured regions.
struct Random(u64);

impl Random {
    #[allow(clippy::cast_precision_loss)] // The shifted integer has only 24 bits.
    fn coordinate(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        (value >> 40) as f32 * (2.0 / 16_777_216.0) - 1.0
    }
}

struct Workload {
    quantizer: RaBitQ,
    vectors: Vec<f32>,
    codes: Vec<EncodedVector>,
    query: PreparedQuery,
}

impl Workload {
    fn new(metric: Metric, dimension: usize, count: usize) -> Result<Self, String> {
        let coordinate_count = dimension
            .checked_mul(count)
            .ok_or("dimension times code count overflows usize")?;
        let mut random = Random(0x1be9_86f4_037a_d152);
        let centroid = (0..dimension)
            .map(|_| random.coordinate() * 0.125)
            .collect();
        let quantizer = RaBitQ::new(metric, centroid).map_err(|error| error.to_string())?;
        let vectors: Vec<f32> = (0..coordinate_count).map(|_| random.coordinate()).collect();
        let codes = vectors
            .chunks_exact(dimension)
            .map(|vector| quantizer.encode(vector))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        let query: Vec<f32> = (0..dimension).map(|_| random.coordinate()).collect();
        let query = quantizer
            .prepare_query(&query)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            quantizer,
            vectors,
            codes,
            query,
        })
    }

    fn encode_sweep(&self) {
        let quantizer = black_box(&self.quantizer);
        for vector in self.vectors.chunks_exact(quantizer.dimension()) {
            black_box(
                quantizer
                    .encode(black_box(vector))
                    .expect("finite benchmark vector"),
            );
        }
    }

    fn prepare_sweep(&self) {
        let quantizer = black_box(&self.quantizer);
        for query in self.vectors.chunks_exact(quantizer.dimension()) {
            black_box(
                quantizer
                    .prepare_query(black_box(query))
                    .expect("finite benchmark query"),
            );
        }
    }

    fn estimate_sweep(&self) {
        let query = black_box(&self.query);
        for code in &self.codes {
            black_box(
                query
                    .estimate(black_box(code))
                    .expect("matching context and finite estimate"),
            );
        }
    }

    fn describe(&self, metric: &str) {
        let dimension = self.quantizer.dimension();
        let count = self.codes.len();
        let raw_bytes = self.vectors.len() * size_of::<f32>();
        let logical_bytes = count * self.quantizer.code_size();
        let owned_min_bytes = count * (size_of::<EncodedVector>() + dimension.div_ceil(8));
        // This bounded synthetic workload takes the normal f32 query path.
        let query_residual_bytes = dimension * size_of::<f32>();
        println!(
            "# dataset metric={metric} dim={dimension} codes={count} \
             raw_f32_bytes={raw_bytes} code_logical_bytes={logical_bytes} \
             code_owned_min_bytes={owned_min_bytes} query_residual_bytes={query_residual_bytes}"
        );
    }
}

#[allow(clippy::cast_precision_loss)] // Measurement counters, not algorithm inputs.
fn sample(duration: Duration, rows: usize, work: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    let mut sweeps = 0_u64;
    loop {
        work();
        sweeps += 1;
        let elapsed = start.elapsed();
        if elapsed >= duration {
            return elapsed.as_secs_f64() * 1e9 / (sweeps as f64 * rows as f64);
        }
    }
}

fn measure(
    config: &Config,
    metric: &str,
    dimension: usize,
    operation: &str,
    mut work: impl FnMut(),
) {
    black_box(sample(config.warmup_duration, config.codes, &mut work));
    let mut samples: Vec<f64> = (0..config.samples)
        .map(|_| sample(config.sample_duration, config.codes, &mut work))
        .collect();
    samples.sort_by(f64::total_cmp);
    let median = if samples.len().is_multiple_of(2) {
        samples[samples.len() / 2 - 1].midpoint(samples[samples.len() / 2])
    } else {
        samples[samples.len() / 2]
    };
    println!(
        "{},{metric},{dimension},{operation},{median:.3},{:.6},{:.3},{:.3},{},{}",
        config.label,
        1000.0 / median,
        samples[0],
        samples[samples.len() - 1],
        config.samples,
        config.codes,
    );
}

fn main() -> Result<(), String> {
    let config = Config::from_env()?;
    println!(
        "# architecture={} compile_features: sse2={} avx2={} avx512f={} neon={}",
        env::consts::ARCH,
        cfg!(target_feature = "sse2"),
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "neon"),
    );
    println!(
        "# samples={} target_sample_ms={} warmup_ms={}; full sweeps may exceed these durations",
        config.samples,
        config.sample_duration.as_millis(),
        config.warmup_duration.as_millis(),
    );
    println!(
        "# encode/prepare_query include validation, allocation, Arc ownership and destruction"
    );
    println!("# estimate uses one prebuilt query and sequential sweeps of distinct prebuilt codes");
    println!(
        "# repeated warm sweeps; no cache flush; query/centroid are hot, code residency depends on dataset/cache size"
    );
    println!(
        "# code_owned_min_bytes excludes allocator overhead/shared centroid; payload bytes are sizes, not measured memory traffic"
    );
    println!(
        "# synthetic inputs are already in the quantizer coordinate space; rotation and recall are not measured"
    );
    println!(
        "label,metric,dimension,operation,median_ns_per_vector,million_vectors_per_sec,min_ns_per_vector,max_ns_per_vector,samples,rows_per_sweep"
    );
    for &dimension in &config.dimensions {
        for (metric, name) in [(Metric::SquaredL2, "l2"), (Metric::InnerProduct, "ip")] {
            let workload = Workload::new(metric, dimension, config.codes)?;
            workload.describe(name);
            measure(&config, name, dimension, "encode", || {
                workload.encode_sweep();
            });
            measure(&config, name, dimension, "prepare_query", || {
                workload.prepare_sweep();
            });
            measure(&config, name, dimension, "estimate", || {
                workload.estimate_sweep();
            });
        }
    }
    Ok(())
}
