//! SimplexDB benchmark CLI.
//!
//! ```sh
//! # Download datasets first: uv run scripts/fetch_datasets.py sift glove
//! cargo run -p simplexdb-bench --release -- ann --dataset sift --limit 100000 --index flat
//! cargo run -p simplexdb-bench --release -- ann --dataset sift --limit 100000 --index hnsw
//! cargo run -p simplexdb-bench --release -- ann --dataset synthetic --dim 384 --limit 100000
//! ```

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use clap::{Parser, Subcommand, ValueEnum};
use simplexdb_bench::datasets::{Dataset, known_dataset};
use simplexdb_bench::eval::{Evaluation, GroundTruth, GroundTruthSource, evaluate};
use simplexdb_core::distance::simd::kernels;
use simplexdb_core::{AnnIndex, FlatIndex, HnswIndex, HnswParams, Metric};

#[derive(Parser)]
#[command(about = "SimplexDB benchmarks")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Measure recall@k and query latency of an index on a dataset.
    Ann(AnnArgs),
}

#[derive(clap::Args)]
struct AnnArgs {
    /// `sift`, `glove`, or `synthetic`.
    #[arg(long, default_value = "sift")]
    dataset: String,
    /// Directory containing one subdirectory per dataset.
    #[arg(long, default_value = "datasets")]
    data_dir: PathBuf,
    /// Index only the first N base vectors (synthetic: how many to generate).
    #[arg(long)]
    limit: Option<usize>,
    /// Run only the first N queries.
    #[arg(long, default_value_t = 1000)]
    queries: usize,
    /// Neighbors per query.
    #[arg(short, long, default_value_t = 10)]
    k: usize,
    /// Index to evaluate.
    #[arg(long, value_enum, default_value_t = IndexArg::Flat)]
    index: IndexArg,
    /// Ground truth to score against. `auto` uses the dataset's file when the
    /// whole base set is loaded and an exact scan otherwise.
    #[arg(long, value_enum, default_value_t = GtArg::Auto)]
    ground_truth: GtArg,
    /// HNSW: links per node (layer 0 allows twice this).
    #[arg(long, default_value_t = HnswParams::default().m)]
    m: usize,
    /// HNSW: beam width while building.
    #[arg(long, default_value_t = HnswParams::default().ef_construction)]
    ef_construction: usize,
    /// HNSW: beam width while searching.
    #[arg(long, default_value_t = HnswParams::default().ef_search)]
    ef_search: usize,
    /// Synthetic only: vector length.
    #[arg(long, default_value_t = 384)]
    dim: usize,
    /// Synthetic only: metric.
    #[arg(long, value_enum, default_value_t = MetricArg::Cosine)]
    metric: MetricArg,
    /// Append one result row to this CSV file (header written if new).
    #[arg(long)]
    csv: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum IndexArg {
    Flat,
    Hnsw,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum GtArg {
    Auto,
    File,
    Exact,
}

#[derive(Clone, Copy, ValueEnum)]
enum MetricArg {
    Cosine,
    L2,
    Dot,
}

impl From<MetricArg> for Metric {
    fn from(m: MetricArg) -> Self {
        match m {
            MetricArg::Cosine => Metric::Cosine,
            MetricArg::L2 => Metric::L2,
            MetricArg::Dot => Metric::Dot,
        }
    }
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Ann(args) => ann(args),
    }
}

fn ann(args: AnnArgs) -> anyhow::Result<()> {
    let start = Instant::now();
    let mut ds = if args.dataset == "synthetic" {
        let count = args.limit.unwrap_or(100_000);
        Dataset::synthetic(args.metric.into(), count, args.dim, args.queries, 42)
    } else {
        let metric = known_dataset(&args.dataset)
            .with_context(|| format!("unknown dataset {:?}", args.dataset))?;
        let dir = args.data_dir.join(&args.dataset);
        Dataset::load(&dir, &args.dataset, metric, args.limit, Some(args.queries)).with_context(
            || {
                format!(
                    "run `uv run scripts/fetch_datasets.py {}` first",
                    args.dataset
                )
            },
        )?
    };
    ds.prepare();
    eprintln!(
        "dataset {}: {} x {} ({:?}), {} queries, loaded in {:.2?}",
        ds.name,
        ds.base.rows(),
        ds.dim(),
        ds.metric,
        ds.queries.rows(),
        start.elapsed()
    );

    let start = Instant::now();
    let gt = match (args.ground_truth, GroundTruth::from_file(&ds, args.k)) {
        (GtArg::Auto | GtArg::File, Some(gt)) => gt,
        (GtArg::File, None) => {
            bail!("no usable file ground truth (subset loaded, or k exceeds stored neighbors)")
        }
        (GtArg::Auto | GtArg::Exact, _) => GroundTruth::exact(&ds, args.k),
    };
    eprintln!(
        "ground truth: {:?}, k={}, in {:.2?}",
        gt.source,
        gt.k,
        start.elapsed()
    );

    let start = Instant::now();
    let (index_name, params, index): (&str, String, Box<dyn AnnIndex>) = match args.index {
        IndexArg::Flat => {
            let mut flat = FlatIndex::new(ds.dim(), ds.metric);
            for i in 0..ds.base.rows() {
                flat.upsert(i as u64, ds.base.row(i));
            }
            ("flat", String::new(), Box::new(flat))
        }
        IndexArg::Hnsw => {
            let params = HnswParams {
                m: args.m,
                ef_construction: args.ef_construction,
                ef_search: args.ef_search,
                ..HnswParams::default()
            };
            let mut hnsw = HnswIndex::new(ds.dim(), ds.metric, params);
            for i in 0..ds.base.rows() {
                hnsw.insert(i as u64, ds.base.row(i));
            }
            let desc = format!(
                "m={} ef_construction={} ef_search={}",
                params.m, params.ef_construction, params.ef_search
            );
            ("hnsw", desc, Box::new(hnsw))
        }
    };
    let build = start.elapsed();
    eprintln!(
        "built {index_name} index in {build:.2?} ({:.0} vectors/s) {params}",
        ds.base.rows() as f64 / build.as_secs_f64()
    );

    let eval = evaluate(index.as_ref(), &ds, &gt);
    let l = eval.latency;
    println!(
        "{index_name:<6} recall@{} {:.4}  p50 {:>9.2?}  p95 {:>9.2?}  p99 {:>9.2?}  {:>8.0} QPS",
        gt.k, eval.recall, l.p50, l.p95, l.p99, l.qps
    );

    if let Some(path) = &args.csv {
        let row = CsvRow {
            dataset: &ds.name,
            n: ds.base.rows(),
            dim: ds.dim(),
            index: index_name,
            params: &params,
            gt: gt.source,
            k: gt.k,
            build,
            eval,
        };
        append_csv(path, &row)?;
        eprintln!("appended to {}", path.display());
    }
    Ok(())
}

struct CsvRow<'a> {
    dataset: &'a str,
    n: usize,
    dim: usize,
    index: &'a str,
    params: &'a str,
    gt: GroundTruthSource,
    k: usize,
    build: Duration,
    eval: Evaluation,
}

const CSV_HEADER: &str = "dataset,n,dim,index,params,ground_truth,k,recall,qps,\
p50_us,p95_us,p99_us,mean_us,build_s,backend,threads";

fn append_csv(path: &PathBuf, r: &CsvRow<'_>) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let new = !path.exists();
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    if new {
        writeln!(f, "{CSV_HEADER}")?;
    }
    let us = |d: Duration| d.as_secs_f64() * 1e6;
    let l = r.eval.latency;
    writeln!(
        f,
        "{},{},{},{},\"{}\",{:?},{},{:.5},{:.1},{:.1},{:.1},{:.1},{:.1},{:.3},{:?},{}",
        r.dataset,
        r.n,
        r.dim,
        r.index,
        r.params,
        r.gt,
        r.k,
        r.eval.recall,
        l.qps,
        us(l.p50),
        us(l.p95),
        us(l.p99),
        us(l.mean),
        r.build.as_secs_f64(),
        kernels().backend,
        rayon::current_num_threads(),
    )?;
    Ok(())
}
