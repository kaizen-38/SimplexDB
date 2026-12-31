//! Benchmark datasets: fvecs/ivecs I/O, ann-benchmarks loaders, synthetic data.
//!
//! fvecs/ivecs is the format of the original SIFT release. Each row is a
//! little-endian `i32` dimension followed by that many little-endian `f32`
//! (fvecs) or `i32` (ivecs) values. `scripts/fetch_datasets.py` converts the
//! ann-benchmarks HDF5 files into this layout:
//!
//! ```text
//! datasets/<name>/base.fvecs  query.fvecs  groundtruth.ivecs  meta.json
//! ```

use std::fs::File;
use std::io::{self, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;

use anyhow::{Context, bail};
use simplexdb_core::Metric;

use crate::random_vectors;

/// A 4-byte little-endian element of an fvecs or ivecs file.
pub trait VecsElement: Copy {
    /// Decode from little-endian bytes.
    fn from_le(bytes: [u8; 4]) -> Self;
    /// Encode as little-endian bytes.
    fn to_le(self) -> [u8; 4];
}

impl VecsElement for f32 {
    fn from_le(bytes: [u8; 4]) -> Self {
        f32::from_le_bytes(bytes)
    }
    fn to_le(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}

impl VecsElement for i32 {
    fn from_le(bytes: [u8; 4]) -> Self {
        i32::from_le_bytes(bytes)
    }
    fn to_le(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}

/// Rows read from a vecs file, stored row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Vecs<T> {
    /// Values per row.
    pub dim: usize,
    /// `rows() * dim` values.
    pub data: Vec<T>,
}

impl<T> Vecs<T> {
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> &[T] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

/// Read up to `limit` rows (all rows if `None`) from an fvecs/ivecs file.
///
/// Fails if the file is truncated mid-row or rows have different lengths.
pub fn read_vecs<T: VecsElement>(path: &Path, limit: Option<usize>) -> anyhow::Result<Vecs<T>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut dim = 0usize;
    let mut data = Vec::new();
    let mut row_bytes = Vec::new();
    let mut rows = 0usize;
    while limit.is_none_or(|l| rows < l) {
        let mut header = [0u8; 4];
        match read_exact_or_eof(&mut reader, &mut header)? {
            ReadStatus::Eof => break,
            ReadStatus::Full => {}
        }
        let row_dim = i32::from_le_bytes(header);
        if row_dim <= 0 {
            bail!(
                "{}: row {rows} has invalid dimension {row_dim}",
                path.display()
            );
        }
        let row_dim = row_dim as usize;
        if rows == 0 {
            dim = row_dim;
            row_bytes.resize(dim * 4, 0);
        } else if row_dim != dim {
            bail!(
                "{}: row {rows} has dimension {row_dim}, expected {dim}",
                path.display()
            );
        }
        reader
            .read_exact(&mut row_bytes)
            .with_context(|| format!("{}: row {rows} is truncated", path.display()))?;
        data.extend(row_bytes.as_chunks::<4>().0.iter().map(|b| T::from_le(*b)));
        rows += 1;
    }
    Ok(Vecs { dim, data })
}

/// Number of rows in a vecs file, from its size and first header.
pub fn count_vecs(path: &Path) -> anyhow::Result<usize> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(0);
    }
    let mut header = [0u8; 4];
    file.read_exact(&mut header)?;
    let dim = i32::from_le_bytes(header);
    if dim <= 0 {
        bail!("{}: invalid dimension {dim}", path.display());
    }
    let row = 4 * (dim as u64 + 1);
    if len % row != 0 {
        bail!(
            "{}: size {len} is not a multiple of the row size {row}",
            path.display()
        );
    }
    Ok((len / row) as usize)
}

/// Write rows of `dim` values as an fvecs/ivecs file.
pub fn write_vecs<T: VecsElement>(path: &Path, dim: usize, data: &[T]) -> io::Result<()> {
    assert!(
        dim > 0 && data.len().is_multiple_of(dim),
        "data is not whole rows of dim"
    );
    let header = i32::try_from(dim)
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "dim too large"))?
        .to_le_bytes();
    let mut w = BufWriter::new(File::create(path)?);
    for row in data.chunks_exact(dim) {
        w.write_all(&header)?;
        for &x in row {
            w.write_all(&x.to_le())?;
        }
    }
    w.flush()
}

enum ReadStatus {
    Full,
    Eof,
}

/// Like `read_exact`, but a clean EOF before the first byte is not an error.
fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8]) -> anyhow::Result<ReadStatus> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(ReadStatus::Eof),
            Ok(0) => bail!("file ends inside a row header"),
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(ReadStatus::Full)
}

/// A benchmark dataset held in memory.
///
/// After [`Dataset::prepare`], vectors are in the form indexes expect (unit
/// length for cosine).
#[derive(Debug, Clone)]
pub struct Dataset {
    /// Short name, e.g. `sift`.
    pub name: String,
    /// Metric the dataset's ground truth was computed with.
    pub metric: Metric,
    /// Base (indexed) vectors.
    pub base: Vecs<f32>,
    /// Query vectors.
    pub queries: Vecs<f32>,
    /// True neighbors from the dataset file, as rows of `base`. Only present
    /// when the whole base set was loaded, because neighbors computed on the
    /// full set are wrong for a subset.
    pub ground_truth: Option<Vecs<i32>>,
}

impl Dataset {
    /// Load `<dir>/{base.fvecs,query.fvecs,groundtruth.ivecs}`, keeping the
    /// first `limit` base vectors and first `max_queries` queries.
    pub fn load(
        dir: &Path,
        name: &str,
        metric: Metric,
        limit: Option<usize>,
        max_queries: Option<usize>,
    ) -> anyhow::Result<Self> {
        let base_path = dir.join("base.fvecs");
        let total = count_vecs(&base_path)?;
        let base = read_vecs(&base_path, limit)?;
        let queries = read_vecs(&dir.join("query.fvecs"), max_queries)?;
        if base.dim != queries.dim {
            bail!("base dim {} != query dim {}", base.dim, queries.dim);
        }
        let gt_path = dir.join("groundtruth.ivecs");
        let ground_truth = if base.rows() == total && gt_path.exists() {
            let gt: Vecs<i32> = read_vecs(&gt_path, max_queries)?;
            if gt.rows() != queries.rows() {
                bail!(
                    "{} ground-truth rows for {} queries",
                    gt.rows(),
                    queries.rows()
                );
            }
            Some(gt)
        } else {
            None
        };
        Ok(Self {
            name: name.to_string(),
            metric,
            base,
            queries,
            ground_truth,
        })
    }

    /// Seeded random vectors uniform in `[-1, 1)^dim`. No file ground truth.
    pub fn synthetic(metric: Metric, count: usize, dim: usize, queries: usize, seed: u64) -> Self {
        Self {
            name: format!("synthetic-{dim}"),
            metric,
            base: Vecs {
                dim,
                data: random_vectors(count, dim, seed).concat(),
            },
            queries: Vecs {
                dim,
                data: random_vectors(queries, dim, seed ^ 0x5EED).concat(),
            },
            ground_truth: None,
        }
    }

    /// Vector length.
    pub fn dim(&self) -> usize {
        self.base.dim
    }

    /// Apply [`Metric::prepare`] to every base and query vector.
    pub fn prepare(&mut self) {
        let dim = self.dim();
        for v in self
            .base
            .data
            .chunks_exact_mut(dim)
            .chain(self.queries.data.chunks_exact_mut(dim))
        {
            self.metric.prepare(v);
        }
    }
}

/// Map a dataset name to its directory and metric.
pub fn known_dataset(name: &str) -> Option<Metric> {
    match name {
        "sift" => Some(Metric::L2),
        "glove" => Some(Metric::Cosine),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn fvecs_round_trip() {
        let dir = tmp();
        let path = dir.path().join("x.fvecs");
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        write_vecs(&path, 3, &data).unwrap();
        let back: Vecs<f32> = read_vecs(&path, None).unwrap();
        assert_eq!(back, Vecs { dim: 3, data });
        assert_eq!(back.rows(), 4);
        assert_eq!(back.row(1), &[-0.5, 0.0, 0.5]);
        assert_eq!(count_vecs(&path).unwrap(), 4);
        // File size: 4 rows * (1 header + 3 values) * 4 bytes.
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 64);
    }

    #[test]
    fn ivecs_round_trip_with_limit() {
        let dir = tmp();
        let path = dir.path().join("x.ivecs");
        let data: Vec<i32> = (0..20).collect();
        write_vecs(&path, 5, &data).unwrap();
        let back: Vecs<i32> = read_vecs(&path, Some(2)).unwrap();
        assert_eq!(back.data, (0..10).collect::<Vec<_>>());
        let all: Vecs<i32> = read_vecs(&path, Some(100)).unwrap();
        assert_eq!(all.rows(), 4);
    }

    #[test]
    fn empty_file_has_no_rows() {
        let dir = tmp();
        let path = dir.path().join("empty.fvecs");
        File::create(&path).unwrap();
        assert_eq!(read_vecs::<f32>(&path, None).unwrap().rows(), 0);
        assert_eq!(count_vecs(&path).unwrap(), 0);
    }

    #[test]
    fn truncated_row_is_an_error() {
        let dir = tmp();
        let path = dir.path().join("t.fvecs");
        write_vecs(&path, 4, &[1.0f32; 8]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        for cut in [bytes.len() - 1, bytes.len() - 8, 22] {
            std::fs::write(&path, &bytes[..cut]).unwrap();
            assert!(read_vecs::<f32>(&path, None).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn mixed_dimensions_are_an_error() {
        let dir = tmp();
        let path = dir.path().join("m.ivecs");
        let mut bytes = Vec::new();
        for row in [&[1i32, 2][..], &[3, 4, 5]] {
            bytes.extend((row.len() as i32).to_le_bytes());
            row.iter().for_each(|x| bytes.extend(x.to_le_bytes()));
        }
        std::fs::write(&path, bytes).unwrap();
        let err = read_vecs::<i32>(&path, None).unwrap_err().to_string();
        assert!(err.contains("expected 2"), "{err}");
    }

    fn write_dataset(dir: &Path) {
        write_vecs(
            &dir.join("base.fvecs"),
            2,
            &[0.0f32, 0.0, 1.0, 0.0, 5.0, 5.0],
        )
        .unwrap();
        write_vecs(&dir.join("query.fvecs"), 2, &[0.9f32, 0.1, 4.0, 4.0]).unwrap();
        write_vecs(&dir.join("groundtruth.ivecs"), 2, &[1i32, 0, 2, 1]).unwrap();
    }

    #[test]
    fn full_load_keeps_file_ground_truth() {
        let dir = tmp();
        write_dataset(dir.path());
        let ds = Dataset::load(dir.path(), "t", Metric::L2, None, None).unwrap();
        assert_eq!((ds.base.rows(), ds.queries.rows(), ds.dim()), (3, 2, 2));
        assert_eq!(ds.ground_truth.unwrap().data, [1, 0, 2, 1]);
    }

    #[test]
    fn partial_load_drops_file_ground_truth() {
        let dir = tmp();
        write_dataset(dir.path());
        let ds = Dataset::load(dir.path(), "t", Metric::L2, Some(2), Some(1)).unwrap();
        assert_eq!((ds.base.rows(), ds.queries.rows()), (2, 1));
        assert!(ds.ground_truth.is_none());
    }

    #[test]
    fn prepare_normalizes_cosine_datasets() {
        let mut ds = Dataset::synthetic(Metric::Cosine, 10, 8, 3, 1);
        ds.prepare();
        for v in ds.base.data.chunks(8).chain(ds.queries.data.chunks(8)) {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }
    }
}
