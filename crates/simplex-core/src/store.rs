//! Flat, contiguous vector storage.
//!
//! All vectors live in one `Vec<f32>` buffer, row after row, so a scan reads
//! memory sequentially and the hardware prefetcher can keep up. A hash map
//! translates external `u64` IDs to row numbers.
//!
//! Deletes use swap-remove: the last row moves into the deleted slot. That
//! keeps the buffer dense and makes delete O(dim), at the cost of row
//! numbers not being stable across deletes. Indexes that need stable
//! internal IDs (HNSW) will manage their own.

use std::collections::HashMap;

/// Dense row-major storage of equal-length `f32` vectors keyed by `u64` ID.
#[derive(Debug, Clone)]
pub struct FlatStore {
    dim: usize,
    data: Vec<f32>,
    ids: Vec<u64>,
    rows: HashMap<u64, usize>,
}

impl FlatStore {
    /// Empty store for vectors of length `dim`.
    ///
    /// # Panics
    /// If `dim` is zero.
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0, "dimension must be at least 1");
        Self {
            dim,
            data: Vec::new(),
            ids: Vec::new(),
            rows: HashMap::new(),
        }
    }

    /// Vector length.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored vectors.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Insert or overwrite the vector for `id`. Returns `true` if `id` is new.
    ///
    /// # Panics
    /// If `vector.len() != self.dim()`. Callers validate first.
    pub fn upsert(&mut self, id: u64, vector: &[f32]) -> bool {
        assert_eq!(vector.len(), self.dim, "dimension mismatch");
        match self.rows.get(&id) {
            Some(&row) => {
                self.row_mut(row).copy_from_slice(vector);
                false
            }
            None => {
                self.rows.insert(id, self.ids.len());
                self.ids.push(id);
                self.data.extend_from_slice(vector);
                true
            }
        }
    }

    /// Remove `id`. Returns `true` if it was present.
    pub fn delete(&mut self, id: u64) -> bool {
        let Some(row) = self.rows.remove(&id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        if row != last {
            // Move the last row into the hole and repoint its ID.
            let (start, end) = (last * self.dim, (last + 1) * self.dim);
            self.data.copy_within(start..end, row * self.dim);
            let moved = self.ids[last];
            self.ids[row] = moved;
            self.rows.insert(moved, row);
        }
        self.ids.pop();
        self.data.truncate(last * self.dim);
        true
    }

    /// The stored vector for `id`.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        self.rows.get(&id).map(|&row| self.row(row))
    }

    /// Whether `id` is stored.
    pub fn contains(&self, id: u64) -> bool {
        self.rows.contains_key(&id)
    }

    /// All vectors as one row-major buffer of `len() * dim()` floats.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// ID of each row, in row order.
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.dim..(row + 1) * self.dim]
    }

    fn row_mut(&mut self, row: usize) -> &mut [f32] {
        &mut self.data[row * self.dim..(row + 1) * self.dim]
    }
}
