//! GGML Allocator - Memory allocation for backend buffers
//!
//! This module provides:
//! - `Tallocr`: Simple tensor allocator on top of a backend buffer
//! - `DynTallocr`: Dynamic tensor allocator with multiple growable chunks
//! - `VBuffer`: Vector buffer supporting multiple backend buffers
//! - `Gallocr`: Graph allocator for allocating tensors within a graph context
//!
//! These are Rust ports of `ggml-tallocr`, `ggml-dyn-tallocr`, `ggml-vbuffer`,
//! and `ggml-gallocr` from `ggml-alloc.c`.

use crate::backend::{BackendBuffer, BackendBufferType, BufferUsage};
use crate::tensor::Tensor;
use crate::MEM_ALIGN;
use std::fmt;

/// Maximum number of chunks in a vbuffer
const VBUFFER_MAX_CHUNKS: usize = 16;

/// Maximum number of free blocks in a chunk (reserved for future use)
#[allow(dead_code)]
const MAX_FREE_BLOCKS: usize = 256;

/// A relative memory address within an allocation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferAddress {
    pub chunk: i32,
    pub offset: usize,
}

impl BufferAddress {
    pub const INVALID: Self = Self {
        chunk: -1,
        offset: usize::MAX,
    };

    pub fn new(chunk: i32, offset: usize) -> Self {
        Self { chunk, offset }
    }

    pub fn is_valid(&self) -> bool {
        self.chunk >= 0 && self.offset != usize::MAX
    }
}

impl fmt::Display for BufferAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "chunk={}, offset={}", self.chunk, self.offset)
        } else {
            write!(f, "invalid")
        }
    }
}

/// A free memory block within a chunk
#[derive(Debug, Clone)]
pub struct FreeBlock {
    pub offset: usize,
    pub size: usize,
}

impl FreeBlock {
    pub fn new(offset: usize, size: usize) -> Self {
        Self { offset, size }
    }
}

impl PartialEq for FreeBlock {
    fn eq(&self, other: &Self) -> bool {
        self.offset == other.offset && self.size == other.size
    }
}

/// A chunk of allocated memory
#[derive(Debug, Clone)]
pub struct TallocrChunk {
    pub free_blocks: Vec<FreeBlock>,
    pub max_size: usize,
}

impl TallocrChunk {
    pub fn new(max_size: usize) -> Self {
        Self {
            free_blocks: vec![FreeBlock::new(0, max_size)],
            max_size,
        }
    }

    pub fn alloc_first_fit(&mut self, size: usize) -> Option<usize> {
        if let Some(idx) = self.free_blocks.iter().position(|b| b.size >= size) {
            let offset = self.free_blocks[idx].offset;
            let remaining = self.free_blocks[idx].size - size;
            if remaining > 0 {
                self.free_blocks[idx] = FreeBlock::new(offset, remaining);
            } else {
                self.free_blocks.remove(idx);
            }
            Some(offset)
        } else {
            None
        }
    }

    pub fn free_block(&mut self, offset: usize, size: usize) {
        let new_block = FreeBlock::new(offset, size);
        let pos = self
            .free_blocks
            .iter()
            .position(|b| b.offset > offset)
            .unwrap_or(self.free_blocks.len());

        if pos > 0 {
            let prev = &mut self.free_blocks[pos - 1];
            if prev.offset + prev.size == offset {
                prev.size += size;
                self.insert_and_compact(pos, new_block);
                return;
            }
        }

        self.insert_and_compact(pos, new_block);

        let pos2 = self.free_blocks.iter().position(|b| {
            b.offset == offset
                || (pos > 0
                    && self.free_blocks[pos - 1].offset + self.free_blocks[pos - 1].size == offset)
        });

        if let Some(pos2) = pos2 {
            if pos2 < self.free_blocks.len() {
                let next_offset = self.free_blocks[pos2].offset;
                let next_size = self.free_blocks[pos2].size;
                if offset + size == next_offset {
                    self.free_blocks[pos2].offset = offset;
                    self.free_blocks[pos2].size = size + next_size;
                    self.compact();
                }
            }
        }
    }

    fn insert_and_compact(&mut self, pos: usize, block: FreeBlock) {
        self.free_blocks.insert(pos, block);
        self.compact();
    }

    fn compact(&mut self) {
        let mut i = 0;
        while i + 1 < self.free_blocks.len() {
            let curr = &self.free_blocks[i];
            let next = &self.free_blocks[i + 1];
            if curr.offset + curr.size == next.offset {
                self.free_blocks[i].size += next.size;
                self.free_blocks.remove(i + 1);
            } else {
                i += 1;
            }
        }
    }

    pub fn free_size(&self) -> usize {
        self.free_blocks.iter().map(|b| b.size).sum()
    }

    pub fn largest_free_block(&self) -> usize {
        self.free_blocks.iter().map(|b| b.size).max().unwrap_or(0)
    }
}

/// Simple tensor allocator on a single backend buffer
#[derive(Debug)]
pub struct Tallocr {
    pub buffer: BackendBuffer,
    pub base: *mut u8,
    pub alignment: usize,
    pub offset: usize,
}

impl Tallocr {
    pub fn new(buffer: BackendBuffer) -> Self {
        let base = buffer.base();
        let alignment = buffer.alignment();
        Self {
            buffer,
            base,
            alignment,
            offset: align_up(0, alignment),
        }
    }

    pub fn new_with_alloc(buffer: BackendBuffer, tensor: &Tensor) -> Result<Self, AllocationError> {
        let mut talloc = Self::new(buffer);
        talloc.alloc(tensor)?;
        Ok(talloc)
    }

    pub fn alloc(&mut self, tensor: &Tensor) -> Result<*mut u8, AllocationError> {
        let size = align_up(tensor.nbytes(), self.alignment);
        if self.offset + size > self.buffer.size() {
            return Err(AllocationError::OutOfMemory {
                needed: size,
                available: self.buffer.size() - self.offset,
            });
        }
        let data_ptr = unsafe { self.base.add(self.offset) };
        self.offset += size;
        Ok(data_ptr)
    }

    pub fn remaining(&self) -> usize {
        self.buffer.size().saturating_sub(self.offset)
    }

    pub fn reset(&mut self) {
        self.offset = align_up(0, self.alignment);
    }

    pub fn offset(&self) -> usize {
        self.offset
    }
}

/// Dynamic tensor allocator with multiple growable chunks
#[derive(Debug)]
pub struct DynTallocr {
    pub alignment: usize,
    pub max_chunk_size: usize,
    pub chunks: Vec<TallocrChunk>,
    pub n_chunks: usize,
}

impl DynTallocr {
    pub fn new(alignment: usize, max_chunk_size: usize) -> Self {
        Self {
            alignment,
            max_chunk_size,
            chunks: Vec::new(),
            n_chunks: 0,
        }
    }

    pub fn add_chunk(&mut self, min_size: usize) -> Result<usize, AllocationError> {
        if self.n_chunks >= VBUFFER_MAX_CHUNKS {
            return Err(AllocationError::MaxChunksReached {
                max: VBUFFER_MAX_CHUNKS,
            });
        }
        let new_size = std::cmp::max(min_size, self.max_chunk_size);
        let max_total = if self.n_chunks == VBUFFER_MAX_CHUNKS - 1 {
            usize::MAX / 2
        } else {
            new_size
        };
        let chunk = TallocrChunk::new(max_total);
        let idx = self.n_chunks;
        self.chunks.push(chunk);
        self.n_chunks += 1;
        Ok(idx)
    }

    pub fn alloc(
        &mut self,
        size: usize,
        _tensor: &Tensor,
    ) -> Result<BufferAddress, AllocationError> {
        let aligned_size = align_up(size, self.alignment);
        let mut best_fit_chunk: Option<usize> = None;
        let mut best_fit_block: Option<usize> = None;
        let mut best_fit_size = usize::MAX;

        for (c, chunk) in self.chunks.iter().enumerate() {
            if c < chunk.free_blocks.len().saturating_sub(1) {
                for (i, block) in chunk.free_blocks.iter().enumerate() {
                    if block.size >= aligned_size && block.size <= best_fit_size {
                        best_fit_chunk = Some(c);
                        best_fit_block = Some(i);
                        best_fit_size = block.size;
                    }
                }
            }
        }

        if let (Some(ci), Some(bi)) = (best_fit_chunk, best_fit_block) {
            let offset = self.chunks[ci].free_blocks[bi].offset;
            let remaining = self.chunks[ci].free_blocks[bi].size - aligned_size;
            if remaining > 0 {
                self.chunks[ci].free_blocks[bi] = FreeBlock::new(offset, remaining);
            } else {
                self.chunks[ci].free_blocks.remove(bi);
            }
            return Ok(BufferAddress::new(ci as i32, offset));
        }

        let mut best_reuse = isize::MIN as i64;
        let mut best_last_chunk: Option<usize> = None;
        for (c, chunk) in self.chunks.iter().enumerate() {
            if let Some(last_block) = chunk.free_blocks.last() {
                if last_block.size >= aligned_size {
                    let reuse_factor =
                        chunk.max_size as i64 - last_block.offset as i64 - aligned_size as i64;
                    let better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                    let better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                    if better_reuse || better_fit {
                        best_last_chunk = Some(c);
                        best_reuse = reuse_factor;
                    }
                }
            }
        }

        if let Some(ci) = best_last_chunk {
            let offset = self.chunks[ci].free_blocks.last().unwrap().offset;
            let remaining = self.chunks[ci].free_blocks.last().unwrap().size - aligned_size;
            if remaining > 0 {
                self.chunks[ci].free_blocks.last_mut().unwrap().size = remaining;
            } else {
                self.chunks[ci].free_blocks.pop();
            }
            return Ok(BufferAddress::new(ci as i32, offset));
        }

        let ci = self.add_chunk(aligned_size)?;
        let offset = self.chunks[ci].free_blocks[0].offset;
        self.chunks[ci].free_blocks.clear();
        let remaining = self.chunks[ci].max_size - aligned_size;
        if remaining > 0 {
            self.chunks[ci]
                .free_blocks
                .push(FreeBlock::new(aligned_size, remaining));
        }
        Ok(BufferAddress::new(ci as i32, offset))
    }

    pub fn free(&mut self, addr: &BufferAddress, size: usize) {
        if addr.is_valid() {
            let ci = addr.chunk as usize;
            if ci < self.chunks.len() {
                self.chunks[ci].free_block(addr.offset, size);
            }
        }
    }

    pub fn reset(&mut self) {
        for chunk in &mut self.chunks {
            chunk.free_blocks.clear();
            chunk.free_blocks.push(FreeBlock::new(0, chunk.max_size));
        }
    }

    pub fn total_size(&self) -> usize {
        self.chunks.iter().map(|c| c.max_size).sum()
    }
}

/// Vector buffer managing allocations across multiple backend buffers
#[derive(Debug)]
pub struct VBuffer {
    pub buffers: Vec<BackendBuffer>,
    pub chunks: Vec<TallocrChunk>,
    pub total_size: usize,
}

impl VBuffer {
    pub fn new(buft: &BackendBufferType, max_size: usize) -> Self {
        let buffer = BackendBuffer::new(buft.clone(), max_size, BufferUsage::Any);
        Self {
            buffers: vec![buffer],
            chunks: vec![TallocrChunk::new(max_size)],
            total_size: max_size,
        }
    }

    pub fn alloc(
        &mut self,
        size: usize,
        alignment: usize,
        _tensor: &Tensor,
    ) -> Option<BufferAddress> {
        let aligned_size = align_up(size, alignment);
        for (chunk_idx, chunk) in self.chunks.iter_mut().enumerate() {
            if let Some(offset) = chunk.alloc_first_fit(aligned_size) {
                return Some(BufferAddress::new(chunk_idx as i32, offset));
            }
        }
        if let Some(ci) = self.chunks.len().checked_sub(1) {
            if let Some(block) = self.chunks[ci].free_blocks.last() {
                if block.size >= aligned_size {
                    if let Some(offset) = self.chunks[ci].alloc_first_fit(aligned_size) {
                        return Some(BufferAddress::new(ci as i32, offset));
                    }
                }
            }
        }
        self.add_chunk(aligned_size).and_then(|ci| {
            self.chunks[ci]
                .alloc_first_fit(aligned_size)
                .map(|offset| BufferAddress::new(ci as i32, offset))
        })
    }

    pub fn add_chunk(&mut self, min_size: usize) -> Option<usize> {
        if self.chunks.len() >= VBUFFER_MAX_CHUNKS {
            return None;
        }
        let new_size = std::cmp::max(min_size, self.chunks.first()?.max_size);
        let max_total = if self.chunks.len() == VBUFFER_MAX_CHUNKS - 1 {
            usize::MAX / 2
        } else {
            new_size
        };
        let buffer = BackendBuffer::new(
            self.buffers.first()?.buft().clone(),
            new_size,
            BufferUsage::Any,
        );
        let ci = self.chunks.len();
        self.buffers.push(buffer);
        self.chunks.push(TallocrChunk::new(max_total));
        self.total_size += new_size;
        Some(ci)
    }

    pub fn reset(&mut self) {
        for chunk in &mut self.chunks {
            chunk.free_blocks.clear();
            chunk.free_blocks.push(FreeBlock::new(0, chunk.max_size));
        }
    }

    pub fn buffer_size(&self, buffer_id: usize) -> Option<usize> {
        self.buffers.get(buffer_id).map(|b| b.size())
    }

    pub fn total_buffer_size(&self) -> usize {
        self.buffers.iter().map(|b| b.size()).sum()
    }
}

/// Graph allocator node allocation info
#[derive(Debug, Clone, Default)]
pub struct NodeAlloc {
    pub dst: Option<BufferAddress>,
    pub size_max: usize,
}

/// Graph allocator leaf allocation info
#[derive(Debug, Clone)]
pub struct LeafAlloc {
    pub leaf: BufferAddress,
}

/// Hash set for tensor deduplication
#[derive(Debug, Clone)]
pub struct TensorHash {
    keys: Vec<u64>,
    vals: Vec<i32>,
    n: i32,
    capacity: i32,
}

impl TensorHash {
    pub fn new(capacity: usize) -> Self {
        Self {
            keys: vec![0; capacity],
            vals: vec![-1; capacity],
            n: 0,
            capacity: capacity as i32,
        }
    }

    pub fn insert(&mut self, key: u64, val: i32) {
        let mask = (self.capacity - 1) as u64;
        let mut i = (key & mask) as usize;
        while self.vals[i] != -1 {
            if self.keys[i] == key {
                self.vals[i] = val;
                return;
            }
            i = ((i as u64 + 1) & mask) as usize;
        }
        self.keys[i] = key;
        self.vals[i] = val;
        self.n += 1;
    }

    pub fn find(&self, key: u64) -> Option<i32> {
        let mask = (self.capacity - 1) as u64;
        let mut i = (key & mask) as usize;
        while self.vals[i] != -1 {
            if self.keys[i] == key {
                return Some(self.vals[i]);
            }
            i = ((i as u64 + 1) & mask) as usize;
        }
        None
    }
}

/// Graph allocator for allocating tensors within a computation graph
#[derive(Debug)]
pub struct Gallocr {
    pub buffers: Vec<VBuffer>,
    pub hash_set: TensorHash,
    pub node_allocs: Vec<NodeAlloc>,
    pub n_nodes: usize,
    pub leaf_allocs: Vec<LeafAlloc>,
    pub n_leafs: usize,
}

impl Gallocr {
    pub fn new(buft: &BackendBufferType) -> Self {
        let max_size = buft.get_max_size().unwrap_or(1 << 40);
        Self {
            buffers: vec![VBuffer::new(buft, max_size)],
            hash_set: TensorHash::new(256),
            node_allocs: Vec::new(),
            n_nodes: 0,
            leaf_allocs: Vec::new(),
            n_leafs: 0,
        }
    }

    pub fn new_n(bufts: &[&BackendBufferType], max_sizes: &[usize]) -> Self {
        let buffers: Vec<VBuffer> = bufts
            .iter()
            .zip(max_sizes.iter())
            .map(|(buft, &size)| VBuffer::new(buft, size))
            .collect();
        Self {
            buffers,
            hash_set: TensorHash::new(256),
            node_allocs: Vec::new(),
            n_nodes: 0,
            leaf_allocs: Vec::new(),
            n_leafs: 0,
        }
    }

    pub fn reserve(&mut self, nodes: &[&Tensor], leaves: &[&Tensor]) -> bool {
        for buffer in &mut self.buffers {
            buffer.reset();
        }
        self.node_allocs.clear();
        self.leaf_allocs.clear();
        self.hash_set = TensorHash::new(256);

        for &leaf in leaves {
            let size = align_up(leaf.nbytes(), MEM_ALIGN);
            if let Some(addr) = self.buffers[0].alloc(size, MEM_ALIGN, leaf) {
                self.leaf_allocs.push(LeafAlloc { leaf: addr });
            } else {
                return false;
            }
        }

        let mut node_allocs = Vec::new();
        for &node in nodes {
            let size = align_up(node.nbytes(), MEM_ALIGN);
            if let Some(addr) = self.buffers[0].alloc(size, MEM_ALIGN, node) {
                node_allocs.push(NodeAlloc {
                    dst: Some(addr),
                    size_max: size,
                });
            } else {
                return false;
            }
        }
        self.node_allocs = node_allocs;
        true
    }

    pub fn allocate(
        &mut self,
        nodes: &[&Tensor],
        leaves: &[&Tensor],
    ) -> Result<GallocrNodeMapping, AllocationError> {
        for buffer in &mut self.buffers {
            buffer.reset();
        }
        self.node_allocs.clear();
        self.leaf_allocs.clear();
        self.hash_set = TensorHash::new(256);

        let mut leaf_mappings = Vec::new();
        for &leaf in leaves {
            let size = align_up(leaf.nbytes(), MEM_ALIGN);
            if let Some(addr) = self.buffers[0].alloc(size, MEM_ALIGN, leaf) {
                let la = LeafAlloc { leaf: addr };
                self.leaf_allocs.push(la.clone());
                leaf_mappings.push(la);
            } else {
                return Err(AllocationError::OutOfMemory {
                    needed: size,
                    available: 0,
                });
            }
        }

        let mut node_mappings = Vec::new();
        for &node in nodes {
            let size = align_up(node.nbytes(), MEM_ALIGN);
            if let Some(addr) = self.buffers[0].alloc(size, MEM_ALIGN, node) {
                node_mappings.push(NodeAlloc {
                    dst: Some(addr),
                    size_max: size,
                });
            } else {
                return Err(AllocationError::OutOfMemory {
                    needed: size,
                    available: 0,
                });
            }
        }

        Ok(GallocrNodeMapping {
            nodes: node_mappings,
            leaves: leaf_mappings,
        })
    }

    pub fn buffer_size(&self, buffer_id: usize) -> Option<usize> {
        self.buffers.get(buffer_id).and_then(|b| b.buffer_size(0))
    }

    pub fn total_size(&self) -> usize {
        self.buffers.iter().map(|b| b.total_buffer_size()).sum()
    }
}

/// Mapping of allocated tensors in a graph
#[derive(Debug, Clone)]
pub struct GallocrNodeMapping {
    pub nodes: Vec<NodeAlloc>,
    pub leaves: Vec<LeafAlloc>,
}

/// Errors that can occur during allocation
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllocationError {
    OutOfMemory { needed: usize, available: usize },
    MaxChunksReached { max: usize },
}

impl fmt::Display for AllocationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AllocationError::OutOfMemory { needed, available } => {
                write!(
                    f,
                    "Out of memory: needed {} bytes, have {} bytes",
                    needed, available
                )
            }
            AllocationError::MaxChunksReached { max } => {
                write!(f, "Maximum number of chunks ({}) reached", max)
            }
        }
    }
}

impl std::error::Error for AllocationError {}

/// Align a value up to the given alignment (must be power of 2)
pub const fn align_up(x: usize, alignment: usize) -> usize {
    (x + alignment - 1) & !(alignment - 1)
}

/// Compute a hash for a tensor based on its properties
pub fn hash_tensor(tensor: &Tensor) -> u64 {
    let mut hash: u64 = 0;
    for &ne in &tensor.ne[..tensor.n_dims()] {
        hash = hash
            .wrapping_mul(6364136223846793005)
            .wrapping_add(ne as u64);
    }
    hash = hash.wrapping_add(tensor.flags as u64);
    hash
}

/// Calculate the minimum buffer size needed for a graph
pub fn min_graph_buffer_size(nodes: &[&Tensor], leaves: &[&Tensor]) -> usize {
    let mut total: usize = 0;
    for &leaf in leaves {
        total += align_up(leaf.nbytes(), MEM_ALIGN);
    }
    for &leaf in leaves {
        total += align_up(leaf.nbytes(), MEM_ALIGN);
    }
    for &node in nodes {
        total += align_up(node.nbytes(), MEM_ALIGN);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_address() {
        let addr = BufferAddress::new(0, 100);
        assert!(addr.is_valid());
        assert_eq!(addr.chunk, 0);
        assert_eq!(addr.offset, 100);

        let invalid = BufferAddress::INVALID;
        assert!(!invalid.is_valid());
    }

    #[test]
    fn test_free_block() {
        let block = FreeBlock::new(0, 1024);
        assert_eq!(block.offset, 0);
        assert_eq!(block.size, 1024);
    }

    #[test]
    fn test_tallocr_chunk_alloc() {
        let mut chunk = TallocrChunk::new(4096);
        assert!(chunk.alloc_first_fit(1024).is_some());
        assert!(chunk.alloc_first_fit(512).is_some());
        assert_eq!(chunk.free_size(), 2560);
    }

    #[test]
    fn test_align_up() {
        assert_eq!(align_up(10, 16), 16);
        assert_eq!(align_up(16, 16), 16);
        assert_eq!(align_up(17, 16), 32);
        assert_eq!(align_up(0, 16), 0);
    }

    #[test]
    fn test_tensor_hash() {
        let mut hash = TensorHash::new(256);
        hash.insert(42, 1);
        hash.insert(100, 2);
        hash.insert(200, 3);
        assert_eq!(hash.find(42), Some(1));
        assert_eq!(hash.find(100), Some(2));
        assert_eq!(hash.find(200), Some(3));
        assert_eq!(hash.find(999), None);
    }
}
