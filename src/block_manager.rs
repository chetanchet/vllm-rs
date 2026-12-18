use std::collections::{HashMap, VecDeque};

use crate::config::CacheConfig;
use crate::types::{BlockHash, BlockId, EngineError, Result, SeqId, TokenId};

/// FNV-1a 64-bit offset basis and prime.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_byte(hash: u64, byte: u8) -> u64 {
    (hash ^ (byte as u64)).wrapping_mul(FNV_PRIME)
}

#[inline]
fn fnv1a_u64(mut hash: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        hash = fnv1a_byte(hash, byte);
    }
    hash
}

#[inline]
fn fnv1a_u32(mut hash: u64, value: u32) -> u64 {
    for byte in value.to_le_bytes() {
        hash = fnv1a_byte(hash, byte);
    }
    hash
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Compute a deterministic chained 64-bit hash for a KV cache block.
///
/// The parent block hash (if any) and token count are mixed in before the token
/// ids so identical token chunks at different positions in a prefix do not collide.
pub fn compute_block_hash(parent_hash: Option<BlockHash>, tokens: &[TokenId]) -> BlockHash {
    let mut hash = FNV_OFFSET_BASIS;
    match parent_hash {
        None => {
            hash = fnv1a_byte(hash, 0);
        }
        Some(parent) => {
            hash = fnv1a_byte(hash, 1);
            hash = fnv1a_u64(hash, parent);
        }
    }
    hash = fnv1a_u64(hash, tokens.len() as u64);
    for &tok in tokens {
        hash = fnv1a_u32(hash, tok);
    }
    splitmix64(hash)
}

/// Snapshot of physical block utilization and prefix cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockManagerStats {
    pub gpu_blocks_total: usize,
    pub gpu_blocks_used: usize,
    pub gpu_blocks_cached: usize,
    pub gpu_blocks_free: usize,
    pub cpu_blocks_total: usize,
    pub cpu_blocks_used: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_queries: u64,
}

#[derive(Debug, Clone, Default)]
struct PhysicalBlock {
    ref_count: usize,
    hash: Option<BlockHash>,
    /// True iff this block is currently linked into the LRU evictor list
    /// (which implies `ref_count == 0` and `hash.is_some()`).
    in_evictor: bool,
    prev: Option<BlockId>,
    next: Option<BlockId>,
}

/// PagedAttention KV cache block allocator with Copy-on-Write, CPU swapping,
/// and Automatic Prefix Caching (APC) with LRU eviction.
pub struct BlockManager {
    config: CacheConfig,
    gpu_blocks: Vec<PhysicalBlock>,
    /// Unhashed free GPU blocks (ref_count == 0, hash.is_none(), !in_evictor).
    free_gpu_blocks: VecDeque<BlockId>,
    /// Intrusive LRU list of evictable cached GPU blocks (ref_count == 0, hash.is_some()).
    /// `evict_head` is least-recently-used; `evict_tail` is most-recently-used.
    evict_head: Option<BlockId>,
    evict_tail: Option<BlockId>,
    evict_len: usize,
    used_gpu_blocks: usize,
    /// Map from content hash of a full block to its GPU physical block id.
    prefix_cache: HashMap<BlockHash, BlockId>,

    /// CPU swap block pool.
    free_cpu_blocks: VecDeque<BlockId>,
    used_cpu_blocks: usize,

    /// Per-sequence logical-to-physical block tables.
    seq_gpu_tables: HashMap<SeqId, Vec<BlockId>>,
    seq_cpu_tables: HashMap<SeqId, Vec<BlockId>>,

    prefix_cache_hits: u64,
    prefix_cache_queries: u64,
}

impl BlockManager {
    /// Create a new `BlockManager` from a validated `CacheConfig`.
    pub fn new(config: CacheConfig) -> Self {
        assert!(config.block_size > 0, "CacheConfig.block_size must be > 0");
        let num_gpu = config.num_gpu_blocks;
        let num_cpu = config.num_swap_blocks;

        let gpu_blocks = vec![PhysicalBlock::default(); num_gpu];
        let free_gpu_blocks = (0..num_gpu as BlockId).collect();
        let free_cpu_blocks = (0..num_cpu as BlockId).collect();

        Self {
            config,
            gpu_blocks,
            free_gpu_blocks,
            evict_head: None,
            evict_tail: None,
            evict_len: 0,
            used_gpu_blocks: 0,
            prefix_cache: HashMap::new(),
            free_cpu_blocks,
            used_cpu_blocks: 0,
            seq_gpu_tables: HashMap::new(),
            seq_cpu_tables: HashMap::new(),
            prefix_cache_hits: 0,
            prefix_cache_queries: 0,
        }
    }

    pub fn block_size(&self) -> usize {
        self.config.block_size
    }

    pub fn num_gpu_blocks(&self) -> usize {
        self.config.num_gpu_blocks
    }

    pub fn num_cpu_blocks(&self) -> usize {
        self.config.num_swap_blocks
    }

    pub fn enable_prefix_caching(&self) -> bool {
        self.config.enable_prefix_caching
    }

    /// Number of GPU blocks available for allocation, including evictable
    /// (`ref_count == 0`) prefix-cached blocks.
    pub fn num_free_gpu_blocks(&self) -> usize {
        self.free_gpu_blocks.len() + self.evict_len
    }

    pub fn num_free_cpu_blocks(&self) -> usize {
        self.free_cpu_blocks.len()
    }

    pub fn num_used_gpu_blocks(&self) -> usize {
        self.used_gpu_blocks
    }

    pub fn num_used_cpu_blocks(&self) -> usize {
        self.used_cpu_blocks
    }

    pub fn block_table(&self, seq_id: SeqId) -> Option<&[BlockId]> {
        self.seq_gpu_tables.get(&seq_id).map(Vec::as_slice)
    }

    pub fn ref_count(&self, block_id: BlockId) -> usize {
        self.gpu_blocks
            .get(block_id as usize)
            .map(|b| b.ref_count)
            .unwrap_or(0)
    }

    pub fn is_swapped(&self, seq_id: SeqId) -> bool {
        self.seq_cpu_tables.contains_key(&seq_id)
    }

    #[inline]
    fn num_blocks_for_tokens(&self, num_tokens: usize) -> usize {
        if num_tokens == 0 {
            0
        } else {
            num_tokens.div_ceil(self.config.block_size)
        }
    }

    fn evictor_push_back(&mut self, block_id: BlockId) {
        let idx = block_id as usize;
        debug_assert!(!self.gpu_blocks[idx].in_evictor);
        debug_assert_eq!(self.gpu_blocks[idx].ref_count, 0);
        debug_assert!(self.gpu_blocks[idx].hash.is_some());

        let old_tail = self.evict_tail;
        self.gpu_blocks[idx].prev = old_tail;
        self.gpu_blocks[idx].next = None;
        self.gpu_blocks[idx].in_evictor = true;

        match old_tail {
            Some(tail_id) => {
                self.gpu_blocks[tail_id as usize].next = Some(block_id);
            }
            None => {
                self.evict_head = Some(block_id);
            }
        }
        self.evict_tail = Some(block_id);
        self.evict_len += 1;
    }

    fn evictor_remove(&mut self, block_id: BlockId) {
        let idx = block_id as usize;
        if !self.gpu_blocks[idx].in_evictor {
            return;
        }
        let prev = self.gpu_blocks[idx].prev.take();
        let next = self.gpu_blocks[idx].next.take();
        self.gpu_blocks[idx].in_evictor = false;

        match prev {
            Some(prev_id) => self.gpu_blocks[prev_id as usize].next = next,
            None => self.evict_head = next,
        }
        match next {
            Some(next_id) => self.gpu_blocks[next_id as usize].prev = prev,
            None => self.evict_tail = prev,
        }
        self.evict_len -= 1;
    }

    fn evictor_pop_front(&mut self) -> Option<BlockId> {
        let head_id = self.evict_head?;
        self.evictor_remove(head_id);
        Some(head_id)
    }

    fn clear_block_hash(&mut self, block_id: BlockId) {
        if let Some(old_hash) = self.gpu_blocks[block_id as usize].hash.take() {
            if self.prefix_cache.get(&old_hash) == Some(&block_id) {
                self.prefix_cache.remove(&old_hash);
            }
        }
    }

    fn alloc_gpu_block(&mut self) -> Result<BlockId> {
        if let Some(block_id) = self.free_gpu_blocks.pop_front() {
            let block = &mut self.gpu_blocks[block_id as usize];
            debug_assert_eq!(block.ref_count, 0);
            debug_assert!(!block.in_evictor);
            debug_assert!(block.hash.is_none());
            block.ref_count = 1;
            self.used_gpu_blocks += 1;
            return Ok(block_id);
        }

        if let Some(block_id) = self.evictor_pop_front() {
            self.clear_block_hash(block_id);
            let block = &mut self.gpu_blocks[block_id as usize];
            debug_assert_eq!(block.ref_count, 0);
            block.ref_count = 1;
            self.used_gpu_blocks += 1;
            return Ok(block_id);
        }

        Err(EngineError::OutOfMemory(
            "no free GPU KV cache blocks available".into(),
        ))
    }

    fn retain_gpu_block(&mut self, block_id: BlockId) {
        let idx = block_id as usize;
        if self.gpu_blocks[idx].ref_count == 0 {
            self.evictor_remove(block_id);
            self.gpu_blocks[idx].ref_count = 1;
            self.used_gpu_blocks += 1;
        } else {
            self.gpu_blocks[idx].ref_count += 1;
        }
    }

    fn release_gpu_block(&mut self, block_id: BlockId) {
        let idx = block_id as usize;
        debug_assert!(self.gpu_blocks[idx].ref_count > 0);
        self.gpu_blocks[idx].ref_count -= 1;
        if self.gpu_blocks[idx].ref_count == 0 {
            self.used_gpu_blocks -= 1;
            if self.config.enable_prefix_caching && self.gpu_blocks[idx].hash.is_some() {
                self.evictor_push_back(block_id);
            } else {
                self.clear_block_hash(block_id);
                self.free_gpu_blocks.push_back(block_id);
            }
        }
    }

    fn alloc_cpu_block(&mut self) -> Result<BlockId> {
        let block_id = self.free_cpu_blocks.pop_front().ok_or_else(|| {
            EngineError::OutOfMemory("no free CPU swap blocks available".into())
        })?;
        self.used_cpu_blocks += 1;
        Ok(block_id)
    }

    fn release_cpu_block(&mut self, block_id: BlockId) {
        debug_assert!(self.used_cpu_blocks > 0);
        self.used_cpu_blocks -= 1;
        self.free_cpu_blocks.push_back(block_id);
    }

    /// Returns matched prefix blocks for `tokens` along with how many of them are
    /// currently active (`ref_count > 0`) vs evictable (`ref_count == 0`).
    fn find_prefix_hits(&self, tokens: &[TokenId]) -> (Vec<BlockId>, usize, usize) {
        if !self.config.enable_prefix_caching || tokens.len() <= 1 {
            return (Vec::new(), 0, 0);
        }

        let bs = self.config.block_size;
        // Cap at (len - 1) / block_size so the final prompt token always computes logits.
        let max_cacheable = (tokens.len() - 1) / bs;
        let mut matched = Vec::with_capacity(max_cacheable);
        let mut active_hits = 0usize;
        let mut parent_hash = None;

        for block_idx in 0..max_cacheable {
            let start = block_idx * bs;
            let chunk = &tokens[start..start + bs];
            let hash = compute_block_hash(parent_hash, chunk);
            match self.prefix_cache.get(&hash).copied() {
                Some(block_id) => {
                    if self.gpu_blocks[block_id as usize].ref_count > 0 {
                        active_hits += 1;
                    }
                    matched.push(block_id);
                    parent_hash = Some(hash);
                }
                None => break,
            }
        }

        (matched, active_hits, max_cacheable)
    }

    /// Check whether `tokens` can be allocated right now (accounting for prefix
    /// cache hits and evictable cached blocks).
    pub fn can_allocate(&self, tokens: &[TokenId]) -> bool {
        let total_needed = self.num_blocks_for_tokens(tokens.len());
        let (_matched, active_hits, _max_cacheable) = self.find_prefix_hits(tokens);
        // Active hits (ref_count > 0) share an already-used block and need 0 free slots.
        // Evictable hits (ref_count == 0) move from the free/evictor pool to used,
        // costing 1 slot from `num_free_gpu_blocks()` just like a fresh allocation.
        let required_from_free = total_needed.saturating_sub(active_hits);
        required_from_free <= self.num_free_gpu_blocks()
    }

    /// Allocate physical GPU blocks for a new sequence.
    ///
    /// Returns `(block_table, num_prefix_cached_tokens)`. When prefix caching is
    /// enabled, at most `(tokens.len().saturating_sub(1)) / block_size` prefix
    /// blocks are reused so the final prompt token always computes logits.
    pub fn allocate(&mut self, seq_id: SeqId, tokens: &[TokenId]) -> Result<(Vec<BlockId>, usize)> {
        if self.seq_gpu_tables.contains_key(&seq_id) || self.seq_cpu_tables.contains_key(&seq_id) {
            return Err(EngineError::InvalidInput(format!(
                "sequence {seq_id} already has allocated blocks"
            )));
        }

        let total_needed = self.num_blocks_for_tokens(tokens.len());
        if total_needed == 0 {
            self.seq_gpu_tables.insert(seq_id, Vec::new());
            return Ok((Vec::new(), 0));
        }

        let (matched, _active_hits, queries) = self.find_prefix_hits(tokens);
        let num_hits = matched.len();
        let mut table = Vec::with_capacity(total_needed);

        // Pin matched prefix blocks first so they cannot be evicted while
        // allocating the remaining uncached blocks.
        for block_id in matched {
            self.retain_gpu_block(block_id);
            table.push(block_id);
        }

        let remaining = total_needed - num_hits;
        for _ in 0..remaining {
            match self.alloc_gpu_block() {
                Ok(block_id) => table.push(block_id),
                Err(err) => {
                    for allocated in table {
                        self.release_gpu_block(allocated);
                    }
                    return Err(err);
                }
            }
        }

        if self.config.enable_prefix_caching {
            self.prefix_cache_queries += queries as u64;
            self.prefix_cache_hits += num_hits as u64;
        }

        let cached_tokens = num_hits * self.config.block_size;
        self.seq_gpu_tables.insert(seq_id, table.clone());
        Ok((table, cached_tokens))
    }

    /// Check whether `seq_id` can grow to hold `total_tokens`, including a
    /// Copy-on-Write split if writing into a shared partial tail block.
    pub fn can_append_slots(&self, seq_id: SeqId, total_tokens: usize) -> bool {
        let Some(table) = self.seq_gpu_tables.get(&seq_id) else {
            return false;
        };
        let needed = self.num_blocks_for_tokens(total_tokens);
        let current = table.len();

        let extra_needed = if needed > current {
            needed - current
        } else if needed == current && current > 0 {
            let tail = &self.gpu_blocks[table[current - 1] as usize];
            usize::from(tail.ref_count > 1 && tail.hash.is_none())
        } else {
            0
        };

        extra_needed <= self.num_free_gpu_blocks()
    }

    /// Ensure `seq_id`'s block table covers `total_tokens`.
    ///
    /// Returns any `(src_gpu_block, dst_gpu_block)` Copy-on-Write copies needed
    /// when a shared partial tail block must be duplicated before writing.
    pub fn append_slots(
        &mut self,
        seq_id: SeqId,
        total_tokens: usize,
    ) -> Result<Vec<(BlockId, BlockId)>> {
        let current = self
            .seq_gpu_tables
            .get(&seq_id)
            .ok_or_else(|| EngineError::NotFound(format!("sequence {seq_id} not allocated")))?
            .len();
        let needed = self.num_blocks_for_tokens(total_tokens);
        let mut copies = Vec::new();

        if needed > current {
            let extra = needed - current;
            let mut new_blocks = Vec::with_capacity(extra);
            for _ in 0..extra {
                match self.alloc_gpu_block() {
                    Ok(block_id) => new_blocks.push(block_id),
                    Err(err) => {
                        for b in new_blocks {
                            self.release_gpu_block(b);
                        }
                        return Err(err);
                    }
                }
            }
            let table = self
                .seq_gpu_tables
                .get_mut(&seq_id)
                .expect("sequence existence checked above");
            table.extend(new_blocks);
        } else if needed == current && current > 0 {
            let tail_block = self.seq_gpu_tables[&seq_id][current - 1];
            let tail_meta = &self.gpu_blocks[tail_block as usize];
            if tail_meta.ref_count > 1 && tail_meta.hash.is_none() {
                if let Some(pair) = self.copy_on_write(seq_id, current - 1)? {
                    copies.push(pair);
                }
            }
        }

        Ok(copies)
    }

    /// Register all full blocks of `seq_id` into the prefix cache using chained
    /// content hashes over `all_tokens`. Safe to call repeatedly (idempotent).
    pub fn cache_full_blocks(&mut self, seq_id: SeqId, all_tokens: &[TokenId]) {
        if !self.config.enable_prefix_caching {
            return;
        }
        let Some(table) = self.seq_gpu_tables.get(&seq_id) else {
            return;
        };

        let bs = self.config.block_size;
        let num_full = (all_tokens.len() / bs).min(table.len());
        let block_ids: Vec<BlockId> = table[..num_full].to_vec();
        let mut parent_hash = None;

        for (logical_idx, block_id) in block_ids.into_iter().enumerate() {
            let start = logical_idx * bs;
            let hash = compute_block_hash(parent_hash, &all_tokens[start..start + bs]);
            parent_hash = Some(hash);

            let idx = block_id as usize;
            if self.gpu_blocks[idx].hash == Some(hash) && self.prefix_cache.get(&hash) == Some(&block_id) {
                continue;
            }
            if self.prefix_cache.contains_key(&hash) {
                // Another physical block already serves this exact prefix hash.
                continue;
            }
            self.clear_block_hash(block_id);
            self.gpu_blocks[idx].hash = Some(hash);
            self.prefix_cache.insert(hash, block_id);
        }
    }

    /// Zero-copy Copy-on-Write fork: `dst_seq_id` shares all physical GPU blocks
    /// of `src_seq_id` with incremented reference counts.
    pub fn fork(&mut self, src_seq_id: SeqId, dst_seq_id: SeqId) -> Result<Vec<BlockId>> {
        if self.seq_gpu_tables.contains_key(&dst_seq_id)
            || self.seq_cpu_tables.contains_key(&dst_seq_id)
        {
            return Err(EngineError::InvalidInput(format!(
                "destination sequence {dst_seq_id} already has allocated blocks"
            )));
        }

        let table = self
            .seq_gpu_tables
            .get(&src_seq_id)
            .ok_or_else(|| EngineError::NotFound(format!("source sequence {src_seq_id} not allocated")))?
            .clone();

        for &block_id in &table {
            self.retain_gpu_block(block_id);
        }

        self.seq_gpu_tables.insert(dst_seq_id, table.clone());
        Ok(table)
    }

    /// Perform Copy-on-Write for `logical_idx` of `seq_id`.
    ///
    /// If the physical block has `ref_count > 1`, allocates a fresh GPU block,
    /// decrements the old block's refcount, updates `seq_id`'s block table, and
    /// returns `Ok(Some((src_gpu_block, dst_gpu_block)))`. If `ref_count == 1`,
    /// detaches any stale prefix cache hash before in-place mutation and returns
    /// `Ok(None)`.
    pub fn copy_on_write(
        &mut self,
        seq_id: SeqId,
        logical_idx: usize,
    ) -> Result<Option<(BlockId, BlockId)>> {
        let old_block_id = {
            let table = self
                .seq_gpu_tables
                .get(&seq_id)
                .ok_or_else(|| EngineError::NotFound(format!("sequence {seq_id} not allocated")))?;
            *table.get(logical_idx).ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "logical block index {logical_idx} out of bounds for sequence {seq_id} (len {})",
                    table.len()
                ))
            })?
        };

        if self.gpu_blocks[old_block_id as usize].ref_count <= 1 {
            // Mutating an exclusively owned block invalidates any cached content hash.
            self.clear_block_hash(old_block_id);
            return Ok(None);
        }

        let new_block_id = self.alloc_gpu_block()?;
        self.release_gpu_block(old_block_id);
        self.seq_gpu_tables
            .get_mut(&seq_id)
            .expect("sequence existence checked above")[logical_idx] = new_block_id;
        Ok(Some((old_block_id, new_block_id)))
    }

    /// Release all GPU or CPU blocks owned by `seq_id`.
    ///
    /// When prefix caching is enabled, GPU blocks with a registered content hash
    /// whose refcount drops to 0 remain in the evictable LRU cache pool instead
    /// of being wiped immediately.
    pub fn free(&mut self, seq_id: SeqId) {
        if let Some(gpu_table) = self.seq_gpu_tables.remove(&seq_id) {
            for block_id in gpu_table {
                self.release_gpu_block(block_id);
            }
        }
        if let Some(cpu_table) = self.seq_cpu_tables.remove(&seq_id) {
            for block_id in cpu_table {
                self.release_cpu_block(block_id);
            }
        }
    }

    pub fn can_swap_out(&self, seq_id: SeqId) -> bool {
        self.seq_gpu_tables
            .get(&seq_id)
            .map(|table| self.free_cpu_blocks.len() >= table.len())
            .unwrap_or(false)
    }

    /// Move `seq_id`'s block table from GPU blocks to CPU swap blocks.
    ///
    /// Returns `(gpu_block_id, cpu_block_id)` copy pairs. Shared GPU blocks keep
    /// their remaining references for other sequences while `seq_id` receives a
    /// private CPU swap block copy.
    pub fn swap_out(&mut self, seq_id: SeqId) -> Result<Vec<(BlockId, BlockId)>> {
        let len = self
            .seq_gpu_tables
            .get(&seq_id)
            .ok_or_else(|| EngineError::NotFound(format!("sequence {seq_id} not on GPU")))?
            .len();

        if self.free_cpu_blocks.len() < len {
            return Err(EngineError::OutOfMemory(format!(
                "not enough CPU swap blocks to swap out sequence {seq_id}: need {len}, free {}",
                self.free_cpu_blocks.len()
            )));
        }

        let gpu_table = self
            .seq_gpu_tables
            .remove(&seq_id)
            .expect("sequence existence checked above");

        let mut cpu_table = Vec::with_capacity(len);
        let mut mapping = Vec::with_capacity(len);
        for gpu_block_id in gpu_table {
            let cpu_block_id = self
                .alloc_cpu_block()
                .expect("CPU swap capacity checked above");
            self.release_gpu_block(gpu_block_id);
            cpu_table.push(cpu_block_id);
            mapping.push((gpu_block_id, cpu_block_id));
        }

        self.seq_cpu_tables.insert(seq_id, cpu_table);
        Ok(mapping)
    }

    pub fn can_swap_in(&self, seq_id: SeqId) -> bool {
        self.seq_cpu_tables
            .get(&seq_id)
            .map(|table| self.num_free_gpu_blocks() >= table.len())
            .unwrap_or(false)
    }

    /// Move `seq_id`'s block table from CPU swap blocks back to GPU blocks.
    ///
    /// Returns `(cpu_block_id, gpu_block_id)` copy pairs.
    pub fn swap_in(&mut self, seq_id: SeqId) -> Result<Vec<(BlockId, BlockId)>> {
        let len = self
            .seq_cpu_tables
            .get(&seq_id)
            .ok_or_else(|| EngineError::NotFound(format!("sequence {seq_id} is not swapped")))?
            .len();

        if self.num_free_gpu_blocks() < len {
            return Err(EngineError::OutOfMemory(format!(
                "not enough GPU blocks to swap in sequence {seq_id}: need {len}, free {}",
                self.num_free_gpu_blocks()
            )));
        }

        let cpu_table = self
            .seq_cpu_tables
            .remove(&seq_id)
            .expect("sequence existence checked above");

        let mut gpu_table = Vec::with_capacity(len);
        let mut mapping = Vec::with_capacity(len);
        for cpu_block_id in cpu_table {
            let gpu_block_id = self
                .alloc_gpu_block()
                .expect("GPU block capacity checked above");
            self.release_cpu_block(cpu_block_id);
            gpu_table.push(gpu_block_id);
            mapping.push((cpu_block_id, gpu_block_id));
        }

        self.seq_gpu_tables.insert(seq_id, gpu_table);
        Ok(mapping)
    }

    /// Point-in-time block pool and prefix cache statistics.
    pub fn stats(&self) -> BlockManagerStats {
        BlockManagerStats {
            gpu_blocks_total: self.config.num_gpu_blocks,
            gpu_blocks_used: self.used_gpu_blocks,
            gpu_blocks_cached: self.evict_len,
            gpu_blocks_free: self.num_free_gpu_blocks(),
            cpu_blocks_total: self.config.num_swap_blocks,
            cpu_blocks_used: self.used_cpu_blocks,
            prefix_cache_hits: self.prefix_cache_hits,
            prefix_cache_queries: self.prefix_cache_queries,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(block_size: usize, num_gpu_blocks: usize, num_swap_blocks: usize, apc: bool) -> CacheConfig {
        CacheConfig {
            block_size,
            num_gpu_blocks,
            num_swap_blocks,
            enable_prefix_caching: apc,
        }
    }

    #[test]
    fn hash_is_deterministic_and_chained() {
        let b0 = [1, 2, 3, 4];
        let b1 = [5, 6, 7, 8];

        let h0a = compute_block_hash(None, &b0);
        let h0b = compute_block_hash(None, &b0);
        assert_eq!(h0a, h0b);

        let h1 = compute_block_hash(Some(h0a), &b1);
        let h1_root = compute_block_hash(None, &b1);
        assert_ne!(h1, h1_root);

        let h0_alt = compute_block_hash(None, &[1, 2, 3, 9]);
        assert_ne!(h0a, h0_alt);
        assert_ne!(h1, compute_block_hash(Some(h0_alt), &b1));
    }

    #[test]
    fn allocate_and_free_basic() {
        let mut bm = BlockManager::new(test_config(4, 4, 2, false));
        assert_eq!(bm.num_free_gpu_blocks(), 4);
        assert_eq!(bm.num_used_gpu_blocks(), 0);

        let tokens = vec![1, 2, 3, 4, 5];
        assert!(bm.can_allocate(&tokens));
        let (table, cached) = bm.allocate(1, &tokens).unwrap();
        assert_eq!(table.len(), 2);
        assert_eq!(cached, 0);
        assert_eq!(bm.block_table(1), Some(table.as_slice()));
        assert_eq!(bm.ref_count(table[0]), 1);
        assert_eq!(bm.ref_count(table[1]), 1);
        assert_eq!(bm.num_used_gpu_blocks(), 2);
        assert_eq!(bm.num_free_gpu_blocks(), 2);

        // Duplicate sequence id rejected.
        assert!(bm.allocate(1, &[1]).is_err());

        // Freeing returns blocks to free list and is idempotent.
        bm.free(1);
        bm.free(1);
        assert_eq!(bm.block_table(1), None);
        assert_eq!(bm.num_used_gpu_blocks(), 0);
        assert_eq!(bm.num_free_gpu_blocks(), 4);
        assert_eq!(bm.ref_count(table[0]), 0);
    }

    #[test]
    fn out_of_blocks_error_and_rollback() {
        let mut bm = BlockManager::new(test_config(2, 3, 0, true));
        // Sequence 1 occupies 2 blocks (4 tokens), caches full prefix block 0.
        let (t1, _) = bm.allocate(1, &[10, 11, 12, 13]).unwrap();
        bm.cache_full_blocks(1, &[10, 11, 12, 13]);
        assert_eq!(bm.num_free_gpu_blocks(), 1);

        // Sequence 2 matches block 0 (active hit, needs 0 new slots) and needs 2 more blocks (only 1 free).
        let queries_before = bm.stats().prefix_cache_queries;
        let hits_before = bm.stats().prefix_cache_hits;
        let p2 = [10, 11, 20, 21, 22];
        assert!(!bm.can_allocate(&p2));
        assert!(matches!(bm.allocate(2, &p2), Err(EngineError::OutOfMemory(_))));

        // Rollback must leave seq 1's refcounts and counters intact.
        assert_eq!(bm.ref_count(t1[0]), 1);
        assert_eq!(bm.ref_count(t1[1]), 1);
        assert_eq!(bm.num_used_gpu_blocks(), 2);
        assert_eq!(bm.num_free_gpu_blocks(), 1);
        assert_eq!(bm.stats().prefix_cache_queries, queries_before);
        assert_eq!(bm.stats().prefix_cache_hits, hits_before);
    }

    #[test]
    fn prefix_cache_hit_miss_and_chained_mismatch() {
        let mut bm = BlockManager::new(test_config(4, 16, 0, true));
        let prompt_a = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let (table_a, cached_a) = bm.allocate(1, &prompt_a).unwrap();
        assert_eq!(cached_a, 0);
        // cache_full_blocks is idempotent.
        bm.cache_full_blocks(1, &prompt_a);
        bm.cache_full_blocks(1, &prompt_a);
        assert_eq!(bm.ref_count(table_a[0]), 1);
        assert_eq!(bm.ref_count(table_a[1]), 1);

        // Exact same prompt hits both full blocks (8 tokens), leaves final token (9) uncached.
        let (table_b, cached_b) = bm.allocate(2, &prompt_a).unwrap();
        assert_eq!(cached_b, 8);
        assert_eq!(table_b[0], table_a[0]);
        assert_eq!(table_b[1], table_a[1]);
        assert_ne!(table_b[2], table_a[2]);
        assert_eq!(bm.ref_count(table_a[0]), 2);
        assert_eq!(bm.ref_count(table_a[1]), 2);

        // Same second block tokens [5,6,7,8] with different first block MUST miss because hashes chain.
        let prompt_c = vec![99, 2, 3, 4, 5, 6, 7, 8, 9];
        let (table_c, cached_c) = bm.allocate(3, &prompt_c).unwrap();
        assert_eq!(cached_c, 0);
        assert_ne!(table_c[0], table_a[0]);
        assert_ne!(table_c[1], table_a[1]);

        let st = bm.stats();
        assert_eq!(st.prefix_cache_queries, 6); // 2 + 2 + 2
        assert_eq!(st.prefix_cache_hits, 2); // 0 + 2 + 0
    }

    #[test]
    fn final_prompt_token_is_never_cached() {
        let mut bm = BlockManager::new(test_config(4, 8, 0, true));
        // Exact multiple of block_size: 8 tokens (2 full blocks).
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let (t1, cached1) = bm.allocate(1, &prompt).unwrap();
        assert_eq!(cached1, 0);
        bm.cache_full_blocks(1, &prompt);
        bm.free(1);

        // When reused, max_cacheable = (8 - 1) / 4 = 1 block (4 tokens),
        // so the last block containing token 8 is freshly computed for logits.
        let (t2, cached2) = bm.allocate(2, &prompt).unwrap();
        assert_eq!(cached2, 4);
        assert_eq!(t2[0], t1[0]);
        assert_ne!(t2[1], t1[1]);
        assert_eq!(bm.stats().prefix_cache_queries, 2); // 1 + 1
        assert_eq!(bm.stats().prefix_cache_hits, 1); // 0 + 1
    }

    #[test]
    fn lru_eviction_of_cached_blocks() {
        let mut bm = BlockManager::new(test_config(2, 3, 0, true));
        // Allocate seq 1 with 1 full block [1, 2] + partial [3], cache block 0, free.
        let (t1, _) = bm.allocate(1, &[1, 2, 3]).unwrap();
        bm.cache_full_blocks(1, &[1, 2, 3]);
        bm.free(1);
        // Evictor: [t1[0]], raw free: [2, t1[1]].
        assert_eq!(bm.stats().gpu_blocks_cached, 1);
        assert_eq!(bm.num_free_gpu_blocks(), 3);

        // Allocate seq 2 with [4, 5, 6], cache block 0, free.
        let (t2, _) = bm.allocate(2, &[4, 5, 6]).unwrap();
        bm.cache_full_blocks(2, &[4, 5, 6]);
        bm.free(2);
        // Evictor (LRU -> MRU): [t1[0], t2[0]], raw free: [t2[1]].
        assert_eq!(bm.stats().gpu_blocks_cached, 2);

        // Touch seq 1's cached prefix so t1[0] becomes MRU and t2[0] becomes LRU.
        let (t1_reuse, cached) = bm.allocate(3, &[1, 2, 99]).unwrap();
        assert_eq!(cached, 2);
        assert_eq!(t1_reuse[0], t1[0]);
        bm.free(3);
        // Evictor (LRU -> MRU): [t2[0], t1[0]], raw free: [t1_reuse[1]].

        // Allocate seq 4 needing 2 blocks -> uses raw free + evicts LRU (t2[0]).
        let (t4, _) = bm.allocate(4, &[7, 8, 9, 10]).unwrap();
        assert!(t4.contains(&t2[0]));
        assert!(!t4.contains(&t1[0]));
        assert_eq!(bm.stats().gpu_blocks_cached, 1);

        // Free seq 4 so there are 2 raw free blocks again, leaving only t1[0] cached.
        bm.free(4);

        // t2[0] hash must be stale/removed (miss).
        let (_t5, c5) = bm.allocate(5, &[4, 5, 11]).unwrap();
        assert_eq!(c5, 0);
        bm.free(5);

        // t1[0] must still be in the prefix cache (hit).
        let (t6, c6) = bm.allocate(6, &[1, 2, 11]).unwrap();
        assert_eq!(c6, 2);
        assert_eq!(t6[0], t1[0]);
    }

    #[test]
    fn fork_cow_and_append_slots() {
        let mut bm = BlockManager::new(test_config(4, 8, 0, true));
        // Partial tail block (3 tokens in 1 block of size 4).
        let (t1, _) = bm.allocate(1, &[1, 2, 3]).unwrap();
        let t2 = bm.fork(1, 2).unwrap();
        assert_eq!(t1, t2);
        assert_eq!(bm.ref_count(t1[0]), 2);

        // Appending 4th token stays in the same logical block -> CoW triggers!
        assert!(bm.can_append_slots(2, 4));
        let copies = bm.append_slots(2, 4).unwrap();
        assert_eq!(copies.len(), 1);
        let (src, dst) = copies[0];
        assert_eq!(src, t1[0]);
        assert_ne!(dst, t1[0]);
        assert_eq!(bm.block_table(1).unwrap()[0], src);
        assert_eq!(bm.block_table(2).unwrap()[0], dst);
        assert_eq!(bm.ref_count(src), 1);
        assert_eq!(bm.ref_count(dst), 1);

        // Appending 5th token allocates a brand new logical block (no CoW).
        assert!(bm.can_append_slots(2, 5));
        let copies2 = bm.append_slots(2, 5).unwrap();
        assert!(copies2.is_empty());
        assert_eq!(bm.block_table(2).unwrap().len(), 2);

        // Explicit copy_on_write on exclusive block returns None.
        assert_eq!(bm.copy_on_write(2, 0).unwrap(), None);

        // Explicit copy_on_write on forked block returns Some((old, new)).
        let _t3 = bm.fork(2, 3).unwrap();
        assert_eq!(bm.ref_count(dst), 2);
        let cow = bm.copy_on_write(3, 0).unwrap();
        assert!(cow.is_some());
        let (old, new_b) = cow.unwrap();
        assert_eq!(old, dst);
        assert_ne!(new_b, dst);
        assert_eq!(bm.ref_count(dst), 1);
        assert_eq!(bm.ref_count(new_b), 1);
    }

    #[test]
    fn swap_out_and_swap_in_roundtrip() {
        let mut bm = BlockManager::new(test_config(2, 4, 4, true));
        let tokens = vec![10, 11, 12, 13, 14];
        let (gpu_orig, _) = bm.allocate(1, &tokens).unwrap();
        bm.cache_full_blocks(1, &tokens);
        assert_eq!(bm.num_used_gpu_blocks(), 3);
        assert_eq!(bm.num_used_cpu_blocks(), 0);

        assert!(bm.can_swap_out(1));
        assert!(!bm.can_swap_in(1));
        let out_map = bm.swap_out(1).unwrap();
        assert_eq!(out_map.len(), 3);
        assert!(bm.is_swapped(1));
        assert_eq!(bm.block_table(1), None);
        assert_eq!(bm.num_used_gpu_blocks(), 0);
        assert_eq!(bm.num_used_cpu_blocks(), 3);
        // Full blocks stay cached in the evictable GPU pool.
        assert_eq!(bm.stats().gpu_blocks_cached, 2);
        assert_eq!(bm.num_free_gpu_blocks(), 4);

        assert!(bm.can_swap_in(1));
        let in_map = bm.swap_in(1).unwrap();
        assert_eq!(in_map.len(), 3);
        assert!(!bm.is_swapped(1));
        assert_eq!(bm.num_used_gpu_blocks(), 3);
        assert_eq!(bm.num_used_cpu_blocks(), 0);
        for (i, &(_, cpu_id)) in out_map.iter().enumerate() {
            assert_eq!(in_map[i].0, cpu_id);
        }
        let restored = bm.block_table(1).unwrap();
        assert_eq!(restored.len(), gpu_orig.len());
        for (i, &(_, new_gpu_id)) in in_map.iter().enumerate() {
            assert_eq!(restored[i], new_gpu_id);
        }

        // Swapping out and freeing a swapped sequence reclaims CPU blocks.
        bm.swap_out(1).unwrap();
        assert_eq!(bm.num_used_cpu_blocks(), 3);
        bm.free(1);
        assert!(!bm.is_swapped(1));
        assert_eq!(bm.num_used_cpu_blocks(), 0);
        assert_eq!(bm.num_free_cpu_blocks(), 4);
    }

    #[test]
    fn stats_conservation_invariant() {
        let mut bm = BlockManager::new(test_config(2, 6, 4, true));
        let check = |bm: &BlockManager| {
            let st = bm.stats();
            assert_eq!(st.gpu_blocks_used + st.gpu_blocks_free, st.gpu_blocks_total);
            assert!(st.gpu_blocks_cached <= st.gpu_blocks_free);
            assert!(st.cpu_blocks_used <= st.cpu_blocks_total);
        };

        check(&bm);
        bm.allocate(1, &[1, 2, 3, 4, 5]).unwrap();
        bm.cache_full_blocks(1, &[1, 2, 3, 4, 5]);
        check(&bm);

        bm.fork(1, 2).unwrap();
        check(&bm);

        bm.swap_out(1).unwrap();
        check(&bm);

        bm.free(2);
        check(&bm);

        bm.swap_in(1).unwrap();
        check(&bm);

        bm.free(1);
        check(&bm);
    }
}
