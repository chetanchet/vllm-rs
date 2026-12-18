use std::ops::Range;

use crate::config::{CacheConfig, ModelConfig};
use crate::model::ops::{dot, softmax_inplace};
use crate::types::BlockId;

/// Paged KV cache pool storing contiguous flat K and V tensors for both
/// GPU (primary) and CPU (swap) block pools.
///
/// Memory layout for each pool is:
/// `[layer, block_id, slot_offset, kv_head, head_dim]`.
#[derive(Debug, Clone)]
pub struct KvCachePool {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    num_gpu_blocks: usize,
    num_cpu_blocks: usize,
    slot_stride: usize,
    block_stride: usize,
    gpu_layer_stride: usize,
    cpu_layer_stride: usize,
    gpu_k: Vec<f32>,
    gpu_v: Vec<f32>,
    cpu_k: Vec<f32>,
    cpu_v: Vec<f32>,
}

impl KvCachePool {
    /// Allocate GPU and CPU KV cache pools sized by `model_config` and `cache_config`.
    pub fn new(model_config: &ModelConfig, cache_config: &CacheConfig) -> Self {
        let num_layers = model_config.num_hidden_layers;
        let num_kv_heads = model_config.num_key_value_heads;
        let head_dim = model_config.head_dim();
        let block_size = cache_config.block_size;
        let num_gpu_blocks = cache_config.num_gpu_blocks;
        let num_cpu_blocks = cache_config.num_swap_blocks;

        let slot_stride = num_kv_heads
            .checked_mul(head_dim)
            .expect("KvCachePool: slot_stride overflow");
        let block_stride = block_size
            .checked_mul(slot_stride)
            .expect("KvCachePool: block_stride overflow");
        let gpu_layer_stride = num_gpu_blocks
            .checked_mul(block_stride)
            .expect("KvCachePool: gpu_layer_stride overflow");
        let cpu_layer_stride = num_cpu_blocks
            .checked_mul(block_stride)
            .expect("KvCachePool: cpu_layer_stride overflow");

        let gpu_total = num_layers
            .checked_mul(gpu_layer_stride)
            .expect("KvCachePool: gpu total elements overflow");
        let cpu_total = num_layers
            .checked_mul(cpu_layer_stride)
            .expect("KvCachePool: cpu total elements overflow");

        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            block_size,
            num_gpu_blocks,
            num_cpu_blocks,
            slot_stride,
            block_stride,
            gpu_layer_stride,
            cpu_layer_stride,
            gpu_k: vec![0.0f32; gpu_total],
            gpu_v: vec![0.0f32; gpu_total],
            cpu_k: vec![0.0f32; cpu_total],
            cpu_v: vec![0.0f32; cpu_total],
        }
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn num_gpu_blocks(&self) -> usize {
        self.num_gpu_blocks
    }

    #[inline]
    pub fn num_cpu_blocks(&self) -> usize {
        self.num_cpu_blocks
    }

    /// Total heap memory occupied by GPU and CPU K/V pools, in bytes.
    pub fn memory_bytes(&self) -> usize {
        (self.gpu_k.len() + self.gpu_v.len() + self.cpu_k.len() + self.cpu_v.len())
            * std::mem::size_of::<f32>()
    }

    #[inline]
    fn gpu_head_range(
        &self,
        layer: usize,
        block_id: BlockId,
        slot_offset: usize,
        kv_head: usize,
    ) -> Range<usize> {
        let block = block_id as usize;
        assert!(layer < self.num_layers, "KvCachePool: layer out of range");
        assert!(
            block < self.num_gpu_blocks,
            "KvCachePool: gpu block_id out of range"
        );
        assert!(
            slot_offset < self.block_size,
            "KvCachePool: slot_offset out of range"
        );
        assert!(
            kv_head < self.num_kv_heads,
            "KvCachePool: kv_head out of range"
        );

        let start = layer * self.gpu_layer_stride
            + block * self.block_stride
            + slot_offset * self.slot_stride
            + kv_head * self.head_dim;
        start..start + self.head_dim
    }

    #[inline]
    fn gpu_block_start(&self, layer: usize, block_id: BlockId) -> usize {
        let block = block_id as usize;
        assert!(layer < self.num_layers, "KvCachePool: layer out of range");
        assert!(
            block < self.num_gpu_blocks,
            "KvCachePool: gpu block_id out of range"
        );
        layer * self.gpu_layer_stride + block * self.block_stride
    }

    #[inline]
    fn cpu_block_start(&self, layer: usize, block_id: BlockId) -> usize {
        let block = block_id as usize;
        assert!(layer < self.num_layers, "KvCachePool: layer out of range");
        assert!(
            block < self.num_cpu_blocks,
            "KvCachePool: cpu block_id out of range"
        );
        layer * self.cpu_layer_stride + block * self.block_stride
    }

    /// Write a single `(key, value)` vector for one `(layer, block_id, slot_offset, kv_head)`.
    pub fn write_kv(
        &mut self,
        layer: usize,
        block_id: BlockId,
        slot_offset: usize,
        kv_head: usize,
        key: &[f32],
        value: &[f32],
    ) {
        assert_eq!(key.len(), self.head_dim, "write_kv: key length mismatch");
        assert_eq!(
            value.len(),
            self.head_dim,
            "write_kv: value length mismatch"
        );
        let range = self.gpu_head_range(layer, block_id, slot_offset, kv_head);
        self.gpu_k[range.clone()].copy_from_slice(key);
        self.gpu_v[range].copy_from_slice(value);
    }

    /// Borrow the key vector stored at `(layer, block_id, slot_offset, kv_head)`.
    #[inline]
    pub fn read_k(
        &self,
        layer: usize,
        block_id: BlockId,
        slot_offset: usize,
        kv_head: usize,
    ) -> &[f32] {
        let range = self.gpu_head_range(layer, block_id, slot_offset, kv_head);
        &self.gpu_k[range]
    }

    /// Borrow the value vector stored at `(layer, block_id, slot_offset, kv_head)`.
    #[inline]
    pub fn read_v(
        &self,
        layer: usize,
        block_id: BlockId,
        slot_offset: usize,
        kv_head: usize,
    ) -> &[f32] {
        let range = self.gpu_head_range(layer, block_id, slot_offset, kv_head);
        &self.gpu_v[range]
    }

    /// Copy one physical GPU block to another across all layers (Copy-on-Write).
    pub fn copy_gpu_block(&mut self, src: BlockId, dst: BlockId) {
        assert!(
            (src as usize) < self.num_gpu_blocks,
            "copy_gpu_block: src out of range"
        );
        assert!(
            (dst as usize) < self.num_gpu_blocks,
            "copy_gpu_block: dst out of range"
        );
        if src == dst {
            return;
        }
        let len = self.block_stride;
        for layer in 0..self.num_layers {
            let src_start = self.gpu_block_start(layer, src);
            let dst_start = self.gpu_block_start(layer, dst);
            self.gpu_k.copy_within(src_start..src_start + len, dst_start);
            self.gpu_v.copy_within(src_start..src_start + len, dst_start);
        }
    }

    /// Copy one physical block from GPU pool to CPU swap pool across all layers.
    pub fn swap_out_block(&mut self, gpu_block: BlockId, cpu_block: BlockId) {
        let len = self.block_stride;
        for layer in 0..self.num_layers {
            let gpu_start = self.gpu_block_start(layer, gpu_block);
            let cpu_start = self.cpu_block_start(layer, cpu_block);
            self.cpu_k[cpu_start..cpu_start + len]
                .copy_from_slice(&self.gpu_k[gpu_start..gpu_start + len]);
            self.cpu_v[cpu_start..cpu_start + len]
                .copy_from_slice(&self.gpu_v[gpu_start..gpu_start + len]);
        }
    }

    /// Copy one physical block from CPU swap pool to GPU pool across all layers.
    pub fn swap_in_block(&mut self, cpu_block: BlockId, gpu_block: BlockId) {
        let len = self.block_stride;
        for layer in 0..self.num_layers {
            let cpu_start = self.cpu_block_start(layer, cpu_block);
            let gpu_start = self.gpu_block_start(layer, gpu_block);
            self.gpu_k[gpu_start..gpu_start + len]
                .copy_from_slice(&self.cpu_k[cpu_start..cpu_start + len]);
            self.gpu_v[gpu_start..gpu_start + len]
                .copy_from_slice(&self.cpu_v[cpu_start..cpu_start + len]);
        }
    }

    /// Apply scheduled cache operations in safe order:
    /// 1. `swap_out`: `(gpu_block, cpu_block)` pairs (save evicted blocks before reuse)
    /// 2. `swap_in`: `(cpu_block, gpu_block)` pairs
    /// 3. `copies`: `(src_gpu, dst_gpu)` pairs (Copy-on-Write)
    pub fn apply_cache_ops(
        &mut self,
        swap_in: &[(BlockId, BlockId)],
        swap_out: &[(BlockId, BlockId)],
        copies: &[(BlockId, BlockId)],
    ) {
        for &(gpu_block, cpu_block) in swap_out {
            self.swap_out_block(gpu_block, cpu_block);
        }
        for &(cpu_block, gpu_block) in swap_in {
            self.swap_in_block(cpu_block, gpu_block);
        }
        for &(src, dst) in copies {
            self.copy_gpu_block(src, dst);
        }
    }

    /// Zero all GPU and CPU KV cache buffers.
    pub fn clear(&mut self) {
        self.gpu_k.fill(0.0);
        self.gpu_v.fill(0.0);
        self.cpu_k.fill(0.0);
        self.cpu_v.fill(0.0);
    }
}

/// Compute single-token causal Grouped-Query Attention (GQA) directly over
/// paged physical KV cache blocks referenced by `block_table`.
///
/// For position `pos in 0..seq_len`, K/V vectors are read from
/// `block_table[pos / block_size]` at slot `pos % block_size`.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_token(
    out: &mut [f32],
    q: &[f32],
    kv_cache: &KvCachePool,
    layer: usize,
    block_table: &[BlockId],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) {
    assert_eq!(
        out.len(),
        num_q_heads * head_dim,
        "paged_attention_token: out length mismatch"
    );
    assert_eq!(
        q.len(),
        num_q_heads * head_dim,
        "paged_attention_token: q length mismatch"
    );
    assert!(
        num_kv_heads > 0 && num_q_heads % num_kv_heads == 0,
        "paged_attention_token: num_q_heads must be divisible by num_kv_heads"
    );
    assert_eq!(
        num_kv_heads,
        kv_cache.num_kv_heads(),
        "paged_attention_token: num_kv_heads mismatch with kv_cache"
    );
    assert_eq!(
        head_dim,
        kv_cache.head_dim(),
        "paged_attention_token: head_dim mismatch with kv_cache"
    );
    assert!(
        layer < kv_cache.num_layers(),
        "paged_attention_token: layer out of range"
    );

    if seq_len == 0 {
        out.fill(0.0);
        return;
    }

    let block_size = kv_cache.block_size();
    let needed_blocks = seq_len.div_ceil(block_size);
    assert!(
        block_table.len() >= needed_blocks,
        "paged_attention_token: block_table too short for seq_len"
    );

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let kv_group_size = num_q_heads / num_kv_heads;
    let mut scores = vec![0.0f32; seq_len];

    for qh in 0..num_q_heads {
        let kvh = qh / kv_group_size;
        let q_head = &q[qh * head_dim..(qh + 1) * head_dim];

        for (pos, score) in scores.iter_mut().enumerate() {
            let block_id = block_table[pos / block_size];
            let slot_offset = pos % block_size;
            let k_vec = kv_cache.read_k(layer, block_id, slot_offset, kvh);
            *score = dot(q_head, k_vec) * scale;
        }

        softmax_inplace(&mut scores);

        let out_head = &mut out[qh * head_dim..(qh + 1) * head_dim];
        out_head.fill(0.0);
        for (pos, &weight) in scores.iter().enumerate() {
            let block_id = block_table[pos / block_size];
            let slot_offset = pos % block_size;
            let v_vec = kv_cache.read_v(layer, block_id, slot_offset, kvh);
            for (o, &vv) in out_head.iter_mut().zip(v_vec.iter()) {
                *o += weight * vv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_configs() -> (ModelConfig, CacheConfig) {
        let model = ModelConfig {
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            hidden_size: 32, // head_dim = 8
            ..ModelConfig::tiny()
        };
        let cache = CacheConfig {
            block_size: 4,
            num_gpu_blocks: 8,
            num_swap_blocks: 4,
            enable_prefix_caching: false,
        };
        (model, cache)
    }

    #[test]
    fn kv_cache_write_read_copy_swap_and_clear() {
        let (model, cache) = test_configs();
        let mut pool = KvCachePool::new(&model, &cache);
        let head_dim = model.head_dim();
        assert_eq!(pool.block_size(), 4);
        assert_eq!(pool.num_layers(), 2);
        assert_eq!(pool.num_kv_heads(), 2);
        assert_eq!(pool.head_dim(), 8);
        assert_eq!(pool.num_gpu_blocks(), 8);
        assert_eq!(pool.num_cpu_blocks(), 4);
        assert!(pool.memory_bytes() > 0);

        let k: Vec<f32> = (0..head_dim).map(|i| i as f32 + 1.0).collect();
        let v: Vec<f32> = (0..head_dim).map(|i| -(i as f32 + 0.5)).collect();
        pool.write_kv(1, 3, 2, 1, &k, &v);
        assert_eq!(pool.read_k(1, 3, 2, 1), k.as_slice());
        assert_eq!(pool.read_v(1, 3, 2, 1), v.as_slice());

        // Self copy is a safe no-op.
        pool.copy_gpu_block(3, 3);
        assert_eq!(pool.read_k(1, 3, 2, 1), k.as_slice());

        // Apply swap_out -> swap_in -> copy pipeline.
        pool.apply_cache_ops(&[(1, 6)], &[(3, 1)], &[(6, 7)]);
        assert_eq!(pool.read_k(1, 6, 2, 1), k.as_slice());
        assert_eq!(pool.read_v(1, 6, 2, 1), v.as_slice());
        assert_eq!(pool.read_k(1, 7, 2, 1), k.as_slice());
        assert_eq!(pool.read_v(1, 7, 2, 1), v.as_slice());

        pool.clear();
        assert!(pool.read_k(1, 7, 2, 1).iter().all(|&x| x == 0.0));
        assert!(pool.read_v(1, 7, 2, 1).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn paged_attention_matches_dense_across_non_contiguous_blocks() {
        let (model, cache) = test_configs();
        let mut pool = KvCachePool::new(&model, &cache);

        let num_q_heads = model.num_attention_heads;
        let num_kv_heads = model.num_key_value_heads;
        let head_dim = model.head_dim();
        let block_size = cache.block_size;
        let seq_len = 11; // spans 3 blocks with partial tail block (4 + 4 + 3)
        let block_table: Vec<BlockId> = vec![6, 1, 4];

        let mut dense_k = vec![vec![vec![0.0f32; head_dim]; num_kv_heads]; seq_len];
        let mut dense_v = vec![vec![vec![0.0f32; head_dim]; num_kv_heads]; seq_len];

        for pos in 0..seq_len {
            let blk = block_table[pos / block_size];
            let slot = pos % block_size;
            for kvh in 0..num_kv_heads {
                for d in 0..head_dim {
                    let kv = ((pos * 17 + kvh * 7 + d * 3) as f32 * 0.13).sin();
                    let vv = ((pos * 11 + kvh * 5 + d * 13) as f32 * 0.17).cos();
                    dense_k[pos][kvh][d] = kv;
                    dense_v[pos][kvh][d] = vv;
                }
                pool.write_kv(0, blk, slot, kvh, &dense_k[pos][kvh], &dense_v[pos][kvh]);
            }
        }

        let q: Vec<f32> = (0..num_q_heads * head_dim)
            .map(|i| ((i * 23) as f32 * 0.11).sin())
            .collect();

        let mut paged_out = vec![0.0f32; num_q_heads * head_dim];
        paged_attention_token(
            &mut paged_out,
            &q,
            &pool,
            0,
            &block_table,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
        );

        // Naive dense reference.
        let mut dense_out = vec![0.0f32; num_q_heads * head_dim];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let group = num_q_heads / num_kv_heads;
        for qh in 0..num_q_heads {
            let kvh = qh / group;
            let qh_slice = &q[qh * head_dim..(qh + 1) * head_dim];
            let mut scores = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                scores.push(dot(qh_slice, &dense_k[pos][kvh]) * scale);
            }
            softmax_inplace(&mut scores);
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for pos in 0..seq_len {
                    acc += scores[pos] * dense_v[pos][kvh][d];
                }
                dense_out[qh * head_dim + d] = acc;
            }
        }

        for (i, (&p, &d)) in paged_out.iter().zip(dense_out.iter()).enumerate() {
            assert!(
                (p - d).abs() < 1e-6,
                "mismatch at {i}: paged={p}, dense={d}"
            );
        }
    }
}
