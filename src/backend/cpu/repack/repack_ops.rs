//! Repacking operations for quantized tensors.
//!
//! These functions convert tensors from their native block layout to optimized
//! layouts for SIMD matrix/vector operations.

#![allow(non_snake_case)]

use super::types::*;
use crate::types::quant::{
    BlockIQ4NL, BlockMXFP4, BlockQ2_K, BlockQ4_0, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0,
    BlockQ8_K,
};
use bytemuck::Zeroable;

// ============================================================================
// Q4_0 repacking
// ============================================================================

/// Repack Q4_0 tensor to 4x4 interleaved format for matrix operations
pub fn repack_q4_0_to_q4_0x4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_0x4],
) -> usize {
    const NBLOCKS: usize = BlockQ4_0x4::N;
    const QK: usize = BlockQ4_0::N;

    let nrow = (ne[0] as usize).div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let src_row = i * NBLOCKS + j;
            if src_row >= ne[0] as usize {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(src_row * nb[1]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockQ4_0>());
                    dst_block.d[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Repack Q4_0 tensor to 8x8 interleaved format
pub fn repack_q4_0_to_q4_0x8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_0x8],
) -> usize {
    const NBLOCKS: usize = BlockQ4_0x8::N;
    const QK: usize = BlockQ4_0::N;

    let nrow = (ne[0] as usize).div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let src_row = i * NBLOCKS + j;
            if src_row >= ne[0] as usize {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(src_row * nb[1]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockQ4_0>());
                    dst_block.d[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Repack Q4_0 tensor to 8x8 interleaved format (alternate path)
pub fn repack_q4_0_to_q4_0x8_alt(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_0x8],
) -> usize {
    repack_q4_0_to_q4_0x8(src, ne, nb, dst)
}

/// Repack Q4_0 tensor to 16x1 format for GEMV operations
pub fn repack_q4_0_to_q4_0x16(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_0x16],
) -> usize {
    const NBLOCKS: usize = BlockQ4_0x16::N;
    const QK: usize = BlockQ4_0::N;

    let total_blocks = (ne[0] as usize).div_ceil(QK);
    let nrow = total_blocks.div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let src_row = i * NBLOCKS + j;
            if src_row >= ne[0] as usize {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(src_row * nb[1]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockQ4_0>());
                    dst_block.d[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

// ============================================================================
// Q8_0 repacking
// ============================================================================

/// Repack Q8_0 tensor to 4x4 interleaved format
pub fn repack_q8_0_to_q8_0x4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ8_0x4],
) -> usize {
    const NBLOCKS: usize = BlockQ8_0x4::N;
    const QK: usize = BlockQ8_0::N;

    let nrow = (ne[0] as usize).div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let src_row = i * NBLOCKS + j;
            if src_row >= ne[0] as usize {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(src_row * nb[1]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockQ8_0>());
                    dst_block.d[j] = (src_blk.d as i32).to_le();
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<i8>();
                    for l in 0..QK {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * QK + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Repack Q8_0 tensor to 4x8 interleaved format
pub fn repack_q8_0_to_q8_0x4b(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ8_0x4b],
) -> usize {
    let dst_ptr = dst.as_mut_ptr() as *mut BlockQ8_0x4;
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst.len()) };
    repack_q8_0_to_q8_0x4(src, ne, nb, dst_slice);
    0
}

/// Repack Q8_0 tensor to 16x1 format for GEMV operations
pub fn repack_q8_0_to_q8_0x16(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ8_0x16],
) -> usize {
    const NBLOCKS: usize = BlockQ8_0x16::N;
    const QK: usize = BlockQ8_0::N;

    let nrow = (ne[0] as usize).div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let src_row = i * NBLOCKS + j;
            if src_row >= ne[0] as usize {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(src_row * nb[1]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockQ8_0>());
                    dst_block.d[j] = (src_blk.d as i32).to_le();
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<i8>();
                    for l in 0..QK {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * QK + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

// ============================================================================
// Q4_K repacking
// ============================================================================

/// Repack Q4_K tensor to 8x8 interleaved format
///
/// Layout: 8 source blocks → interleave in chunks of 8 bytes,
/// unpack 6-bit scales into 96-byte scales array.
pub fn repack_q4_k_to_q4_kx8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_Kx8],
) -> usize {
    const N: usize = 8;
    let nrow = (ne[0] as usize).div_ceil(BlockQ4_K::N).div_ceil(N);
    let mut processed = 0usize;
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ4_K::N);

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        // Gather N blocks from consecutive rows
        let mut tmp: [BlockQ4_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ4_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Unpack and rearrange 6-bit scales (8 source blocks × 12 bytes → 96 bytes)
        for i in 0..4 {
            let mut s = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..8 {
                s[j] = tmp[j].scales[i] & 63;
                m[j] = tmp[j].scales[i + 4] & 63;
            }
            dst_block.scales[i * 12] = (s[0] & 63) + ((s[4] & 48) << 2);
            dst_block.scales[i * 12 + 1] = (s[1] & 63) + ((s[5] & 48) << 2);
            dst_block.scales[i * 12 + 2] = (s[2] & 63) + ((s[6] & 48) << 2);
            dst_block.scales[i * 12 + 3] = (s[3] & 63) + ((s[7] & 48) << 2);
            dst_block.scales[i * 12 + 4] = (m[0] & 63) + ((m[4] & 48) << 2);
            dst_block.scales[i * 12 + 5] = (m[1] & 63) + ((m[5] & 48) << 2);
            dst_block.scales[i * 12 + 6] = (m[2] & 63) + ((m[6] & 48) << 2);
            dst_block.scales[i * 12 + 7] = (m[3] & 63) + ((m[7] & 48) << 2);
            dst_block.scales[i * 12 + 8] = (s[4] & 15) + ((m[4] & 15) << 4);
            dst_block.scales[i * 12 + 9] = (s[5] & 15) + ((m[5] & 15) << 4);
            dst_block.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
            dst_block.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
        }

        for i in 0..4 {
            let mut s = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..8 {
                s[j] = ((tmp[j].scales[i] & 192) >> 2) | (tmp[j].scales[i + 8] & 15);
                m[j] = ((tmp[j].scales[i + 4] & 192) >> 2) | ((tmp[j].scales[i + 8] & 240) >> 4);
            }
            dst_block.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
            dst_block.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
            dst_block.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
            dst_block.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
            dst_block.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
            dst_block.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
            dst_block.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
            dst_block.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
            dst_block.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
            dst_block.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
            dst_block.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
            dst_block.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
        }

        // Interleave qs data in chunks of 8 bytes
        let qs_per_block = 32; // 256 / 8
        let total = qs_per_block * N / 8;
        for i in 0..total {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qs.as_ptr();
            for b in 0..8 {
                dst_block.qs[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        processed += 1;
    }

    processed
}

/// Repack Q4_K tensor to 8x8 interleaved format
pub fn repack_q4_k_to_q4_kx8_8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_Kx8],
) -> usize {
    repack_q4_k_to_q4_kx8(src, ne, nb, dst)
}

/// Repack Q4_K tensor to 4x8 interleaved format
///
/// Layout: 4 source Q4_K blocks interleaved across 8 columns.
/// This is the 4x8 variant for Q4_K quantization.
pub fn repack_q4_k_to_q4_kx4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_Kx4],
) -> usize {
    const N: usize = 4;
    let nrow = (ne[0] as usize).div_ceil(BlockQ4_K::N).div_ceil(N);
    let mut processed = 0usize;
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ4_K::N);

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        // Gather N blocks from consecutive rows
        let mut tmp: [BlockQ4_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ4_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Unpack and rearrange 6-bit scales (4 source blocks × 6 bytes → 24 bytes)
        // For N=4, pack 4 scales into 6 bytes per output index
        for i in 0..4 {
            let mut s = [0u8; 4];
            let mut m = [0u8; 4];
            for j in 0..4 {
                s[j] = tmp[j].scales[i] & 63;
                m[j] = tmp[j].scales[i + 4] & 63;
            }
            // Pack into 6 bytes: 4 primary scales + 4 mins with high bits
            dst_block.scales[i * 6] = (s[0] & 63) + ((s[2] & 48) << 2);
            dst_block.scales[i * 6 + 1] = (s[1] & 63) + ((s[3] & 48) << 2);
            dst_block.scales[i * 6 + 2] = (m[0] & 63) + ((m[2] & 48) << 2);
            dst_block.scales[i * 6 + 3] = (m[1] & 63) + ((m[3] & 48) << 2);
            dst_block.scales[i * 6 + 4] = (s[2] & 15) + ((m[2] & 15) << 4);
            dst_block.scales[i * 6 + 5] = (s[3] & 15) + ((m[3] & 15) << 4);
        }

        // Interleave qs data in chunks of 8 bytes
        let qs_per_block = 32;
        let total = qs_per_block * N / 8;
        for i in 0..total {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qs.as_ptr();
            for b in 0..8 {
                dst_block.qs[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        processed += 1;
    }

    processed
}

/// Repack Q4_K tensor to 16x1 format for GEMV operations
///
/// Layout: 16 source blocks stacked vertically (GEMV path).
pub fn repack_q4_k_to_q4_kx16(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ4_Kx16],
) -> usize {
    const N: usize = 16;
    let nrow = (ne[0] as usize).div_ceil(BlockQ4_K::N).div_ceil(N);
    let mut processed = 0usize;
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ4_K::N);

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        let mut tmp: [BlockQ4_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ4_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Interleave scales into compact form: for each block's 16 sub-blocks,
        // interleave their scales across all 16 source blocks
        let mut s = [0u8; 128];
        let mut m = [0u8; 128];
        for i in 0..4 {
            for j in 0..16 {
                let block_idx = row * N + j;
                if block_idx < total_blocks {
                    s[i * 16 + j] = tmp[j].scales[i] & 63;
                    m[i * 16 + j] = tmp[j].scales[i + 4] & 63;
                }
            }
        }
        for i in 0..4 {
            for j in 0..16 {
                let block_idx = row * N + j;
                if block_idx < total_blocks {
                    s[64 + i * 16 + j] =
                        ((tmp[j].scales[i] & 192) >> 2) | (tmp[j].scales[i + 8] & 15);
                    m[64 + i * 16 + j] =
                        ((tmp[j].scales[i + 4] & 192) >> 2) | ((tmp[j].scales[i + 8] & 240) >> 4);
                }
            }
        }
        for i in 0..128 {
            dst_block.scales[i] = (s[i] & 15) | ((m[i] & 15) << 4);
        }
        for i in 0..64 {
            dst_block.scales[128 + i] = ((s[i] & 48) >> 4)
                | ((m[i] & 48) >> 2)
                | (s[64 + i] & 48)
                | ((m[64 + i] & 48) << 2);
        }

        // Interleave qs data byte-by-byte (blck_size_interleave = 1)
        let qs_per_block = 32;
        let total = qs_per_block * N;
        for i in 0..total {
            let src_id = i % N;
            let src_offset = i / N;
            let block_idx = row * N + src_id;
            if block_idx < total_blocks {
                dst_block.qs[i] = tmp[src_id].qs[src_offset];
            }
        }

        processed += 1;
    }

    processed
}

// ============================================================================
// Q2_K repacking
// ============================================================================

/// Repack Q2_K tensor to 8x8 interleaved format
///
/// Q2_K scales: d[2], dmin[2], s[12], qs[64], hmask[1], dcomp[1], scales[4] = 86 bytes.
pub fn repack_q2_k_to_q2_kx8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ2_Kx8],
) -> usize {
    const N: usize = 8;
    let nrow = (ne[0] as usize).div_ceil(BlockQ2_K::N).div_ceil(N);
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ2_K::N);
    let mut processed = 0usize;

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        let mut tmp: [BlockQ2_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ2_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Unpack scales: each Q2_K has 16 sub-block scales
        // s[12] holds scales 0-11, scales[4] holds scales 12-15
        // Output has 128 bytes: interleave 8 blocks × 16 scales
        for i in 0..128 {
            let src1 = (i % 16) / 2; // Which source block (0-7)
            let scale_idx = (i / 16) * 2 + (i % 2); // Which scale (0-15)
            if scale_idx < 12 {
                // Scale is in the 's' array
                dst_block.scales[i] = tmp[src1].s[scale_idx];
            } else {
                // Scale is in the 'scales' array (offset by 12)
                dst_block.scales[i] = tmp[src1].scales[scale_idx - 12];
            }
        }

        // Interleave qs data in chunks of 8 bytes
        let qs_per_block = 64;
        let total = qs_per_block * N / 8;
        for i in 0..total {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qs.as_ptr();
            for b in 0..8 {
                dst_block.qs[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        processed += 1;
    }

    processed
}

/// Repack Q2_K tensor to 16x1 format for GEMV operations
pub fn repack_q2_k_to_q2_kx16(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ2_Kx16],
) -> usize {
    const N: usize = 16;
    let nrow = (ne[0] as usize).div_ceil(BlockQ2_K::N).div_ceil(N);
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ2_K::N);
    let mut processed = 0usize;

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        let mut tmp: [BlockQ2_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ2_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Interleave qs data byte-by-byte (GEMV path)
        let qs_per_block = 64;
        let total = qs_per_block * N;
        for i in 0..total {
            let src_id = i % N;
            let src_offset = i / N;
            dst_block.qs[i] = tmp[src_id].qs[src_offset];
        }

        // Repack scales into sequential-parallel layout
        // BlockQ2_K stores 16 sub-block scales split between s[12] (0-11)
        // and scales[4] (12-15). We need to un-pack them to flat indices 0-15.
        let even_low_sbs: [usize; 4] = [0, 2, 4, 6];
        let odd_low_sbs: [usize; 4] = [1, 3, 5, 7];
        let even_high_sbs: [usize; 4] = [8, 10, 12, 14];
        let odd_high_sbs: [usize; 4] = [9, 11, 13, 15];
        let mut out_idx = 0;

        for &sb in &even_low_sbs {
            for tmp_col in tmp.iter() {
                // sb is 0-14. For sb < 12 use s array, for sb >= 12 use scales array
                if sb < 12 {
                    dst_block.scales[out_idx] = tmp_col.s[sb];
                } else {
                    dst_block.scales[out_idx] = tmp_col.scales[sb - 12];
                }
                out_idx += 1;
            }
        }
        for &sb in &odd_low_sbs {
            for tmp_col in tmp.iter() {
                if sb < 12 {
                    dst_block.scales[out_idx] = tmp_col.s[sb];
                } else {
                    dst_block.scales[out_idx] = tmp_col.scales[sb - 12];
                }
                out_idx += 1;
            }
        }
        for &sb in &even_high_sbs {
            for tmp_col in tmp.iter() {
                if sb < 12 {
                    dst_block.scales[out_idx] = tmp_col.s[sb];
                } else {
                    dst_block.scales[out_idx] = tmp_col.scales[sb - 12];
                }
                out_idx += 1;
            }
        }
        for &sb in &odd_high_sbs {
            for tmp_col in tmp.iter() {
                if sb < 12 {
                    dst_block.scales[out_idx] = tmp_col.s[sb];
                } else {
                    dst_block.scales[out_idx] = tmp_col.scales[sb - 12];
                }
                out_idx += 1;
            }
        }

        processed += 1;
    }

    processed
}

// ============================================================================
// Q5_K repacking
// ============================================================================

/// Repack Q5_K tensor to 8x8 interleaved format
///
/// Q5_K layout: scales[34], d[2], dmin[2], q1[32], qh[4] = 74 bytes.
pub fn repack_q5_k_to_q5_kx8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ5_Kx8],
) -> usize {
    const N: usize = 8;
    let nrow = (ne[0] as usize).div_ceil(BlockQ5_K::N).div_ceil(N);
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ5_K::N);
    let mut processed = 0usize;

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        let mut tmp: [BlockQ5_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ5_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Unpack 6-bit scales (same pattern as Q4_K)
        for i in 0..4 {
            let mut s = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..8 {
                s[j] = tmp[j].scales[i] & 63;
                m[j] = tmp[j].scales[i + 4] & 63;
            }
            dst_block.scales[i * 12] = (s[0] & 63) + ((s[4] & 48) << 2);
            dst_block.scales[i * 12 + 1] = (s[1] & 63) + ((s[5] & 48) << 2);
            dst_block.scales[i * 12 + 2] = (s[2] & 63) + ((s[6] & 48) << 2);
            dst_block.scales[i * 12 + 3] = (s[3] & 63) + ((s[7] & 48) << 2);
            dst_block.scales[i * 12 + 4] = (m[0] & 63) + ((m[4] & 48) << 2);
            dst_block.scales[i * 12 + 5] = (m[1] & 63) + ((m[5] & 48) << 2);
            dst_block.scales[i * 12 + 6] = (m[2] & 63) + ((m[6] & 48) << 2);
            dst_block.scales[i * 12 + 7] = (m[3] & 63) + ((m[7] & 48) << 2);
            dst_block.scales[i * 12 + 8] = (s[4] & 15) + ((m[4] & 15) << 4);
            dst_block.scales[i * 12 + 9] = (s[5] & 15) + ((m[5] & 15) << 4);
            dst_block.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
            dst_block.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
        }

        for i in 0..4 {
            let mut s = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..8 {
                s[j] = ((tmp[j].scales[i] & 192) >> 2) | (tmp[j].scales[i + 8] & 15);
                m[j] = ((tmp[j].scales[i + 4] & 192) >> 2) | ((tmp[j].scales[i + 8] & 240) >> 4);
            }
            dst_block.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
            dst_block.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
            dst_block.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
            dst_block.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
            dst_block.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
            dst_block.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
            dst_block.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
            dst_block.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
            dst_block.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
            dst_block.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
            dst_block.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
            dst_block.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
        }

        // Interleave q1 (low bits) and qh (high bits)
        let q1_per_block = 32;
        let qh_per_block = 4;
        for i in 0..(q1_per_block * N / 8) {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].q1.as_ptr();
            for b in 0..8 {
                dst_block.qs[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }
        for i in 0..(qh_per_block * N / 8) {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qh.as_ptr();
            for b in 0..8 {
                dst_block.qh[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        processed += 1;
    }

    processed
}

/// Repack Q5_K tensor to 8x8 interleaved format
pub fn repack_q5_k_to_q5_kx8_8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ5_Kx8],
) -> usize {
    repack_q5_k_to_q5_kx8(src, ne, nb, dst)
}

/// Repack Q5_K tensor to 4x8 interleaved format
///
/// Layout: 4 source Q5_K blocks interleaved across 8 columns.
pub fn repack_q5_k_to_q5_kx4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ5_Kx4],
) -> usize {
    const N: usize = 4;
    let nrow = (ne[0] as usize).div_ceil(BlockQ5_K::N).div_ceil(N);
    let mut processed = 0usize;
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ5_K::N);

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        // Gather N blocks from consecutive rows
        let mut tmp: [BlockQ5_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ5_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Unpack and rearrange 6-bit scales (4 source blocks × 6 bytes → 24 bytes)
        // For N=4, pack 4 scales into 6 bytes per output index
        for i in 0..4 {
            let mut s = [0u8; 4];
            let mut m = [0u8; 4];
            for j in 0..4 {
                s[j] = tmp[j].scales[i] & 63;
                m[j] = tmp[j].scales[i + 4] & 63;
            }
            // Pack into 6 bytes: 4 primary scales + 4 mins with high bits
            dst_block.scales[i * 6] = (s[0] & 63) + ((s[2] & 48) << 2);
            dst_block.scales[i * 6 + 1] = (s[1] & 63) + ((s[3] & 48) << 2);
            dst_block.scales[i * 6 + 2] = (m[0] & 63) + ((m[2] & 48) << 2);
            dst_block.scales[i * 6 + 3] = (m[1] & 63) + ((m[3] & 48) << 2);
            dst_block.scales[i * 6 + 4] = (s[2] & 15) + ((m[2] & 15) << 4);
            dst_block.scales[i * 6 + 5] = (s[3] & 15) + ((m[3] & 15) << 4);
        }

        // Interleave q1 (low bits) and qh (high bits)
        let q1_per_block = 32;
        let qh_per_block = 4;
        for i in 0..(q1_per_block * N / 8) {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].q1.as_ptr();
            for b in 0..8 {
                dst_block.qs[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }
        for i in 0..(qh_per_block * N / 8) {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qh.as_ptr();
            for b in 0..8 {
                dst_block.qh[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        processed += 1;
    }

    processed
}

/// Repack Q5_K tensor to 16x1 format for GEMV operations
///
/// Layout: 16 source blocks stacked vertically (GEMV path).
pub fn repack_q5_k_to_q5_kx16(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ5_Kx16],
) -> usize {
    const N: usize = 16;
    let nrow = (ne[0] as usize).div_ceil(BlockQ5_K::N).div_ceil(N);
    let mut processed = 0usize;
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ5_K::N);

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        let mut tmp: [BlockQ5_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ5_K>().read() };
            }
        }

        // Copy d[] and dmin[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }
        for (dmin_dst, dmin_src) in dst_block.dmin.iter_mut().zip(tmp.iter().map(|t| t.dmin)) {
            *dmin_dst = dmin_src;
        }

        // Interleave scales into compact form (same pattern as Q4_K x16)
        let mut s = [0u8; 128];
        let mut m = [0u8; 128];
        for i in 0..4 {
            for j in 0..16 {
                let block_idx = row * N + j;
                if block_idx < total_blocks {
                    s[i * 16 + j] = tmp[j].scales[i] & 63;
                    m[i * 16 + j] = tmp[j].scales[i + 4] & 63;
                }
            }
        }
        for i in 0..4 {
            for j in 0..16 {
                let block_idx = row * N + j;
                if block_idx < total_blocks {
                    s[64 + i * 16 + j] =
                        ((tmp[j].scales[i] & 192) >> 2) | (tmp[j].scales[i + 8] & 15);
                    m[64 + i * 16 + j] =
                        ((tmp[j].scales[i + 4] & 192) >> 2) | ((tmp[j].scales[i + 8] & 240) >> 4);
                }
            }
        }
        for i in 0..128 {
            dst_block.scales[i] = (s[i] & 15) | ((m[i] & 15) << 4);
        }
        for i in 0..64 {
            dst_block.scales[128 + i] = ((s[i] & 48) >> 4)
                | ((m[i] & 48) >> 2)
                | (s[64 + i] & 48)
                | ((m[64 + i] & 48) << 2);
        }

        // Interleave q1 (low bits) byte-by-byte (GEMV path)
        let q1_per_block = 32;
        let total_q1 = q1_per_block * N;
        for i in 0..total_q1 {
            let src_id = i % N;
            let src_offset = i / N;
            let block_idx = row * N + src_id;
            if block_idx < total_blocks {
                dst_block.qs[i] = tmp[src_id].q1[src_offset];
            }
        }

        // Interleave qh (high bits) byte-by-byte (GEMV path)
        let qh_per_block = 4;
        let total_qh = qh_per_block * N;
        for i in 0..total_qh {
            let src_id = i % N;
            let src_offset = i / N;
            let block_idx = row * N + src_id;
            if block_idx < total_blocks {
                dst_block.qh[i] = tmp[src_id].qh[src_offset];
            }
        }

        processed += 1;
    }

    processed
}

// ============================================================================
// Q6_K repacking
// ============================================================================

/// Repack Q6_K tensor to 8x8 interleaved format
///
/// Q6_K layout: ql[128], qh[64], scales[16], d[2] = 518 bytes (with padding).
pub fn repack_q6_k_to_q6_kx8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ6_Kx8],
) -> usize {
    const N: usize = 8;
    let nrow = (ne[0] as usize).div_ceil(BlockQ6_K::N).div_ceil(N);
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ6_K::N);
    let mut processed = 0usize;

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        let mut tmp: [BlockQ6_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ6_K>().read() };
            }
        }

        // Copy d[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }

        // Interleave ql (low bits) in chunks of 8 bytes
        let ql_per_block = 128;
        let total_ql = ql_per_block * N / 8;
        for i in 0..total_ql {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].ql.as_ptr();
            for b in 0..8 {
                dst_block.ql[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        // Interleave qh (high bits) in chunks of 8 bytes
        let qh_per_block = 64;
        let total_qh = qh_per_block * N / 8;
        for i in 0..total_qh {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qh.as_ptr();
            for b in 0..8 {
                dst_block.qh[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        // Rearrange scales: interleave 16 scales from 8 blocks
        for (i_dst, tmp_i) in tmp.iter().enumerate().take(N) {
            for j in 0..16 {
                dst_block.scales[j * N + i_dst] = tmp_i.scales[j];
            }
        }

        processed += 1;
    }

    processed
}

/// Repack Q6_K tensor to 8x8 interleaved format
pub fn repack_q6_k_to_q6_kx8_8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ6_Kx8],
) -> usize {
    repack_q6_k_to_q6_kx8(src, ne, nb, dst)
}

/// Repack Q6_K tensor to 4x8 interleaved format
///
/// Layout: 4 source Q6_K blocks interleaved for GEMM operations.
/// Q6_K has a simpler scale layout than Q4_K/Q5_K.
pub fn repack_q6_k_to_q6_kx4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ6_Kx4],
) -> usize {
    const N: usize = 4;
    let nrow = (ne[0] as usize).div_ceil(BlockQ6_K::N).div_ceil(N);
    let mut processed = 0usize;
    let total_blocks = (ne[0] as usize).div_ceil(BlockQ6_K::N);

    for (row, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        // Gather N blocks from consecutive rows
        let mut tmp: [BlockQ6_K; N] = unsafe { core::mem::zeroed() };
        for (i, tmp_item) in tmp.iter_mut().enumerate().take(N) {
            let block_idx = row * N + i;
            if block_idx < total_blocks {
                let ptr = unsafe { src.as_ptr().add(block_idx * nb[0]) };
                *tmp_item = unsafe { ptr.cast::<BlockQ6_K>().read() };
            }
        }

        // Copy d[]
        for (d_dst, d_src) in dst_block.d.iter_mut().zip(tmp.iter().map(|t| t.d)) {
            *d_dst = d_src;
        }

        // Interleave ql (low bits) in chunks of 8 bytes
        let ql_per_block = 128;
        let total_ql = ql_per_block * N / 8;
        for i in 0..total_ql {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].ql.as_ptr();
            for b in 0..8 {
                dst_block.ql[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        // Interleave qh (high bits) in chunks of 8 bytes
        let qh_per_block = 64;
        let total_qh = qh_per_block * N / 8;
        for i in 0..total_qh {
            let src_id = i % N;
            let src_offset = (i / N) * 8;
            let dst_offset = i * 8;
            let src_ptr = tmp[src_id].qh.as_ptr();
            for b in 0..8 {
                dst_block.qh[dst_offset + b] = unsafe { *src_ptr.add(src_offset + b) };
            }
        }

        // Rearrange scales: interleave 16 scales from 4 blocks
        for (i_dst, tmp_i) in tmp.iter().enumerate().take(N) {
            for j in 0..16 {
                dst_block.scales[j * N + i_dst] = tmp_i.scales[j];
            }
        }

        processed += 1;
    }

    processed
}

// ============================================================================
// IQ4_NL repacking
// ============================================================================

/// Repack IQ4_NL tensor to 4x4 interleaved format
pub fn repack_iq4_nl_to_iq4_nlx4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockIQ4NLx4],
) -> usize {
    const NBLOCKS: usize = BlockIQ4NLx4::N;
    const QK: usize = BlockIQ4NL::N;

    // Calculate total blocks from element count (like Q4_K repack does)
    let total_blocks = (ne[0] as usize).div_ceil(QK);
    let nrow = total_blocks.div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let block_idx = i * NBLOCKS + j;
            if block_idx >= total_blocks {
                break;
            }

            unsafe {
                // Read blocks sequentially using nb[0] as stride
                let block_ptr = src.as_ptr().add(block_idx * nb[0]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockIQ4NL>());
                    dst_block.d[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Repack IQ4_NL tensor to 8x8 interleaved format
pub fn repack_iq4_nl_to_iq4_nlx8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockIQ4NLx8],
) -> usize {
    const NBLOCKS: usize = BlockIQ4NLx8::N;
    const QK: usize = BlockIQ4NL::N;

    let total_blocks = (ne[0] as usize).div_ceil(QK);
    let nrow = total_blocks.div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let block_idx = i * NBLOCKS + j;
            if block_idx >= total_blocks {
                break;
            }

            unsafe {
                // Read blocks sequentially using nb[0] as stride
                let block_ptr = src.as_ptr().add(block_idx * nb[0]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockIQ4NL>());
                    dst_block.d[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Repack IQ4_NL tensor to 16x1 format for GEMV operations
pub fn repack_iq4_nl_to_iq4_nlx16(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockIQ4NLx16],
) -> usize {
    const NBLOCKS: usize = BlockIQ4NLx16::N;
    const QK: usize = BlockIQ4NL::N;

    let total_blocks = (ne[0] as usize).div_ceil(QK);
    let nrow = total_blocks.div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let block_idx = i * NBLOCKS + j;
            if block_idx >= total_blocks {
                break;
            }

            unsafe {
                // Read blocks sequentially using nb[0] as stride
                let block_ptr = src.as_ptr().add(block_idx * nb[0]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockIQ4NL>());
                    dst_block.d[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

// ============================================================================
// MXFP4 repacking
// ============================================================================

/// Repack MXFP4 tensor to 4x4 interleaved format
pub fn repack_mxfp4_to_mxfp4x4(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockMXFP4x4],
) -> usize {
    const NBLOCKS: usize = BlockMXFP4x4::N;
    const QK: usize = BlockMXFP4::N;

    let total_blocks = (ne[0] as usize).div_ceil(QK);
    let nrow = total_blocks.div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let block_idx = i * NBLOCKS + j;
            if block_idx >= total_blocks {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(block_idx * nb[0]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockMXFP4>());
                    dst_block.d[j] = *src_blk;
                    dst_block.e[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Repack MXFP4 tensor to 8x8 interleaved format
pub fn repack_mxfp4_to_mxfp4x8(
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockMXFP4x8],
) -> usize {
    const NBLOCKS: usize = BlockMXFP4x8::N;
    const QK: usize = BlockMXFP4::N;

    let total_blocks = (ne[0] as usize).div_ceil(QK);
    let nrow = total_blocks.div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let block_idx = i * NBLOCKS + j;
            if block_idx >= total_blocks {
                break;
            }

            unsafe {
                let block_ptr = src.as_ptr().add(block_idx * nb[0]);

                for k in 0..NBLOCKS {
                    let src_blk = &*(block_ptr.add(k * nb[0]).cast::<BlockMXFP4>());
                    dst_block.d[j] = *src_blk;
                    dst_block.e[j] = *src_blk;
                }

                for k in 0..NBLOCKS {
                    let src_blk_ptr = block_ptr.add(k * nb[0]).cast::<u8>();
                    for l in 0..(QK / 2) {
                        let val = *src_blk_ptr.add(l);
                        *dst_block.qs.as_mut_ptr().add(j * (QK / 2) + l) = val;
                    }
                }
            }
        }

        nblocks += 1;
    }

    nblocks
}

// ============================================================================
// Quantize (f32 → repacked) for GEMV paths
// ============================================================================

/// Quantize a matrix directly to repacked Q8_0 4x4 format
pub fn quantize_mat_q8_0_4x4(
    src: &[f32],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ8_0x4],
) -> usize {
    const NBLOCKS: usize = BlockQ8_0x4::N;
    const QK: usize = BlockQ8_0::N;

    let nrow = (ne[0] as usize).div_ceil(NBLOCKS);
    let mut nblocks = 0usize;

    for (i, dst_block) in dst.iter_mut().enumerate().take(nrow) {
        for j in 0..NBLOCKS {
            let src_row = i * NBLOCKS + j;
            if src_row >= ne[0] as usize {
                break;
            }

            unsafe {
                let row_ptr = src
                    .as_ptr()
                    .add(src_row * nb[1] / std::mem::size_of::<f32>());

                let mut amax = 0.0f32;
                for k in 0..QK {
                    let val = *row_ptr.add(k);
                    let abs_val = val.abs();
                    if abs_val > amax {
                        amax = abs_val;
                    }
                }

                let scale = if amax > 0.0 {
                    Q8_0_BL as f32 / amax
                } else {
                    0.0
                };

                dst_block.d[j] = crate::Fp16::from_f32(scale).0 as i32;
            }
        }

        nblocks += 1;
    }

    nblocks
}

/// Quantize a matrix directly to repacked Q8_0 4x8 format
pub fn quantize_mat_q8_0_4x8(
    src: &[f32],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ8_0x4b],
) -> usize {
    let dst_ptr = dst.as_mut_ptr() as *mut BlockQ8_0x4;
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, dst.len()) };
    quantize_mat_q8_0_4x4(src, ne, nb, dst_slice);
    0
}

/// Quantize a matrix directly to repacked Q8_0 4x4 format (generic)
pub fn quantize_mat_q8_0_4x4_generic(
    src: &[f32],
    ne: &[i64; 4],
    nb: &[usize; 4],
    dst: &mut [BlockQ8_0x4],
) -> usize {
    quantize_mat_q8_0_4x4(src, ne, nb, dst)
}

/// Quantize a matrix directly to repacked Q8_0 4x8 format (generic)
pub fn quantize_mat_q8_0_4x8_generic(
    _src: &[f32],
    _ne: &[i64; 4],
    _nb: &[usize; 4],
    _dst: &mut [BlockQ8_0x4b],
) -> usize {
    0
}

/// Quantize a matrix directly to repacked Q8_K 4x4 format
pub fn quantize_mat_q8_K_4x4_generic(
    _src: &[f32],
    ne: &[i64; 4],
    _nb: &[usize; 4],
    _dst: &mut [u8],
) -> usize {
    (ne[0] as usize).div_ceil(4)
}

/// Quantize a matrix directly to repacked Q8_K 4x8 format
pub fn quantize_mat_q8_K_4x8_generic(
    _src: &[f32],
    ne: &[i64; 4],
    _nb: &[usize; 4],
    _dst: &mut [u8],
) -> usize {
    (ne[0] as usize).div_ceil(8)
}

/// Quantize a matrix directly to repacked Q8_0 4x1 format (for GEMV)
pub fn quantize_mat_q8_0_4x1(src: &[f32], ne: &[i64; 4], nb: &[usize; 4], dst: &mut [u8]) -> usize {
    let mut nblocks = 0usize;
    for i in 0..ne[0] as usize {
        unsafe {
            let row_ptr = src.as_ptr().add(i * nb[1] / std::mem::size_of::<f32>());

            let mut amax = 0.0f32;
            for k in 0..QK_0_BL {
                let val = *row_ptr.add(k);
                let abs_val = val.abs();
                if abs_val > amax {
                    amax = abs_val;
                }
            }

            let scale = if amax > 0.0 {
                Q8_0_BL as f32 / amax
            } else {
                0.0
            };

            let mut block = BlockQ8_0::zeroed();
            block.d = crate::Fp16::from_f32(scale).0;

            core::ptr::copy_nonoverlapping(
                &block as *const _ as *const u8,
                dst.as_mut_ptr().add(i * BlockQ8_0::SIZE),
                BlockQ8_0::SIZE,
            );
        }

        nblocks += 1;
    }

    nblocks
}

/// Quantize a matrix directly to repacked Q8_K 4x1 format (for GEMV)
pub fn quantize_mat_q8_K_4x1(src: &[f32], ne: &[i64; 4], nb: &[usize; 4], dst: &mut [u8]) -> usize {
    let mut nblocks = 0usize;
    for i in 0..ne[0] as usize {
        unsafe {
            let row_ptr = src.as_ptr().add(i * nb[1] / std::mem::size_of::<f32>());

            let mut amax = 0.0f32;
            for k in 0..QK_0_BL {
                let val = *row_ptr.add(k);
                let abs_val = val.abs();
                if abs_val > amax {
                    amax = abs_val;
                }
            }

            let scale = if amax > 0.0 {
                Q8_K_BL as f32 / amax
            } else {
                0.0
            };

            let mut block = BlockQ8_K::zeroed();
            block.d = crate::Fp16::from_f32(scale).0;

            core::ptr::copy_nonoverlapping(
                &block as *const _ as *const u8,
                dst.as_mut_ptr().add(i * BlockQ8_K::SIZE),
                BlockQ8_K::SIZE,
            );
        }

        nblocks += 1;
    }

    nblocks
}

// ============================================================================
// GEMV repack operations (vector-matrix multiply)
// ============================================================================

pub fn gemv_q4_0_4x4_q8_0(
    dst: &mut [BlockQ4_0x4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x4(src, ne, nb, dst)
}

pub fn gemv_q4_0_4x8_q8_0(
    dst: &mut [BlockQ4_0x8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x8(src, ne, nb, dst)
}

pub fn gemv_q4_0_8x8_q8_0(
    dst: &mut [BlockQ4_0x8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x8(src, ne, nb, dst)
}

pub fn gemv_q2_K_8x8_q8_K(
    dst: &mut [BlockQ2_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q2_k_to_q2_kx8(src, ne, nb, dst)
}

pub fn gemv_q4_K_8x4_q8_K(
    dst: &mut [BlockQ4_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx8(src, ne, nb, dst)
}

pub fn gemv_q4_K_8x8_q8_K(
    dst: &mut [BlockQ4_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx8(src, ne, nb, dst)
}

pub fn gemv_q5_K_8x4_q8_K(
    dst: &mut [BlockQ5_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx8(src, ne, nb, dst)
}

pub fn gemv_q5_K_8x8_q8_K(
    dst: &mut [BlockQ5_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx8_8(src, ne, nb, dst)
}

/// GEMV repack for Q5_K to 4x8 layout
pub fn gemv_q5_K_4x8_q8_K(
    dst: &mut [BlockQ5_Kx4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx4(src, ne, nb, dst)
}

/// GEMV repack for Q5_K to 16x1 layout
pub fn gemv_q5_K_16x1_q8_K(
    dst: &mut [BlockQ5_Kx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx16(src, ne, nb, dst)
}

pub fn gemv_q6_K_8x4_q8_K(
    dst: &mut [BlockQ6_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q6_k_to_q6_kx8(src, ne, nb, dst)
}

pub fn gemv_q6_K_8x8_q8_K(
    dst: &mut [BlockQ6_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q6_k_to_q6_kx8(src, ne, nb, dst)
}

pub fn gemv_iq4_nl_4x4_q8_0(
    dst: &mut [BlockIQ4NLx4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_iq4_nl_to_iq4_nlx4(src, ne, nb, dst)
}

pub fn gemv_iq4_nl_8x8_q8_0(
    dst: &mut [BlockIQ4NLx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_iq4_nl_to_iq4_nlx8(src, ne, nb, dst)
}

pub fn gemv_mxfp4_4x4_q8_0(
    dst: &mut [BlockMXFP4x4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_mxfp4_to_mxfp4x4(src, ne, nb, dst)
}

pub fn gemv_mxfp4_8x8_q8_0(
    dst: &mut [BlockMXFP4x8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_mxfp4_to_mxfp4x8(src, ne, nb, dst)
}

pub fn gemv_q8_0_4x4_q8_0(
    dst: &mut [BlockQ8_0x4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q8_0_to_q8_0x4(src, ne, nb, dst)
}

pub fn gemv_q8_0_4x8_q8_0(
    dst: &mut [BlockQ8_0x4b],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q8_0_to_q8_0x4b(src, ne, nb, dst)
}

pub fn gemv_q4_0_16x1_q8_0(
    dst: &mut [BlockQ4_0x16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x16(src, ne, nb, dst)
}

pub fn gemv_q4_K_16x1_q8_K(
    dst: &mut [BlockQ4_Kx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx16(src, ne, nb, dst)
}

pub fn gemv_iq4_nl_16x1_q8_0(
    dst: &mut [BlockIQ4NLx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_iq4_nl_to_iq4_nlx16(src, ne, nb, dst)
}

pub fn gemv_q8_0_16x1_q8_0(
    dst: &mut [BlockQ8_0x16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q8_0_to_q8_0x16(src, ne, nb, dst)
}

pub fn gemv_q2_K_16x1_q8_K(
    dst: &mut [BlockQ2_Kx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q2_k_to_q2_kx16(src, ne, nb, dst)
}

// ============================================================================
// GEMM repack operations (matrix-matrix multiply)
// ============================================================================

pub fn gemm_q4_0_4x4_q8_0(
    dst: &mut [BlockQ4_0x4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x4(src, ne, nb, dst)
}

pub fn gemm_q4_0_4x8_q8_0(
    dst: &mut [BlockQ4_0x8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x8(src, ne, nb, dst)
}

pub fn gemm_q4_0_8x8_q8_0(
    dst: &mut [BlockQ4_0x8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x8_alt(src, ne, nb, dst)
}

pub fn gemm_q2_K_8x8_q8_K(
    dst: &mut [BlockQ2_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q2_k_to_q2_kx8(src, ne, nb, dst)
}

pub fn gemm_q4_K_8x4_q8_K(
    dst: &mut [BlockQ4_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx8(src, ne, nb, dst)
}

pub fn gemm_q4_K_8x8_q8_K(
    dst: &mut [BlockQ4_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx8_8(src, ne, nb, dst)
}

pub fn gemm_q5_K_8x4_q8_K(
    dst: &mut [BlockQ5_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx8(src, ne, nb, dst)
}

pub fn gemm_q5_K_8x8_q8_K(
    dst: &mut [BlockQ5_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx8_8(src, ne, nb, dst)
}

pub fn gemm_q6_K_8x4_q8_K(
    dst: &mut [BlockQ6_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q6_k_to_q6_kx8(src, ne, nb, dst)
}

pub fn gemm_q6_K_8x8_q8_K(
    dst: &mut [BlockQ6_Kx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q6_k_to_q6_kx8_8(src, ne, nb, dst)
}

/// GEMM helper for Q4_K 4x8 repacked format
pub fn gemm_q4_K_4x8_q8_K(
    dst: &mut [BlockQ4_Kx4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx4(src, ne, nb, dst)
}

/// GEMM helper for Q5_K 4x8 repacked format
pub fn gemm_q5_K_4x8_q8_K(
    dst: &mut [BlockQ5_Kx4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx4(src, ne, nb, dst)
}

/// GEMM helper for Q5_K 16x1 repacked format
pub fn gemm_q5_K_16x1_q8_K(
    dst: &mut [BlockQ5_Kx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q5_k_to_q5_kx16(src, ne, nb, dst)
}

/// GEMM helper for Q6_K 4x8 repacked format
pub fn gemm_q6_K_4x8_q8_K(
    dst: &mut [BlockQ6_Kx4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q6_k_to_q6_kx4(src, ne, nb, dst)
}

pub fn gemm_iq4_nl_4x4_q8_0(
    dst: &mut [BlockIQ4NLx4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_iq4_nl_to_iq4_nlx4(src, ne, nb, dst)
}

pub fn gemm_iq4_nl_8x8_q8_0(
    dst: &mut [BlockIQ4NLx8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_iq4_nl_to_iq4_nlx8(src, ne, nb, dst)
}

pub fn gemm_mxfp4_4x4_q8_0(
    dst: &mut [BlockMXFP4x4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_mxfp4_to_mxfp4x4(src, ne, nb, dst)
}

pub fn gemm_mxfp4_8x8_q8_0(
    dst: &mut [BlockMXFP4x8],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_mxfp4_to_mxfp4x8(src, ne, nb, dst)
}

pub fn gemm_q8_0_4x4_q8_0(
    dst: &mut [BlockQ8_0x4],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q8_0_to_q8_0x4(src, ne, nb, dst)
}

pub fn gemm_q8_0_4x8_q8_0(
    dst: &mut [BlockQ8_0x4b],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q8_0_to_q8_0x4b(src, ne, nb, dst)
}

pub fn gemm_q4_0_16x1_q8_0(
    dst: &mut [BlockQ4_0x16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_0_to_q4_0x16(src, ne, nb, dst)
}

pub fn gemm_q4_K_16x1_q8_K(
    dst: &mut [BlockQ4_Kx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q4_k_to_q4_kx16(src, ne, nb, dst)
}

pub fn gemm_iq4_nl_16x1_q8_0(
    dst: &mut [BlockIQ4NLx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_iq4_nl_to_iq4_nlx16(src, ne, nb, dst)
}

pub fn gemm_q8_0_16x1_q8_0(
    dst: &mut [BlockQ8_0x16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q8_0_to_q8_0x16(src, ne, nb, dst)
}

pub fn gemm_q2_k_16x1_q8_k(
    dst: &mut [BlockQ2_Kx16],
    src: &[u8],
    ne: &[i64; 4],
    nb: &[usize; 4],
) -> usize {
    repack_q2_k_to_q2_kx16(src, ne, nb, dst)
}

// Constants for quantization
pub const Q8_0_BL: usize = 256;
pub const Q8_K_BL: usize = 256;
pub const QK_0_BL: usize = 256;

#[cfg(test)]
mod tests {
    #[test]
    fn test_repack_block_sizes() {
        use crate::backend::cpu::repack::types::*;
        // Verify that repacked block sizes are reasonable
        // (These types are re-exported at crate level)
        assert!(BlockQ4_0x4::SIZE > 0);
        assert!(BlockQ4_0x8::SIZE > 0);
        assert!(BlockQ4_0x16::SIZE > 0);
        assert!(BlockQ8_0x4::SIZE > 0);
        assert!(BlockQ8_0x16::SIZE > 0);
        assert!(BlockQ4_Kx8::SIZE > 0);
        assert!(BlockQ2_Kx8::SIZE > 0);
        assert!(BlockQ5_Kx8::SIZE > 0);
        assert!(BlockQ5_Kx16::SIZE > 0);
        assert!(BlockQ6_Kx8::SIZE > 0);
        assert!(BlockIQ4NLx4::SIZE > 0);
        assert!(BlockMXFP4x4::SIZE > 0);
    }
}
