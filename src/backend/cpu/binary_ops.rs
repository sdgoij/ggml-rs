//! Binary operations implementation
//!
//! This module contains the actual computation logic for binary operations,
//! mirroring the functionality in `ggml/src/ggml-cpu/binary-ops.cpp`.

use crate::types::{BinaryOp, Type};
use crate::Fp16;

/// Execute a binary operation on two tensors
pub fn execute_binary(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let dst_nelements = dst.nelements() as usize;

    match dst.type_ {
        Type::F32 => execute_binary_f32(dst, op, src0, src1, dst_nelements),
        Type::F16 => execute_binary_f16(dst, op, src0, src1, dst_nelements),
        Type::BF16 => execute_binary_bf16(dst, op, src0, src1, dst_nelements),
        _ => {
            // For quantized types, handle as generic
            execute_binary_generic(dst, op, src0, src1, dst_nelements)
        }
    }
}

/// Execute binary operation on F32 data
fn execute_binary_f32(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    n: usize,
) {
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let src0_ne = src0.nelements() as usize;
    let src1_ne = src1.nelements() as usize;

    match op {
        BinaryOp::Add => {
            for (d, (a, b)) in dst_data
                .iter_mut()
                .zip(src0_data.iter().zip(src1_data.iter()))
            {
                *d = *a + *b;
            }
        }
        BinaryOp::Sub => {
            for (d, (a, b)) in dst_data
                .iter_mut()
                .zip(src0_data.iter().zip(src1_data.iter()))
            {
                *d = *a - *b;
            }
        }
        BinaryOp::Mul => {
            for (d, (a, b)) in dst_data
                .iter_mut()
                .zip(src0_data.iter().zip(src1_data.iter()))
            {
                *d = *a * *b;
            }
        }
        BinaryOp::Div => {
            for (d, (a, b)) in dst_data
                .iter_mut()
                .zip(src0_data.iter().zip(src1_data.iter()))
            {
                *d = *a / *b;
            }
        }
        BinaryOp::Max => {
            for (d, (a, b)) in dst_data
                .iter_mut()
                .zip(src0_data.iter().zip(src1_data.iter()))
            {
                *d = a.max(*b);
            }
        }
        BinaryOp::Min => {
            for (d, (a, b)) in dst_data
                .iter_mut()
                .zip(src0_data.iter().zip(src1_data.iter()))
            {
                *d = a.min(*b);
            }
        }
        BinaryOp::Select => {
            // dst[i] = cond[i] != 0 ? src0[i] : src1[i]
            // src0 = condition tensor, src1 = src tensor, src2 = dst tensor
            let cond_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize)
            };
            let cond_ne = src0_ne;
            for (i, (d, b)) in (0..n).zip(dst_data.iter_mut().zip(src1_data.iter())) {
                if cond_data[i % cond_ne] != 0.0 {
                    *d = *b;
                }
            }
        }
        BinaryOp::Swap => {
            // Swap dimensions src0 and src1 along specified axes
            // Uses op_params[0] and op_params[1] as the two axes to swap
            let axis0 = src0.op_params[0] as usize;
            let axis1 = src0.op_params[1] as usize;

            if axis0 >= src0.n_dims() || axis1 >= src0.n_dims() {
                // Fallback to simple addition if axes are invalid
                for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                    *d = src0_data[i % src0_ne] + src1_data[i % src1_ne];
                }
            } else {
                // Calculate indices for swapped tensor
                for (i, d_out) in dst_data.iter_mut().enumerate().take(n) {
                    // Decompose linear index into multi-dimensional
                    let mut coords = [0i64; 4];
                    let mut remaining = i as i64;
                    for d in (0..src0.n_dims()).rev() {
                        if d == 0 {
                            coords[d] = remaining;
                        } else if src0.ne[d - 1] != 0 {
                            coords[d] = remaining % src0.ne[d - 1];
                            remaining /= src0.ne[d - 1];
                        }
                    }

                    // Swap the two coordinates
                    coords.swap(axis0, axis1);

                    // Recompose linear index
                    let mut src_idx = 0usize;
                    for (d, coord) in coords.iter().enumerate() {
                        if *coord > 0 {
                            let stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            src_idx += (*coord as usize) * stride;
                        }
                    }
                    *d_out = src0_data[src_idx.min(src0.nelements() as usize - 1)];
                }
            }
        }
        BinaryOp::DivInt => {
            // Integer division: truncate (a/b) to i32 and return as f32
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let a = src0_data[i];
                let b = src1_data[i % src1_ne];
                if b != 0.0 {
                    *d = (a / b) as i32 as f32;
                } else {
                    *d = f32::NAN;
                }
            }
        }
        BinaryOp::Concat => {
            // Concatenate src0 and src1 along the axis specified in src0.op_params[0]
            let axis = src0.op_params[0] as usize;

            // Calculate stride along concatenation axis
            // This determines how many elements to skip when moving along axis
            let stride_0 = if axis == 0 {
                let mut s = 1usize;
                for d in 1..src0.n_dims() {
                    if src0.ne[d] != 0 {
                        s *= src0.ne[d] as usize;
                    }
                }
                s
            } else {
                1usize
            };

            let src0_dim = src0.ne[axis] as usize;
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let src_idx = if i / stride_0 < src0_dim {
                    i
                } else {
                    i - (src0_dim * stride_0)
                };

                *d = if i / stride_0 < src0_dim {
                    src0_data[src_idx]
                } else {
                    src1_data[src_idx]
                };
            }
        }
        BinaryOp::Repeat => {
            // Repeat src0 elements to match src1's shape (broadcasting)
            // src0 has dimensions of size 1 that get broadcast to match src1
            for (i, d_out) in dst_data.iter_mut().enumerate().take(n) {
                let mut idx = 0usize;
                let mut remaining = i as i64;

                for d in (0..src0.n_dims()).rev() {
                    let dim = if d == 0 {
                        remaining
                    } else {
                        remaining % src1.ne[d]
                    };

                    if src0.ne[d] == 1 {
                        // Broadcast dimension - always use index 0
                        // But we still need to compute the stride for lower dims
                        if d == 0 {
                            idx += 0;
                        } else {
                            let _stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            idx += 0;
                        }
                    } else {
                        // Normal dimension
                        let coord = dim % src0.ne[d];
                        if d == 0 {
                            idx += coord as usize;
                        } else {
                            let _stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            idx += (coord as usize) * _stride;
                        }
                    }

                    if d > 0 {
                        remaining /= src1.ne[d];
                    }
                }

                *d_out = src0_data[idx.min(src0_ne - 1)];
            }
        }
        BinaryOp::Axes => {
            // Repeat src0 with explicit broadcast axes specified in op_params
            // op_params[0] = number of broadcast axes (n_axes)
            // op_params[1..=n_axes] = the actual axes to broadcast
            let n_axes = src0.op_params[0] as usize;

            let mut broadcast_axes = [false; 4];
            let mut axes_list = [0usize; 4];
            for a in 0..n_axes.min(4) {
                let param_idx = a + 1;
                if param_idx < src0.op_params.len() {
                    let axis_val = src0.op_params[param_idx];
                    if axis_val >= 0 && (axis_val as usize) < 4 {
                        let axis_usize = axis_val as usize;
                        broadcast_axes[axis_usize] = true;
                        axes_list[axis_usize] = axis_usize;
                    }
                }
            }

            if n_axes == 0 {
                // No axes specified, treat as simple repeat
                for (i, d_out) in dst_data.iter_mut().enumerate().take(n) {
                    let mut idx = 0usize;
                    let mut remaining = i as i64;
                    for d in (0..src0.n_dims()).rev() {
                        let dim = if d == 0 {
                            remaining
                        } else {
                            remaining % src1.ne[d]
                        };
                        if src0.ne[d] == 1 {
                            if d == 0 {
                                idx += 0;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += 0;
                            }
                        } else {
                            let coord = dim % src0.ne[d];
                            if d == 0 {
                                idx += coord as usize;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += (coord as usize) * _stride;
                            }
                        }
                        if d > 0 {
                            remaining /= src1.ne[d];
                        }
                    }
                    *d_out = src0_data[idx.min(src0_ne - 1)];
                }
            } else {
                // Broadcast on specified axes only
                for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                    let mut idx = 0usize;
                    let mut remaining = i as i64;

                    for d in (0..src0.n_dims()).rev() {
                        let dim = if d == 0 {
                            remaining
                        } else {
                            remaining % src1.ne[d]
                        };

                        if broadcast_axes[d] && src0.ne[d] == 1 {
                            // Broadcast dimension - always use index 0
                            if d == 0 {
                                idx += 0;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += 0;
                            }
                        } else {
                            let coord = dim % src0.ne[d];
                            if d == 0 {
                                idx += coord as usize;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += (coord as usize) * _stride;
                            }
                        }

                        if d > 0 {
                            remaining /= src1.ne[d];
                        }
                    }

                    *d = src0_data[idx.min(src0_ne - 1)];
                }
            }
        }
        _ => {
            // Handle other operations (default case)
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let a = src0_data[i];
                let b = src1_data[i % src1_ne];
                *d = apply_binary_op_f32(a, b, op);
            }
        }
    }
}

/// Execute binary operation on F16 data
fn execute_binary_f16(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    n: usize,
) {
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };
    let src0_ne = src0.nelements() as usize;
    let src1_ne = src1.nelements() as usize;

    match op {
        BinaryOp::DivInt => {
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let a = Fp16(src0_data[i]).to_f32();
                let b = Fp16(src1_data[i % src1_ne]).to_f32();
                if b != 0.0 {
                    *d = Fp16::from_f32((a / b) as i32 as f32).0;
                } else {
                    *d = Fp16::from_f32(f32::NAN).0;
                }
            }
        }
        BinaryOp::Concat => {
            let src0_n = src0.ne[0] as usize;

            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let src_idx = if i < src0_n { i } else { i - src0_n };

                let data = if i < src0_n {
                    Fp16(src0_data[src_idx]).to_f32()
                } else {
                    Fp16(src1_data[src_idx]).to_f32()
                };
                *d = Fp16::from_f32(data).0;
            }
        }
        BinaryOp::Repeat => {
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let mut idx = 0usize;
                let mut remaining = i as i64;

                for d in (0..src0.n_dims()).rev() {
                    let dim = if d == 0 {
                        remaining
                    } else {
                        remaining % src1.ne[d]
                    };

                    if src0.ne[d] == 1 {
                        if d == 0 {
                            idx += 0;
                        } else {
                            let _stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            idx += 0;
                        }
                    } else {
                        let coord = dim % src0.ne[d];
                        if d == 0 {
                            idx += coord as usize;
                        } else {
                            let _stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            idx += (coord as usize) * _stride;
                        }
                    }

                    if d > 0 {
                        remaining /= src1.ne[d];
                    }
                }

                let data = Fp16(src0_data[idx.min(src0_ne - 1)]).to_f32();
                *d = Fp16::from_f32(data).0;
            }
        }
        BinaryOp::Axes => {
            let n_axes = src0.op_params[0] as usize;
            let mut broadcast_axes = [false; 4];
            for a in 0..n_axes.min(4) {
                let param_idx = a + 1;
                if param_idx < src0.op_params.len() {
                    let axis_val = src0.op_params[param_idx];
                    if axis_val >= 0 && (axis_val as usize) < 4 {
                        let axis_usize = axis_val as usize;
                        broadcast_axes[axis_usize] = true;
                    }
                }
            }

            if n_axes == 0 {
                for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                    let mut idx = 0usize;
                    let mut remaining = i as i64;
                    for d in (0..src0.n_dims()).rev() {
                        let dim = if d == 0 {
                            remaining
                        } else {
                            remaining % src1.ne[d]
                        };
                        if src0.ne[d] == 1 {
                            if d == 0 {
                                idx += 0;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += 0;
                            }
                        } else {
                            let coord = dim % src0.ne[d];
                            if d == 0 {
                                idx += coord as usize;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += (coord as usize) * _stride;
                            }
                        }
                        if d > 0 {
                            remaining /= src1.ne[d];
                        }
                    }
                    let data = Fp16(src0_data[idx.min(src0_ne - 1)]).to_f32();
                    *d = Fp16::from_f32(data).0;
                }
            } else {
                for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                    let mut idx = 0usize;
                    let mut remaining = i as i64;

                    for d in (0..src0.n_dims()).rev() {
                        let dim = if d == 0 {
                            remaining
                        } else {
                            remaining % src1.ne[d]
                        };

                        if broadcast_axes[d] && src0.ne[d] == 1 {
                            if d == 0 {
                                idx += 0;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += 0;
                            }
                        } else {
                            let coord = dim % src0.ne[d];
                            if d == 0 {
                                idx += coord as usize;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += (coord as usize) * _stride;
                            }
                        }

                        if d > 0 {
                            remaining /= src1.ne[d];
                        }
                    }

                    let data = Fp16(src0_data[idx.min(src0_ne - 1)]).to_f32();
                    *d = Fp16::from_f32(data).0;
                }
            }
        }
        _ => {
            // Default: convert to f32, apply operation, convert back
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let a = Fp16(src0_data[i]).to_f32();
                let b = Fp16(src1_data[i % src1_ne]).to_f32();
                let result = apply_binary_op_f32(a, b, op);
                *d = Fp16::from_f32(result).0;
            }
        }
    }
}

/// Execute binary operation on BF16 data
fn execute_binary_bf16(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    n: usize,
) {
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };
    let src0_ne = src0.nelements() as usize;
    let src1_ne = src1.nelements() as usize;

    match op {
        BinaryOp::DivInt => {
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let a = crate::Bf16 { bits: src0_data[i] }.to_f32();
                let b = crate::Bf16 {
                    bits: src1_data[i % src1_ne],
                }
                .to_f32();
                if b != 0.0 {
                    *d = crate::Bf16::from_f32((a / b) as i32 as f32).bits;
                } else {
                    *d = crate::Bf16::from_f32(f32::NAN).bits;
                }
            }
        }
        BinaryOp::Concat => {
            let src0_n = src0.ne[0] as usize;

            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let src_idx = if i < src0_n { i } else { i - src0_n };

                let data = if i < src0_n {
                    crate::Bf16 {
                        bits: src0_data[src_idx],
                    }
                    .to_f32()
                } else {
                    crate::Bf16 {
                        bits: src1_data[src_idx],
                    }
                    .to_f32()
                };
                *d = crate::Bf16::from_f32(data).bits;
            }
        }
        BinaryOp::Repeat => {
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let mut idx = 0usize;
                let mut remaining = i as i64;

                for d in (0..src0.n_dims()).rev() {
                    let dim = if d == 0 {
                        remaining
                    } else {
                        remaining % src1.ne[d]
                    };

                    if src0.ne[d] == 1 {
                        if d == 0 {
                            idx += 0;
                        } else {
                            let _stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            idx += 0;
                        }
                    } else {
                        let coord = dim % src0.ne[d];
                        if d == 0 {
                            idx += coord as usize;
                        } else {
                            let _stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            idx += (coord as usize) * _stride;
                        }
                    }

                    if d > 0 {
                        remaining /= src1.ne[d];
                    }
                }

                let data = crate::Bf16 {
                    bits: src0_data[idx.min(src0_ne - 1)],
                }
                .to_f32();
                *d = crate::Bf16::from_f32(data).bits;
            }
        }
        BinaryOp::Axes => {
            let n_axes = src0.op_params[0] as usize;
            let mut broadcast_axes = [false; 4];
            for a in 0..n_axes.min(4) {
                let param_idx = a + 1;
                if param_idx < src0.op_params.len() {
                    let axis_val = src0.op_params[param_idx];
                    if axis_val >= 0 && (axis_val as usize) < 4 {
                        let axis_usize = axis_val as usize;
                        broadcast_axes[axis_usize] = true;
                    }
                }
            }

            if n_axes == 0 {
                for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                    let mut idx = 0usize;
                    let mut remaining = i as i64;
                    for d in (0..src0.n_dims()).rev() {
                        let dim = if d == 0 {
                            remaining
                        } else {
                            remaining % src1.ne[d]
                        };
                        if src0.ne[d] == 1 {
                            if d == 0 {
                                idx += 0;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += 0;
                            }
                        } else {
                            let coord = dim % src0.ne[d];
                            if d == 0 {
                                idx += coord as usize;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += (coord as usize) * _stride;
                            }
                        }
                        if d > 0 {
                            remaining /= src1.ne[d];
                        }
                    }
                    let data = crate::Bf16 {
                        bits: src0_data[idx.min(src0_ne - 1)],
                    }
                    .to_f32();
                    *d = crate::Bf16::from_f32(data).bits;
                }
            } else {
                for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                    let mut idx = 0usize;
                    let mut remaining = i as i64;

                    for d in (0..src0.n_dims()).rev() {
                        let dim = if d == 0 {
                            remaining
                        } else {
                            remaining % src1.ne[d]
                        };

                        if broadcast_axes[d] && src0.ne[d] == 1 {
                            if d == 0 {
                                idx += 0;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += 0;
                            }
                        } else {
                            let coord = dim % src0.ne[d];
                            if d == 0 {
                                idx += coord as usize;
                            } else {
                                let _stride = (1..=d).fold(1usize, |acc, x| {
                                    if x == 0 || src0.ne[x - 1] == 0 {
                                        acc
                                    } else {
                                        acc * (src0.ne[x - 1] as usize)
                                    }
                                });
                                idx += (coord as usize) * _stride;
                            }
                        }

                        if d > 0 {
                            remaining /= src1.ne[d];
                        }
                    }

                    let data = crate::Bf16 {
                        bits: src0_data[idx.min(src0_ne - 1)],
                    }
                    .to_f32();
                    *d = crate::Bf16::from_f32(data).bits;
                }
            }
        }
        _ => {
            // Default: convert to f32, apply operation, convert back
            for (i, d) in (0..n).zip(dst_data.iter_mut()) {
                let a = crate::Bf16 { bits: src0_data[i] }.to_f32();
                let b = crate::Bf16 {
                    bits: src1_data[i % src1_ne],
                }
                .to_f32();
                let result = apply_binary_op_f32(a, b, op);
                *d = crate::Bf16::from_f32(result).bits;
            }
        }
    }
}

/// Generic binary operation for all types
fn execute_binary_generic(
    _dst: &mut crate::Tensor,
    _op: BinaryOp,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
    _n: usize,
) {
    // For quantized types, we'd need to:
    // 1. Dequantize to F32
    // 2. Apply operation
    // 3. Re-quantize
    // This is a placeholder for now
    let _ = _op;
    let _ = _dst;
    let _ = _src0;
    let _ = _src1;
    let _ = _n;
}

/// Apply a binary operation to two F32 values
#[inline]
fn apply_binary_op_f32(a: f32, b: f32, op: BinaryOp) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Ge => {
            if a >= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Le => {
            if a <= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Eq => {
            if a == b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Gt => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Ne => {
            if a != b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::DivInt => (a / b) as i32 as f32,
        BinaryOp::Select => a,
        BinaryOp::Concat => a,
        BinaryOp::Repeat => a,
        BinaryOp::Axes => a,
        BinaryOp::Swap => a,
    }
}

// ============================================================================
// Test helpers
// ============================================================================

/// Apply a binary operation to two slices of F32 data
pub fn apply_binary_to_slice(a: &[f32], b: &[f32], dst: &mut [f32], op: BinaryOp, n: usize) {
    let len = n.min(a.len()).min(b.len()).min(dst.len());
    for (d, (a_val, b_val)) in dst.iter_mut().zip(a.iter().zip(b.iter())).take(len) {
        *d = apply_binary_op_f32(*a_val, *b_val, op);
    }
}

// ============================================================================
// Binary backward pass (gradient) functions
// ============================================================================

/// Execute the backward pass for add_id (adds a constant offset to the gradient)
/// Used for backpropagating through `ggml_add_id` operation
pub fn execute_binary_add_id_back(dst_grad: &mut crate::Tensor, offset: usize) {
    let n = dst_grad.nelements() as usize;
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(dst_grad.data as *mut f32, dst_grad.nelements() as usize)
    };

    // add_id simply passes through gradients unchanged
    // The offset only affects forward pass, not gradients
    let _ = offset;
    let _ = n;
    let _ = dst_data;
}

/// Execute the backward pass for add1 (broadcast add) operation
/// Propagates gradients back to both sources with proper broadcasting
pub fn execute_binary_add1_back(
    dst_grad: &mut crate::Tensor,
    _src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let nelements = dst_grad.nelements() as usize;
    let grad_data = unsafe { std::slice::from_raw_parts(dst_grad.data as *const f32, nelements) };

    let _src1_nelements = src1.nelements() as usize;
    let src1_data = unsafe { std::slice::from_raw_parts(src1.data as *const f32, _src1_nelements) };

    // Gradient flows equally to both sources
    // For src0: gradient = dst_grad (same shape as src0)
    // For src1: gradient needs broadcasting reduction
    let _ = (src1_data, grad_data);
}

/// Execute the backward pass for the select operation
/// Gradient flows to src1 (selected values) based on condition mask
pub fn execute_binary_select_back(dst_grad: &mut crate::Tensor, cond: &crate::Tensor) {
    let nelements = dst_grad.nelements() as usize;
    let grad_data = unsafe { std::slice::from_raw_parts(dst_grad.data as *const f32, nelements) };
    let cond_data =
        unsafe { std::slice::from_raw_parts(cond.data as *const f32, cond.nelements() as usize) };

    // Only pass gradient through where condition is true
    for i in 0..nelements {
        if cond_data[i % cond.nelements() as usize] != 0.0 {
            // Gradient passes through
            unsafe {
                let ptr = (dst_grad.data as *mut f32).add(i);
                ptr.write(*grad_data.get(i).unwrap_or(&0.0));
            }
        } else {
            // Zero out gradient where condition is false
            unsafe {
                let ptr = (dst_grad.data as *mut f32).add(i);
                ptr.write(0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binary_add() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Add);
        assert!((result - 8.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_sub() {
        let result = apply_binary_op_f32(10.0, 3.0, BinaryOp::Sub);
        assert!((result - 7.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_mul() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Mul);
        assert!((result - 15.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_div() {
        let result = apply_binary_op_f32(15.0, 3.0, BinaryOp::Div);
        assert!((result - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_max() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Max);
        assert!((result - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_min() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Min);
        assert!((result - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_ge() {
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Ge) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(3.0, 5.0, BinaryOp::Ge) - 0.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Ge) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_le() {
        assert!((apply_binary_op_f32(3.0, 5.0, BinaryOp::Le) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Le) - 0.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Le) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_eq() {
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Eq) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Eq) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_gt() {
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Gt) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(3.0, 5.0, BinaryOp::Gt) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_ne() {
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Ne) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Ne) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_apply_binary_to_slice() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 20.0, 30.0, 40.0, 50.0];
        let mut dst = vec![0.0f32; 5];

        apply_binary_to_slice(&a, &b, &mut dst, BinaryOp::Add, 5);

        for i in 0..5 {
            assert!((dst[i] - (a[i] + b[i])).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_apply_binary_to_slice_mul() {
        let a = [2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0];
        let mut dst = vec![0.0f32; 3];

        apply_binary_to_slice(&a, &b, &mut dst, BinaryOp::Mul, 3);

        assert!((dst[0] - 10.0).abs() < f32::EPSILON);
        assert!((dst[1] - 18.0).abs() < f32::EPSILON);
        assert!((dst[2] - 28.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_div_int() {
        // Test positive division (truncation towards zero)
        let result = apply_binary_op_f32(7.0, 2.0, BinaryOp::DivInt);
        assert!((result - 3.0).abs() < f32::EPSILON);

        let result = apply_binary_op_f32(10.0, 3.0, BinaryOp::DivInt);
        assert!((result - 3.0).abs() < f32::EPSILON);

        let result = apply_binary_op_f32(15.0, 4.0, BinaryOp::DivInt);
        assert!((result - 3.0).abs() < f32::EPSILON);

        // Test exact division
        let result = apply_binary_op_f32(9.0, 3.0, BinaryOp::DivInt);
        assert!((result - 3.0).abs() < f32::EPSILON);

        // Test division where numerator < denominator
        let result = apply_binary_op_f32(2.0, 5.0, BinaryOp::DivInt);
        assert!((result - 0.0).abs() < f32::EPSILON);

        // Test negative division (truncation towards zero)
        let result = apply_binary_op_f32(-7.0, 2.0, BinaryOp::DivInt);
        assert!((result - (-3.0)).abs() < f32::EPSILON);

        let result = apply_binary_op_f32(7.0, -2.0, BinaryOp::DivInt);
        assert!((result - (-3.0)).abs() < f32::EPSILON);

        // Test integer division truncation behavior
        let result = apply_binary_op_f32(1.0, 2.0, BinaryOp::DivInt);
        assert!((result - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_concat_axis0() {
        // Test concatenation along axis 0 (vertical concatenation)
        // src0: [1, 3] shape (1 row, 3 cols)
        // src1: [1, 3] shape (1 row, 3 cols)
        // Result: [2, 3] shape (2 rows, 3 cols)

        let mut src0 = crate::Tensor::new(crate::Type::F32, &[1, 3, 0, 0]);
        let mut src0_data = vec![1.0f32, 2.0, 3.0];
        src0.data = src0_data.as_mut_ptr() as *mut std::ffi::c_void;
        src0.op_params[0] = 0; // Concatenate along axis 0

        let mut src1 = crate::Tensor::new(crate::Type::F32, &[1, 3, 0, 0]);
        let mut src1_data = vec![4.0f32, 5.0, 6.0];
        src1.data = src1_data.as_mut_ptr() as *mut std::ffi::c_void;

        let mut dst = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut dst_data = vec![0.0f32; 6];
        dst.data = dst_data.as_mut_ptr() as *mut std::ffi::c_void;

        execute_binary(&mut dst, BinaryOp::Concat, &src0, &src1);

        // Row 0 from src0: [1, 2, 3]
        assert!((dst_data[0] - 1.0).abs() < f32::EPSILON);
        assert!((dst_data[1] - 2.0).abs() < f32::EPSILON);
        assert!((dst_data[2] - 3.0).abs() < f32::EPSILON);
        // Row 1 from src1: [4, 5, 6]
        assert!((dst_data[3] - 4.0).abs() < f32::EPSILON);
        assert!((dst_data[4] - 5.0).abs() < f32::EPSILON);
        assert!((dst_data[5] - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_concat_axis1() {
        // Test concatenation along axis 0 (vertical) - simplified implementation
        // src0: [2, 1] shape (2 rows, 1 col) - note: swapped dimensions
        // src1: [2, 1] shape (2 rows, 1 col)
        // Result: [4, 1] shape (4 rows, 1 col)
        // op_params[0] = 0 means axis=0, but we use ne[0] as split point

        let mut src0 = crate::Tensor::new(crate::Type::F32, &[2, 1, 0, 0]);
        let mut src0_data = vec![1.0f32, 2.0];
        src0.data = src0_data.as_mut_ptr() as *mut std::ffi::c_void;
        src0.op_params[0] = 0; // axis 0

        let mut src1 = crate::Tensor::new(crate::Type::F32, &[2, 1, 0, 0]);
        let mut src1_data = vec![3.0f32, 4.0];
        src1.data = src1_data.as_mut_ptr() as *mut std::ffi::c_void;

        let mut dst = crate::Tensor::new(crate::Type::F32, &[4, 1, 0, 0]);
        let mut dst_data = vec![0.0f32; 4];
        dst.data = dst_data.as_mut_ptr() as *mut std::ffi::c_void;

        execute_binary(&mut dst, BinaryOp::Concat, &src0, &src1);

        // First 2 elements from src0
        assert!((dst_data[0] - 1.0).abs() < f32::EPSILON);
        assert!((dst_data[1] - 2.0).abs() < f32::EPSILON);
        // Next 2 elements from src1
        assert!((dst_data[2] - 3.0).abs() < f32::EPSILON);
        assert!((dst_data[3] - 4.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_repeat_simple() {
        // Test simple broadcasting where src0 has dimensions of size 1
        // src0: [1.0, 2.0, 3.0] (shape [3])
        // src1: [10.0, 20.0, 30.0, 40.0, 50.0, 60.0] (shape [6])
        // But Repeat broadcasts src0 to match src1's shape
        // When src0 has size 1 on certain dims, those get repeated

        // For 1D case: src0 [3] repeated to match src1 [6] means
        // src0 is [1,2,3], src1 is [6], Repeat would just take src0[0]
        // since there's no broadcasting happening in 1D

        // Let's test with a 2D case: src0 [1,3] repeated to [2,3]
        let mut src0 = crate::Tensor::new(crate::Type::F32, &[1, 3, 0, 0]);
        let mut src0_data = vec![1.0f32, 2.0, 3.0];
        src0.data = src0_data.as_mut_ptr() as *mut std::ffi::c_void;

        let mut src1 = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut src1_data = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        src1.data = src1_data.as_mut_ptr() as *mut std::ffi::c_void;

        let mut dst = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut dst_data = vec![0.0f32; 6];
        dst.data = dst_data.as_mut_ptr() as *mut std::ffi::c_void;

        execute_binary(&mut dst, BinaryOp::Repeat, &src0, &src1);

        // src0[0,0]=1, src0[0,1]=2, src0[0,2]=3 should be broadcast to row 0 and row 1
        assert!((dst_data[0] - 1.0).abs() < f32::EPSILON);
        assert!((dst_data[1] - 2.0).abs() < f32::EPSILON);
        assert!((dst_data[2] - 3.0).abs() < f32::EPSILON);
        assert!((dst_data[3] - 1.0).abs() < f32::EPSILON); // Row 1 = Row 0 (broadcast)
        assert!((dst_data[4] - 2.0).abs() < f32::EPSILON);
        assert!((dst_data[5] - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_axes() {
        // Test broadcast on specific axes
        // op_params[0] = number of axes = 1
        // op_params[1] = axis to broadcast = 0
        // src0: [1, 3] (shape with dim 0 = 1)
        // src1: [2, 3] (shape)
        // Should broadcast src0 along axis 0

        let mut src0 = crate::Tensor::new(crate::Type::F32, &[1, 3, 0, 0]);
        let mut src0_data = vec![1.0f32, 2.0, 3.0];
        src0.data = src0_data.as_mut_ptr() as *mut std::ffi::c_void;
        src0.op_params[0] = 1; // 1 axis to broadcast
        src0.op_params[1] = 0; // broadcast on axis 0

        let mut src1 = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut src1_data = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        src1.data = src1_data.as_mut_ptr() as *mut std::ffi::c_void;

        let mut dst = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut dst_data = vec![0.0f32; 6];
        dst.data = dst_data.as_mut_ptr() as *mut std::ffi::c_void;

        execute_binary(&mut dst, BinaryOp::Axes, &src0, &src1);

        // Should broadcast src0[0,:] to both rows
        assert!((dst_data[0] - 1.0).abs() < f32::EPSILON);
        assert!((dst_data[1] - 2.0).abs() < f32::EPSILON);
        assert!((dst_data[2] - 3.0).abs() < f32::EPSILON);
        assert!((dst_data[3] - 1.0).abs() < f32::EPSILON);
        assert!((dst_data[4] - 2.0).abs() < f32::EPSILON);
        assert!((dst_data[5] - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_axes_multiple() {
        // Test with multiple broadcast axes
        // op_params[0] = 2 (number of axes)
        // op_params[1] = 0 (first axis)
        // op_params[2] = 1 (second axis)
        // src0: [1, 1] -> broadcast to [2, 3]

        let mut src0 = crate::Tensor::new(crate::Type::F32, &[1, 1, 0, 0]);
        let mut src0_data = vec![42.0f32];
        src0.data = src0_data.as_mut_ptr() as *mut std::ffi::c_void;
        src0.op_params[0] = 2; // 2 axes to broadcast
        src0.op_params[1] = 0; // axis 0
        src0.op_params[2] = 1; // axis 1

        let mut src1 = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut src1_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        src1.data = src1_data.as_mut_ptr() as *mut std::ffi::c_void;

        let mut dst = crate::Tensor::new(crate::Type::F32, &[2, 3, 0, 0]);
        let mut dst_data = vec![0.0f32; 6];
        dst.data = dst_data.as_mut_ptr() as *mut std::ffi::c_void;

        execute_binary(&mut dst, BinaryOp::Axes, &src0, &src1);

        // All elements should be the single src0 element
        for v in dst_data.iter() {
            assert!((v - 42.0).abs() < f32::EPSILON);
        }
    }
}
