//! Computation graph for forward and backward passes

use crate::tensor::Tensor;
use crate::types::*;
use crate::{DEFAULT_N_THREADS, MAX_SRC};
use std::ptr;

/// Computation graph node
#[derive(Debug)]
pub struct GraphNode {
    /// The tensor for this node
    pub tensor: *mut Tensor,

    /// Previous nodes in the graph (dependencies)
    pub prev: [*mut GraphNode; MAX_SRC],

    /// Next nodes in the graph (dependents)
    pub next: [*mut GraphNode; MAX_SRC],

    /// Number of previous nodes
    pub n_prev: usize,

    /// Number of next nodes
    pub n_next: usize,

    /// Operation parameters
    pub op_params: [i32; super::MAX_OP_PARAMS],

    /// Operation
    pub op: Op,

    /// Gradient tensor
    pub grad: *mut GraphNode,

    /// Custom data for the node
    pub data: *mut std::ffi::c_void,
}

impl GraphNode {
    pub fn new(tensor: *mut Tensor, op: Op) -> Self {
        GraphNode {
            tensor,
            prev: [ptr::null_mut(); MAX_SRC],
            next: [ptr::null_mut(); MAX_SRC],
            n_prev: 0,
            n_next: 0,
            op_params: [0; super::MAX_OP_PARAMS],
            op,
            grad: ptr::null_mut(),
            data: ptr::null_mut(),
        }
    }
}

/// Computation graph (directed acyclic graph)
///
/// Represents the computation to be performed.
/// This mirrors the `struct ggml_cgraph` from the C implementation.
#[derive(Debug)]
pub struct Graph {
    /// Number of nodes in the graph
    pub n_nodes: usize,

    /// Maximum number of nodes
    pub n_nodes_max: usize,

    /// Number of threads to use for computation
    pub n_threads: usize,

    /// Array of graph nodes
    pub nodes: [*mut GraphNode; DEFAULT_GRAPH_SIZE],

    /// Array of grad nodes
    pub grad_nodes: [*mut GraphNode; DEFAULT_GRAPH_SIZE],

    /// Array of opt nodes (for optimization)
    pub opt_nodes: [*mut GraphNode; DEFAULT_GRAPH_SIZE],

    /// Hash map for fast tensor lookup
    pub hash: [[usize; 2]; DEFAULT_GRAPH_SIZE],

    /// Current node index
    pub size: usize,

    /// Whether the graph has been modified
    pub modified: bool,
}

pub const DEFAULT_GRAPH_SIZE: usize = 2048;

impl Graph {
    /// Create a new computation graph
    pub fn new() -> Self {
        Graph {
            n_nodes: 0,
            n_nodes_max: DEFAULT_GRAPH_SIZE,
            n_threads: DEFAULT_N_THREADS,
            nodes: [ptr::null_mut(); DEFAULT_GRAPH_SIZE],
            grad_nodes: [ptr::null_mut(); DEFAULT_GRAPH_SIZE],
            opt_nodes: [ptr::null_mut(); DEFAULT_GRAPH_SIZE],
            hash: [[0; 2]; DEFAULT_GRAPH_SIZE],
            size: 0,
            modified: true,
        }
    }

    /// Add a node to the graph
    pub fn add_node(&mut self, node: *mut GraphNode) -> Result<(), &'static str> {
        if self.n_nodes >= self.n_nodes_max {
            return Err("Graph full");
        }

        self.nodes[self.n_nodes] = node;
        self.n_nodes += 1;
        self.modified = true;
        Ok(())
    }

    /// Get a node by index
    pub fn node(&self, idx: usize) -> Option<&GraphNode> {
        if idx < self.n_nodes && !self.nodes[idx].is_null() {
            unsafe { Some(&*self.nodes[idx]) }
        } else {
            None
        }
    }

    /// Get mutable node reference
    pub fn node_mut(&mut self, idx: usize) -> Option<&mut GraphNode> {
        if idx < self.n_nodes && !self.nodes[idx].is_null() {
            unsafe { Some(&mut *self.nodes[idx]) }
        } else {
            None
        }
    }

    /// Number of nodes
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Whether the graph has been modified
    pub fn is_modified(&self) -> bool {
        self.modified
    }

    /// Mark the graph as unmodified
    pub fn mark_unmodified(&mut self) {
        self.modified = false;
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

/// Graph plan for computation
///
/// Contains the plan for executing the graph computation.
#[derive(Debug)]
pub struct GraphPlan {
    /// Size of the work buffer
    pub work_size: usize,

    /// Work buffer (if allocated)
    pub work_data: *mut u8,

    /// Number of threads
    pub n_threads: usize,

    /// Whether work buffer is owned by the plan
    pub work_owned: bool,
}

impl GraphPlan {
    /// Create a new graph plan
    pub fn new(work_size: usize, work_data: Option<*mut u8>) -> Self {
        GraphPlan {
            work_size,
            work_data: work_data.unwrap_or(ptr::null_mut()),
            n_threads: DEFAULT_N_THREADS,
            work_owned: work_data.is_none(),
        }
    }

    /// Free the work buffer if owned
    pub fn free_work(&mut self) {
        if self.work_owned && !self.work_data.is_null() {
            // In a real implementation, we would free the buffer here
            self.work_data = ptr::null_mut();
            self.work_owned = false;
        }
    }
}

impl Drop for GraphPlan {
    fn drop(&mut self) {
        self.free_work();
    }
}

/// Build forward graph for a single tensor
pub fn build_forward(graph: &mut Graph, tensor: *mut Tensor) -> Result<(), &'static str> {
    // TODO: Implement forward graph building
    graph.add_node(Box::into_raw(Box::new(GraphNode::new(tensor, Op::None))))
}

/// Build forward graph for multiple tensors
pub fn build_forward_expand(graph: &mut Graph, tensor: *mut Tensor) -> Result<(), &'static str> {
    // TODO: Implement forward graph expansion
    graph.add_node(Box::into_raw(Box::new(GraphNode::new(tensor, Op::None))))
}

/// Build forward graph from all inputs to a target tensor
pub fn build_forward_forward(
    graph: &mut Graph,
    targets: &[*mut Tensor],
    target_count: usize,
) -> Result<(), &'static str> {
    for target in targets.iter().take(target_count) {
        build_forward(graph, *target)?;
    }
    Ok(())
}

/// Build forward graph for all tensors up to a target
pub fn build_forward_all(graph: &mut Graph, target: *mut Tensor) -> Result<(), &'static str> {
    build_forward(graph, target)
}

/// Evaluate the computation graph
///
/// Executes all nodes in the graph in topological order.
/// Each node's operation is computed using the CPU backend.
#[allow(dead_code)]
pub fn graph_compute(graph: &mut Graph, n_threads: usize) -> Result<(), crate::Status> {
    let _n_threads = n_threads.max(1);

    // Build execution order (topological sort)
    let order = get_backward_graph_order(graph);

    // Execute each node
    for &node_idx in order.iter() {
        if node_idx >= graph.n_nodes {
            continue;
        }

        let node_ptr = graph.nodes[node_idx];
        if node_ptr.is_null() {
            continue;
        }

        let node = unsafe { &*node_ptr };
        let tensor_ptr = node.tensor;
        if tensor_ptr.is_null() {
            continue;
        }

        let tensor = unsafe { &mut *tensor_ptr };

        // Execute the operation
        execute_node_op(tensor)?;
    }

    graph.modified = false;
    Ok(())
}

/// Execute a single node's operation
#[allow(dead_code)]
fn execute_node_op(tensor: &mut Tensor) -> Result<(), crate::Status> {
    use crate::backend::cpu;
    use crate::types::*;

    let op = tensor.op;

    match op {
        // Unary operations
        Op::Unary => {
            let unary_op = UnaryOp::from_usize(tensor.op_params[0] as usize);
            cpu::execute_unary(tensor, unary_op);
        }

        // Sqrt
        Op::Sqrt => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::sqrt_tensor(&mut *t_ptr);
            }
        }

        // Log
        Op::Log => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::log_tensor(&mut *t_ptr);
            }
        }

        // Sqr
        Op::Sqr => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::sqr_tensor(&mut *t_ptr);
            }
        }

        // Reciprocal
        Op::Recipro => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::reciprocal_tensor(&mut *t_ptr);
            }
        }

        // Sin
        Op::Sin => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::sin_tensor(&mut *t_ptr);
            }
        }

        // Cos
        Op::Cos => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::cos_tensor(&mut *t_ptr);
            }
        }

        // Clamp
        Op::Clamp => {
            let min_val = tensor.op_params[0] as f32;
            let max_val = tensor.op_params[1] as f32;
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::clamp_tensor(&mut *t_ptr, min_val, max_val);
            }
        }

        // LeakyReLU
        Op::LeakyRelu => {
            let alpha = f32::from_bits(tensor.op_params[0] as u32);
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::leaky_relu_tensor(&mut *t_ptr, alpha);
            }
        }

        // Fill
        Op::Fill => {
            let value = tensor.op_params[0] as f32;
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::fill_tensor(&mut *t_ptr, value);
            }
        }

        // Binary operations
        Op::Add => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &mut *(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &src0.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, BinaryOp::Add, src0, src1);
        }
        Op::Sub => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &mut *(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &src0.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, BinaryOp::Sub, src0, src1);
        }
        Op::Mul => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &mut *(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &src0.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, BinaryOp::Mul, src0, src1);
        }
        Op::Div => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &mut *(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &src0.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, BinaryOp::Div, src0, src1);
        }

        // Reduction operations (use raw pointers for in-place operations)
        Op::Sum => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Sum, &*t_ptr);
            }
        }
        Op::Mean => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Mean, &*t_ptr);
            }
        }
        Op::SumRows => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::SumRows, &*t_ptr);
            }
        }
        Op::Cumsum => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Cumsum, &*t_ptr);
            }
        }
        Op::Cummax => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Cummax, &*t_ptr);
            }
        }
        Op::Argmax => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Argmax, &*t_ptr);
            }
        }

        // Normalization operations
        Op::Norm => {
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(&mut *t_ptr, NormalizationOp::Norm, &*t_ptr, eps);
            }
        }
        Op::RMSNorm => {
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(&mut *t_ptr, NormalizationOp::RMSNorm, &*t_ptr, eps);
            }
        }
        Op::GroupNorm => {
            let eps = f32::from_bits(tensor.op_params[1] as u32);
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(&mut *t_ptr, NormalizationOp::GroupNorm, &*t_ptr, eps);
            }
        }
        Op::L2Norm => {
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(&mut *t_ptr, NormalizationOp::L2Norm, &*t_ptr, eps);
            }
        }

        // Softmax
        Op::Softmax => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Softmax, &*t_ptr);
            }
        }

        // Scale
        Op::Scale => {
            let scale_val = f32::from_bits(tensor.op_params[0] as u32);
            cpu::tensor_ops::scale_tensor(tensor, scale_val);
        }

        // Set
        Op::Set => {
            let value = f32::from_bits(tensor.op_params[0] as u32);
            cpu::tensor_ops::set_tensor(tensor, value);
        }

        // Reshape - just update dimensions, data stays the same
        Op::Reshape | Op::View | Op::Permute | Op::Transpose => {
            // For reshape/view/permute/transpose, the data layout is handled by the tensor's stride info
            // No actual computation needed at this stage
        }

        // Contiguous - need to copy data
        Op::Cont => {
            if !tensor.is_contiguous() {
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::tensor_ops::dup_tensor(&mut *t_ptr, &*t_ptr);
                }
            }
        }

        // GLU operations
        Op::GLU => {
            let glu_op = crate::types::GLUOp::from_usize(tensor.op_params[0] as usize);
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src_ref = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let mut result = Tensor::new(src_ref.type_, &src_ref.ne);
            result.data = tensor.data;
            cpu::execute_glu(&mut result, glu_op, src_ref);
        }

        // Cross-entropy loss
        Op::CrossEntropyLoss => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &mut *(tensor.src[1] as *mut Tensor) };
            cpu::execute_cross_entropy_loss(tensor, src0, src1);
        }

        // Cross-entropy loss backward
        Op::CrossEntropyLossBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() || tensor.src[2].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &mut *(tensor.src[1] as *mut Tensor) };
            let src2 = unsafe { &mut *(tensor.src[2] as *mut Tensor) };
            cpu::execute_cross_entropy_loss_back(tensor, src0, src1, src2);
        }

        // AdamW optimizer step
        // src[0]: weight tensor
        // src[1]: gradient tensor
        // src[2]: first moment (m) tensor
        // src[3]: second moment (v) tensor
        // src[4]: parameters tensor [alpha, beta1, beta2, eps, wd, beta1h, beta2h]
        Op::OptStepAdamW => {
            if tensor.src[0].is_null()
                || tensor.src[1].is_null()
                || tensor.src[2].is_null()
                || tensor.src[3].is_null()
                || tensor.src[4].is_null()
            {
                return Err(crate::Status::Failed);
            }
            let _param = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let grad = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let grad_m = unsafe { &mut *(tensor.src[2] as *mut Tensor) };
            let grad_v = unsafe { &mut *(tensor.src[3] as *mut Tensor) };
            let params_tensor = unsafe { &*(tensor.src[4] as *mut Tensor) };

            // Read parameters from tensor
            let params_data =
                unsafe { std::slice::from_raw_parts(params_tensor.data as *const f32, 7) };
            let params_array: [f32; 7] = params_data.try_into().unwrap_or([0.0; 7]);

            cpu::execute_opt_step_adamw(tensor, grad, grad_m, grad_v, &params_array);
            let _ = _param;
        }

        // SGD optimizer step
        // src[0]: weight tensor
        // src[1]: gradient tensor
        // src[2]: parameters tensor [alpha, weight_decay]
        Op::OptStepSGD => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() || tensor.src[2].is_null() {
                return Err(crate::Status::Failed);
            }
            let _param = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let grad = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let params_tensor = unsafe { &*(tensor.src[2] as *mut Tensor) };

            // Read parameters from tensor
            let params_data =
                unsafe { std::slice::from_raw_parts(params_tensor.data as *const f32, 2) };
            let params_array: [f32; 2] = params_data.try_into().unwrap_or([0.0; 2]);

            cpu::execute_opt_step_sgd(tensor, grad, &params_array);
            let _ = _param;
        }

        // Matrix multiplication: C = A * B
        // src[0]: matrix A
        // src[1]: matrix B
        Op::MulMat => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            cpu::execute_mul_mat(tensor, src0, src1);
        }

        // Dup - duplicate tensor
        Op::Dup => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::dup_tensor(&mut *t_ptr, src);
            }
        }

        // Add1 - add first source to all elements
        Op::Add1 => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &src0.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, BinaryOp::Add, src0, src1);
        }

        // Acc - accumulate (add src1 to dst)
        Op::Acc => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            cpu::execute_binary(tensor, BinaryOp::Add, src0, src1);
        }

        // AddId - add id to tensor
        Op::AddId => {
            let offset = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::add_id_tensor(&mut *t_ptr, offset as usize);
            }
        }

        // MulAdd - c = a*b + c
        // tensor is c (destination), src0 is a, src1 is b
        Op::MulAdd => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let a = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let b = unsafe { &*(tensor.src[1] as *mut Tensor) };
            // First multiply a*b, store to tensor (which is c)
            let mut result = Tensor::new(a.type_, &a.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, BinaryOp::Mul, a, b);
            // Then add c (already in tensor data) to the result
            // tensor.data now contains a*b, we need to add original c values
            // We need to get the original c data before overwrite
            // Since tensor.data is already overwritten, we do this in-place
            let c_ptr = tensor.data;
            if !c_ptr.is_null() {
                let n = a.nelements() as usize;
                match a.type_ {
                    Type::F32 => {
                        let ab_data =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut f32, n) };
                        let c_data =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut f32, n) };
                        for i in 0..n {
                            c_data[i] += ab_data[i];
                        }
                    }
                    Type::F16 => {
                        let ab_data =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut u16, n) };
                        let c_data =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut u16, n) };
                        for i in 0..n {
                            let ab_val = crate::Fp16(ab_data[i]).to_f32();
                            let c_val = crate::Fp16(c_data[i]).to_f32();
                            c_data[i] = crate::Fp16::from_f32(ab_val + c_val).0;
                        }
                    }
                    Type::BF16 => {
                        let ab_data =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut u16, n) };
                        let c_data =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut u16, n) };
                        for i in 0..n {
                            let ab_val = crate::Bf16 { bits: ab_data[i] }.to_f32();
                            let c_val = crate::Bf16 { bits: c_data[i] }.to_f32();
                            c_data[i] = crate::Bf16::from_f32(ab_val + c_val).bits;
                        }
                    }
                    _ => {}
                }
            }
        }

        // Cpy - copy tensor
        Op::Cpy => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::copy_tensor(&mut *t_ptr, src);
            }
        }

        // CountEqual - count equal elements between two tensors
        // CountEqual - count equal elements between two tensors
        Op::CountEqual => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::count_equal(&mut *t_ptr, src0, src1);
            }
        }

        // Repeat
        Op::Repeat => {
            let n_times = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::repeat_tensor(&mut *t_ptr, src, n_times as usize);
            }
        }

        // Concat
        Op::Concat => {
            let axis = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::concat_tensor(&mut *t_ptr, axis as usize);
            }
        }

        // Roll
        Op::Roll => {
            let shift = tensor.op_params[0];
            let axis = tensor.op_params[1];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::roll_tensor(&mut *t_ptr, shift as i64, axis as usize);
            }
        }

        // Arange
        Op::Arange => {
            let start = tensor.op_params[0];
            let end = tensor.op_params[1];
            let step = tensor.op_params[2];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::arange_tensor(&mut *t_ptr, start, end, step);
            }
        }

        // Upscale
        Op::Upscale => {
            let scale_factor = tensor.op_params[0] as u32;
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::upscale_tensor(&mut *t_ptr, src, scale_factor);
            }
        }

        // Interpolate
        Op::Interpolate => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::interpolate_tensor(&mut *t_ptr, src);
            }
        }

        // Pad
        Op::Pad => {
            let pad_before = tensor.op_params[0];
            let pad_after = tensor.op_params[1];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pad_tensor(&mut *t_ptr, pad_before, pad_after);
            }
        }

        // PadReflect1D
        Op::PadReflect1D => {
            let pad_size = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pad_reflect_1d(&mut *t_ptr, pad_size);
            }
        }

        // TopK
        Op::TopK => {
            let k = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::top_k_tensor(&mut *t_ptr, k as usize);
            }
        }

        // Argsort
        Op::Argsort => {
            let descending = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::argsort_tensor(&mut *t_ptr, descending != 0);
            }
        }

        // Pool operations
        Op::Pool1D => {
            let pool_type = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pool_1d(&mut *t_ptr, src, pool_type);
            }
        }

        Op::Pool2D => {
            let pool_type = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pool_2d(&mut *t_ptr, src, pool_type);
            }
        }

        // SinCos
        Op::SinCos => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::sincos_tensor(&mut *t_ptr);
            }
        }

        // GetRows
        Op::GetRows => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &tensor.ne);
            result.data = tensor.data;
            cpu::tensor_ops::get_rows(&mut result, src0, src1);
        }

        // SetRows
        Op::SetRows => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &mut *(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            cpu::tensor_ops::set_rows(src0, src1);
        }

        // Diag
        Op::Diag => {
            let offset = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::diag_tensor(&mut *t_ptr, offset);
            }
        }

        // DiagMaskInf - diagonal mask for attention
        Op::DiagMaskInf => {
            let n_past = tensor.op_params[0];
            let _value = f32::from_bits(tensor.op_params[1] as u32);
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::diag_mask_inf(&mut *t_ptr, src, n_past);
            }
        }

        // DiagMaskZero
        Op::DiagMaskZero => {
            let n_past = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::diag_mask_zero(&mut *t_ptr, src, n_past);
            }
        }

        // Conv operations
        Op::Conv2D => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let kernel = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let stride_x = tensor.op_params[0];
            let stride_y = tensor.op_params[1];
            let pad_x = tensor.op_params[2];
            let pad_y = tensor.op_params[3];
            let dilation_x = tensor.op_params[4];
            let dilation_y = tensor.op_params[5];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_conv(
                    &mut *t_ptr,
                    kernel,
                    src,
                    crate::backend::cpu::conv::Conv2DParams {
                        stride_x,
                        stride_y,
                        pad_x,
                        pad_y,
                        dilation_x,
                        dilation_y,
                    },
                    crate::backend::cpu::conv::ConvType::Conv2D,
                    0,
                    1,
                );
            }
        }

        Op::Conv3D => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let kernel = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let stride_x = tensor.op_params[0];
            let stride_y = tensor.op_params[1];
            let pad_x = tensor.op_params[2];
            let pad_y = tensor.op_params[3];
            let dilation_x = tensor.op_params[4];
            let dilation_y = tensor.op_params[5];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_conv(
                    &mut *t_ptr,
                    kernel,
                    src,
                    crate::backend::cpu::conv::Conv2DParams {
                        stride_x,
                        stride_y,
                        pad_x,
                        pad_y,
                        dilation_x,
                        dilation_y,
                    },
                    crate::backend::cpu::conv::ConvType::Conv2D, // Reuse Conv2D for Conv3D
                    0,
                    1,
                );
            }
        }

        Op::Conv2DDW => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let kernel = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_conv(
                    &mut *t_ptr,
                    kernel,
                    src,
                    crate::backend::cpu::conv::Conv2DParams::default(),
                    crate::backend::cpu::conv::ConvType::Conv2DDW,
                    0,
                    1,
                );
            }
        }

        Op::ConvTranspose1D => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let kernel = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let stride = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_conv_transpose(
                    &mut *t_ptr,
                    kernel,
                    src,
                    stride,
                    crate::backend::cpu::conv::ConvTransposeType::Transpose1D,
                    0,
                    1,
                );
            }
        }

        Op::ConvTranspose2D => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let kernel = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let stride = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_conv_transpose(
                    &mut *t_ptr,
                    kernel,
                    src,
                    stride,
                    crate::backend::cpu::conv::ConvTransposeType::Transpose2D,
                    0,
                    1,
                );
            }
        }

        // Flash Attention
        Op::FlashAttnExt => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() || tensor.src[2].is_null() {
                return Err(crate::Status::Failed);
            }
            let q = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let k = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let v = unsafe { &*(tensor.src[2] as *mut Tensor) };
            let scale = f32::from_bits(tensor.op_params[0] as u32);
            let max_bias = f32::from_bits(tensor.op_params[1] as u32);
            let logit_softcap = f32::from_bits(tensor.op_params[2] as u32);
            let use_tiled = tensor.op_params[3] != 0;
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_flash_attn(
                    q,
                    k,
                    v,
                    &mut *t_ptr,
                    scale,
                    max_bias,
                    logit_softcap,
                    use_tiled,
                    0,
                    1,
                );
            }
        }

        // FlashAttnBack - Flash Attention backward
        Op::FlashAttnBack => {
            if tensor.src.len() < 4 {
                return Err(crate::Status::Failed);
            }
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let q = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let k = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let v = unsafe { &*(tensor.src[2] as *mut Tensor) };
            let ddst = unsafe { &*(tensor.src[3] as *mut Tensor) };

            let p = if tensor.src.len() > 4 && !tensor.src[4].is_null() {
                Some(unsafe { &*(tensor.src[4] as *mut Tensor) })
            } else {
                None
            };
            let l = if tensor.src.len() > 5 && !tensor.src[5].is_null() {
                Some(unsafe { &*(tensor.src[5] as *mut Tensor) })
            } else {
                None
            };

            let scale = f32::from_bits(tensor.op_params[0] as u32);
            let max_bias = f32::from_bits(tensor.op_params[1] as u32);
            let logit_softcap = f32::from_bits(tensor.op_params[2] as u32);

            let t_ptr = tensor as *mut Tensor;
            unsafe {
                if let Some(p_tensor) = p {
                    if let Some(l_tensor) = l {
                        cpu::execute_flash_attn_back(
                            q,
                            k,
                            v,
                            ddst,
                            p_tensor,
                            l_tensor,
                            &mut *t_ptr,
                            scale,
                            max_bias,
                            logit_softcap,
                            0,
                            1,
                        );
                    } else {
                        // Use zero tensor for l if not provided
                        let l_zero = Tensor::new(crate::types::Type::F32, &[1, 0, 0, 0]);
                        cpu::execute_flash_attn_back(
                            q,
                            k,
                            v,
                            ddst,
                            p_tensor,
                            &l_zero,
                            &mut *t_ptr,
                            scale,
                            max_bias,
                            logit_softcap,
                            0,
                            1,
                        );
                    }
                } else {
                    let p_zero = Tensor::new(crate::types::Type::F32, &[1, 0, 0, 0]);
                    let l_zero = Tensor::new(crate::types::Type::F32, &[1, 0, 0, 0]);
                    cpu::execute_flash_attn_back(
                        q,
                        k,
                        v,
                        ddst,
                        &p_zero,
                        &l_zero,
                        &mut *t_ptr,
                        scale,
                        max_bias,
                        logit_softcap,
                        0,
                        1,
                    );
                }
            }
        }

        // MulMatId
        Op::MulMatId => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            cpu::execute_mul_mat(tensor, src0, src1);
        }

        // OutProd - outer product
        Op::OutProd => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &tensor.ne);
            result.data = tensor.data;
            cpu::tensor_ops::outer_product(&mut result, src0, src1);
        }

        // RepeatBack - reverse repeat
        Op::RepeatBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::repeat_back_tensor(&mut *t_ptr, src);
            }
        }

        // SiluBack - SiLU backward
        Op::SiluBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::silu_back(&mut *t_ptr, src);
            }
        }

        // RMSNormBack - RMSNorm backward
        Op::RMSNormBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(
                    &mut *t_ptr,
                    crate::types::NormalizationOp::RMSNormBack,
                    src,
                    eps,
                );
            }
        }

        // SoftmaxBack - Softmax backward
        Op::SoftmaxBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, crate::types::ReductionOp::SoftmaxBack, src);
            }
        }

        // GetRowsBack - Get rows backward
        Op::GetRowsBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::get_rows_back(&mut *t_ptr, src0, src1);
            }
        }

        // RoPE - RoPE forward (Rotary Positional Embedding)
        Op::RoPE => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let n_dims = tensor.op_params[0] as i32;
            let mode = tensor.op_params[1];
            let n_ctx_orig = tensor.op_params[2];
            let freq_base = f32::from_bits(tensor.op_params[3] as u32);
            let freq_scale = f32::from_bits(tensor.op_params[4] as u32);
            let ext_factor = f32::from_bits(tensor.op_params[5] as u32);
            let attn_factor = f32::from_bits(tensor.op_params[6] as u32);
            let beta_fast = f32::from_bits(tensor.op_params[7] as u32);
            let beta_slow = f32::from_bits(tensor.op_params[8] as u32);

            let mut sections = [0i32; 4];
            sections[0] = tensor.op_params[9];
            sections[1] = tensor.op_params[10];
            sections[2] = tensor.op_params[11];
            sections[3] = tensor.op_params[12];

            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_rope(
                    &mut *t_ptr,
                    src0,
                    src1,
                    None,
                    n_dims,
                    mode,
                    n_ctx_orig,
                    freq_base,
                    freq_scale,
                    ext_factor,
                    attn_factor,
                    beta_fast,
                    beta_slow,
                    &sections,
                );
            }
        }

        // RoPEBack - RoPE backward
        Op::RoPEBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let n_dims = tensor.op_params[0] as i32;
            let mode = tensor.op_params[1];
            let n_ctx_orig = tensor.op_params[2];
            let freq_base = f32::from_bits(tensor.op_params[3] as u32);
            let freq_scale = f32::from_bits(tensor.op_params[4] as u32);
            let ext_factor = f32::from_bits(tensor.op_params[5] as u32);
            let attn_factor = f32::from_bits(tensor.op_params[6] as u32);
            let beta_fast = f32::from_bits(tensor.op_params[7] as u32);
            let beta_slow = f32::from_bits(tensor.op_params[8] as u32);

            let mut sections = [0i32; 4];
            sections[0] = tensor.op_params[9];
            sections[1] = tensor.op_params[10];
            sections[2] = tensor.op_params[11];
            sections[3] = tensor.op_params[12];

            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_rope(
                    &mut *t_ptr,
                    src0,
                    src1,
                    None,
                    n_dims,
                    mode,
                    n_ctx_orig,
                    freq_base,
                    freq_scale,
                    ext_factor,
                    attn_factor,
                    beta_fast,
                    beta_slow,
                    &sections,
                );
            }
        }

        // Tri - triangular operations
        Op::Tri => {
            let tri_type = tensor.op_params[0] as usize;
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::tri_tensor(&mut *t_ptr, tri_type);
            }
        }

        // TimestepEmbedding
        Op::TimestepEmbedding => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::timestep_embedding(&mut *t_ptr, src0, src1);
            }
        }

        // SSMConv - SSM convolution
        Op::SSMConv => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::ssm_conv(&mut *t_ptr, src0, src1);
            }
        }

        // SSMScan - SSM scan
        Op::SSMScan => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::ssm_scan(&mut *t_ptr, src);
            }
        }

        // WinPart - Window partition
        Op::WinPart => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::win_part(&mut *t_ptr, src);
            }
        }

        // WinUnpart - Window unpartition
        Op::WinUnpart => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::win_unpart(&mut *t_ptr, src);
            }
        }

        // GetRelPos - Get relative position
        Op::GetRelPos => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::get_rel_pos(&mut *t_ptr, src);
            }
        }

        // AddRelPos - Add relative position
        Op::AddRelPos => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let mut result = Tensor::new(src0.type_, &src0.ne);
            result.data = tensor.data;
            cpu::execute_binary(&mut result, crate::types::BinaryOp::Add, src0, src1);
        }

        // RWKWWKV6 - RWKV WKV6
        Op::RWKWWKV6 => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::rwwk_wkv6(&mut *t_ptr, src);
            }
        }

        // GatedLinearAttn - Gated linear attention
        Op::GatedLinearAttn => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::gated_linear_attn(&mut *t_ptr, src);
            }
        }

        // RWKWWKV7 - RWKV WKV7
        Op::RWKWWKV7 => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::rwwk_wkv7(&mut *t_ptr, src);
            }
        }

        // SolveTri - Solve triangular
        Op::SolveTri => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::solve_tri(&mut *t_ptr, src0, src1);
            }
        }

        // GatedDeltaNet
        Op::GatedDeltaNet => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::gated_delta_net(&mut *t_ptr, src);
            }
        }

        // Pool2DBack - Pool 2D backward
        Op::Pool2DBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pool_2d_back(&mut *t_ptr, src0, src1);
            }
        }

        // Im2Col - Image to column
        Op::Im2Col => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::im2col(&mut *t_ptr, src);
            }
        }

        // Im2ColBack - Image to column backward
        Op::Im2ColBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let stride = tensor.op_params[0];
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::im2col_back(&mut *t_ptr, src0, stride);
            }
        }

        // Im2Col3D - Image to column 3D
        Op::Im2Col3D => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::im2col_3d(&mut *t_ptr, src);
            }
        }

        // MapCustom1/2/3 - Custom map operations
        Op::MapCustom1 => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::map_custom(&mut *t_ptr, src, 1);
            }
        }
        Op::MapCustom2 => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::map_custom2(&mut *t_ptr, src0, src1);
            }
        }
        Op::MapCustom3 => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() || tensor.src[2].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let src2 = unsafe { &*(tensor.src[2] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::map_custom3(&mut *t_ptr, src0, src1, src2);
            }
        }

        // Custom - Custom operation
        Op::Custom => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::map_custom(&mut *t_ptr, src, 0);
            }
        }

        // Other ops are stubs
        _ => {}
    }

    Ok(())
}

/// Free the graph plan
pub fn graph_plan_free(_plan: &mut GraphPlan) {
    _plan.free_work();
}

/// Get the number of work buffers needed
pub fn graph_plan_work_size(_graph: &Graph) -> usize {
    // TODO: Calculate work buffer size
    0
}

/// Create graph plan
pub fn graph_plan(_graph: &Graph, _n_threads: usize) -> GraphPlan {
    GraphPlan::new(0, None)
}

/// Get first tensor from context (already exists as get_first_tensor, expose as function)
pub fn get_first_tensor_fn(ctx: &crate::context::Context) -> *const Tensor {
    ctx.get_first_tensor()
}

/// Get next tensor from context (already exists as get_next_tensor, expose as function)
pub fn get_next_tensor_fn(ctx: &crate::context::Context, tensor: *const Tensor) -> *const Tensor {
    ctx.get_next_tensor(tensor)
}

/// Get tensor by name from context
pub fn get_tensor_by_name(ctx: &crate::context::Context, name: &str) -> *const Tensor {
    ctx.get_tensor(name)
}

/// Check if tensor is scalar
pub fn is_scalar(tensor: &Tensor) -> bool {
    tensor.is_scalar()
}

/// Check if tensor is empty
pub fn is_empty(tensor: &Tensor) -> bool {
    tensor.is_empty()
}

/// Check if tensor is vector
pub fn is_vector(tensor: &Tensor) -> bool {
    tensor.is_vector()
}

/// Check if tensor is matrix
pub fn is_matrix(tensor: &Tensor) -> bool {
    tensor.is_matrix()
}

/// Check if tensor is 3D
pub fn is_3d(tensor: &Tensor) -> bool {
    tensor.is_3d()
}

/// Get number of dimensions
pub fn n_dims(tensor: &Tensor) -> i32 {
    tensor.n_dims() as i32
}

/// Get number of elements
pub fn nelements(tensor: &Tensor) -> i64 {
    tensor.nelements()
}

/// Get number of rows
pub fn nrows(tensor: &Tensor) -> i64 {
    tensor.nrows()
}

/// Get size in bytes
pub fn nbytes(tensor: &Tensor) -> usize {
    tensor.nbytes()
}

/// Get size in bytes padded
pub fn nbytes_pad(tensor: &Tensor) -> usize {
    tensor.nbytes_pad()
}

/// Get block size
#[allow(dead_code)]
pub fn block_size(_type: crate::Type) -> usize {
    _type.block_size()
}

/// Get type size
pub fn type_size(_type: crate::Type) -> usize {
    _type.type_size()
}

/// Get element size
pub fn element_size(tensor: &Tensor) -> usize {
    tensor.type_.type_size()
}

/// Check if tensor type is quantized
pub fn is_quantized(_type: crate::Type) -> bool {
    _type.is_quantized()
}

/// Check if tensors have the same shape
pub fn are_same_shape(t0: &Tensor, t1: &Tensor) -> bool {
    Tensor::are_same_shape(t0, t1)
}

/// Check if tensors have the same stride
pub fn are_same_stride(t0: &Tensor, t1: &Tensor) -> bool {
    Tensor::are_same_stride(t0, t1)
}

/// Check if tensor can be repeated
pub fn can_repeat(t0: &Tensor, t1: &Tensor) -> bool {
    // Check if t0 can be repeated to match t1's shape
    t0.n_dims() <= t1.n_dims() && (0..t0.n_dims()).all(|i| t0.ne[i] == 1 || t0.ne[i] == t1.ne[i])
}

/// Create a new graph from a context
pub fn new_graph(_ctx: &crate::context::Context) -> Graph {
    Graph::new()
}

// ============================================================================
// Backpropagation support
// ============================================================================

/// Get the reverse topological order of nodes
///
/// This is used to determine the order in which gradients are computed
/// during backpropagation.
pub fn get_backward_graph_order(graph: &Graph) -> Vec<usize> {
    // Simply return nodes in reverse order for now
    // In a full implementation, we would do a proper topological sort
    let mut order: Vec<usize> = (0..graph.n_nodes).collect();
    order.reverse();
    order
}

/// Build backward graph for a single tensor
///
/// This creates the backward graph needed for computing gradients.
pub fn build_backward(
    graph: &mut Graph,
    tensor: *mut Tensor,
) -> Result<*mut GraphNode, &'static str> {
    // Create a backward node for this tensor
    let backward_op = match unsafe { &*tensor }.op {
        Op::Add => Op::Add1,
        Op::Sub => Op::Sub,
        Op::Mul => Op::Mul,
        Op::Div => Op::Div,
        Op::Sum => Op::None,
        Op::Mean => Op::None,
        Op::Norm => Op::Norm,
        Op::RMSNorm => Op::RMSNorm,
        Op::Scale => Op::Scale,
        Op::Softmax => Op::SoftmaxBack,
        Op::RoPE => Op::RoPEBack,
        Op::Unary => {
            // Determine backward based on unary op type
            let unary_op = unsafe { &*tensor }.op_params[0];
            match UnaryOp::from_usize(unary_op as usize) {
                UnaryOp::ReLU => Op::Unary,
                UnaryOp::Sigmoid => Op::Unary,
                UnaryOp::Tanh => Op::Unary,
                _ => Op::Unary,
            }
        }
        _ => Op::None,
    };

    let node = GraphNode::new(tensor, backward_op);
    let node_ptr = Box::into_raw(Box::new(node));

    graph.add_node(node_ptr)?;
    Ok(node_ptr)
}

/// Build backward graph for all tensors up to a target
pub fn build_backward_all(graph: &mut Graph, tensor: *mut Tensor) -> Result<(), &'static str> {
    build_backward(graph, tensor)?;
    Ok(())
}

/// Zero gradients for all tensors in the graph
pub fn graph_zero_grads(graph: &mut Graph) {
    for i in 0..graph.n_nodes {
        if !graph.nodes[i].is_null() {
            let node = unsafe { &mut *graph.nodes[i] };
            if !node.tensor.is_null() {
                let tensor = unsafe { &mut *node.tensor };
                if !tensor.grad.is_null() {
                    // Zero the gradient
                    unsafe {
                        std::ptr::write_bytes(tensor.grad, 0, std::mem::size_of::<Tensor>());
                    }
                }
            }
        }
    }
}

/// Accumulate gradients from one tensor to another
pub fn graph_acc_grad(dst: &mut Tensor, src: &Tensor) {
    // dst.grad += src.grad
    if !dst.grad.is_null() && !src.grad.is_null() {
        // In a full implementation, this would add gradient values
    }
}

/// Get the gradient of a tensor
pub fn graph_get_grad(tensor: *mut Tensor) -> *mut std::ffi::c_void {
    if tensor.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { &*tensor }.grad
}

/// Set the gradient of a tensor
pub fn graph_set_grad(tensor: *mut Tensor, grad: *mut std::ffi::c_void) {
    if !tensor.is_null() {
        unsafe { &mut *tensor }.grad = grad;
    }
}

/// Create a view tensor for gradients
pub fn graph_view_grad(tensor: *mut Tensor, offset: usize) -> *mut std::ffi::c_void {
    if tensor.is_null() {
        return std::ptr::null_mut();
    }
    let t = unsafe { &*tensor };
    // Create gradient view based on tensor offset
    unsafe { (t.data as *mut u8).add(offset) as *mut std::ffi::c_void }
}

/// Resize backward graph
pub fn graph_resize_backward(graph: &mut Graph, size: usize) -> Result<(), &'static str> {
    if size > DEFAULT_GRAPH_SIZE {
        return Err("Graph too large");
    }
    graph.n_nodes_max = size;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_creation() {
        let graph = Graph::new();
        assert_eq!(graph.n_nodes(), 0);
    }

    #[test]
    fn test_add_node() {
        let mut graph = Graph::new();

        let ne = [10, 0, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);
        let tensor_ptr = Box::into_raw(Box::new(tensor));

        let node = GraphNode::new(tensor_ptr, Op::Add);
        let node_ptr = Box::into_raw(Box::new(node));

        assert!(graph.add_node(node_ptr).is_ok());
        assert_eq!(graph.n_nodes(), 1);

        // Clean up
        unsafe {
            drop(Box::from_raw(node_ptr));
            drop(Box::from_raw(tensor_ptr));
        }
    }

    #[test]
    fn test_get_backward_graph_order() {
        let mut graph = Graph::new();

        // Add some nodes
        for i in 0..5 {
            let ne = [i as i64, 0, 0, 0];
            let tensor = Tensor::new(Type::F32, &ne);
            let tensor_ptr = Box::into_raw(Box::new(tensor));
            let node = GraphNode::new(tensor_ptr, Op::Add);
            let node_ptr = Box::into_raw(Box::new(node));
            graph.add_node(node_ptr).unwrap();
        }

        let order = get_backward_graph_order(&graph);
        assert_eq!(order.len(), 5);
        // Order should be reversed
        assert_eq!(order[0], 4);
        assert_eq!(order[4], 0);
    }

    #[test]
    fn test_graph_zero_grads() {
        let mut graph = Graph::new();

        // Should not panic with empty graph
        graph_zero_grads(&mut graph);
    }

    #[test]
    fn test_graph_resize() {
        let mut graph = Graph::new();

        // Resize to valid size
        assert!(graph_resize_backward(&mut graph, 100).is_ok());

        // Resize to invalid size
        assert!(graph_resize_backward(&mut graph, 9999).is_err());
    }

    #[test]
    fn test_build_backward() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);
        let tensor_ptr = Box::into_raw(Box::new(tensor));

        let result = build_backward(&mut graph, tensor_ptr);
        assert!(result.is_ok());
        assert_eq!(graph.n_nodes(), 1);

        // Clean up
        unsafe {
            drop(Box::from_raw(tensor_ptr));
        }
    }

    #[test]
    fn test_unary_op_from_usize() {
        assert_eq!(UnaryOp::from_usize(0), UnaryOp::Absolute);
        assert_eq!(UnaryOp::from_usize(6), UnaryOp::ReLU);
        assert_eq!(UnaryOp::from_usize(7), UnaryOp::Sigmoid);
        assert_eq!(UnaryOp::from_usize(99), UnaryOp::Absolute); // Default
    }
}
