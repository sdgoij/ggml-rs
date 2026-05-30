//! Computation graph for forward and backward passes

use crate::tensor::Tensor;
use crate::types::*;
use crate::{DEFAULT_N_THREADS, MAX_OP_PARAMS, MAX_SRC, MEM_ALIGN};
use std::alloc::{alloc, dealloc, Layout};
use std::ptr;
use std::sync::{atomic::AtomicBool, Arc};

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

    /// Array of grad nodes (backward pass)
    pub grad_nodes: [*mut GraphNode; DEFAULT_GRAPH_SIZE],

    /// Number of grad nodes
    pub n_grad_nodes: usize,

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
            n_grad_nodes: 0,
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

    /// Clear the graph (reset node count but keep capacity)
    pub fn clear(&mut self) {
        self.n_nodes = 0;
        self.modified = true;
    }

    /// Clear grad nodes (reset grad node count but keep capacity)
    pub fn clear_grad_nodes(&mut self) {
        for i in 0..self.n_grad_nodes {
            if i < self.grad_nodes.len() {
                self.grad_nodes[i] = std::ptr::null_mut();
            }
        }
        self.n_grad_nodes = 0;
        self.modified = true;
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

/// Maximum nodes in a graph plan
pub const MAX_PLAN_NODES: usize = DEFAULT_GRAPH_SIZE;

/// Graph plan for computation
///
/// Contains the pre-computed plan for executing the graph computation,
/// including execution order and work buffer allocation.
/// This avoids recomputing the topological order for repeated executions.
#[derive(Debug)]
pub struct GraphPlan {
    /// Size of the work buffer in bytes
    pub work_size: usize,

    /// Work buffer (if allocated)
    pub work_data: *mut u8,

    /// Number of threads
    pub n_threads: usize,

    /// Whether work buffer is owned by the plan
    pub work_owned: bool,

    /// Number of nodes in the plan
    pub n_nodes: usize,

    /// Execution order (indices into graph.nodes)
    pub order: [usize; MAX_PLAN_NODES],
}

impl GraphPlan {
    /// Create a new graph plan
    pub fn new(work_size: usize, work_data: Option<*mut u8>) -> Self {
        let (w_data, w_owned) = if let Some(data) = work_data {
            (data, false)
        } else {
            // Allocate aligned work buffer
            let aligned_size = work_size.next_multiple_of(MEM_ALIGN);
            let layout = Layout::from_size_align(aligned_size, MEM_ALIGN).unwrap();
            let data = unsafe { alloc(layout) };
            if !data.is_null() {
                // Zero-initialize the buffer
                unsafe {
                    std::ptr::write_bytes(data, 0, aligned_size);
                }
            }
            (data, true)
        };

        GraphPlan {
            work_size,
            work_data: w_data,
            n_threads: DEFAULT_N_THREADS,
            work_owned: w_owned,
            n_nodes: 0,
            order: [0; MAX_PLAN_NODES],
        }
    }

    /// Free the work buffer if owned
    pub fn free_work(&mut self) {
        if self.work_owned && !self.work_data.is_null() {
            let aligned_size = self.work_size.next_multiple_of(MEM_ALIGN);
            let layout = Layout::from_size_align(aligned_size, MEM_ALIGN).unwrap();
            unsafe {
                dealloc(self.work_data, layout);
            }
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

impl GraphPlan {
    /// Get a raw pointer to the work buffer data.
    ///
    /// Returns `None` if the buffer was not allocated or is not owned.
    pub fn work_data_ptr(&self) -> Option<*mut u8> {
        if !self.work_data.is_null() {
            Some(self.work_data)
        } else {
            None
        }
    }

    /// Get the size of the work buffer.
    pub fn work_size(&self) -> usize {
        self.work_size
    }
}

/// Internal helper for building forward graph with cycle detection.
///
/// Uses a three-state model:
/// - Not visited: tensor not yet processed
/// - Visiting: tensor currently being processed (cycle if encountered again)
/// - Visited: tensor fully processed and has a node in the graph
///
/// Returns the node index for the given tensor.
fn build_forward_impl(
    graph: &mut Graph,
    tensor: *mut Tensor,
    visiting: &mut std::collections::HashSet<*mut Tensor>,
    visited: &mut std::collections::HashSet<*mut Tensor>,
) -> Result<usize, crate::Status> {
    // Check for null tensor
    if tensor.is_null() {
        return Err(crate::Status::Failed);
    }

    // Check if tensor was already fully processed (visited)
    if visited.contains(&tensor) {
        // Find existing node for this tensor
        for i in 0..graph.n_nodes {
            if !graph.nodes[i].is_null() {
                let node = unsafe { &*graph.nodes[i] };
                if !node.tensor.is_null() && node.tensor == tensor {
                    return Ok(i);
                }
            }
        }
        return Err(crate::Status::Failed);
    }

    // Check if tensor is currently being processed (cycle detection)
    if visiting.contains(&tensor) {
        // Cycle detected - find existing node or add it
        for i in 0..graph.n_nodes {
            if !graph.nodes[i].is_null() {
                let node = unsafe { &*graph.nodes[i] };
                if !node.tensor.is_null() && node.tensor == tensor {
                    return Ok(i);
                }
            }
        }
        // If no node exists yet, create one to break the cycle
        let op = unsafe { &*tensor }.op;
        let op_params = unsafe { &*tensor }.op_params;
        if graph.n_nodes < graph.n_nodes_max {
            let node = GraphNode {
                tensor,
                prev: [std::ptr::null_mut(); MAX_SRC],
                next: [std::ptr::null_mut(); MAX_SRC],
                n_prev: 0,
                n_next: 0,
                op_params,
                op,
                grad: std::ptr::null_mut(),
                data: std::ptr::null_mut(),
            };
            let node_ptr = Box::into_raw(Box::new(node));
            graph.nodes[graph.n_nodes] = node_ptr;
            graph.n_nodes += 1;
            visiting.insert(tensor);
            visited.insert(tensor);
            return Ok(graph.n_nodes - 1);
        }
        return Err(crate::Status::Failed);
    }

    // Mark as visiting
    visiting.insert(tensor);

    // Read the tensor's operation type and parameters
    let op = unsafe { &*tensor }.op;
    let op_params = unsafe { &*tensor }.op_params;

    // First, recursively build for all source tensors (dependencies)
    let tensor_ref = unsafe { &*tensor };
    for i in 0..MAX_SRC {
        if !tensor_ref.src[i].is_null() {
            let src_tensor = tensor_ref.src[i] as *mut Tensor;
            build_forward_impl(graph, src_tensor, visiting, visited)?;
        }
    }

    // Check if graph has room
    if graph.n_nodes >= graph.n_nodes_max {
        return Err(crate::Status::Failed);
    }

    let node_idx = graph.n_nodes;

    // Count sources and find corresponding nodes
    let tensor_ref = unsafe { &*tensor };
    let mut n_prev = 0usize;
    let mut prev_nodes: [*mut GraphNode; MAX_SRC] = [std::ptr::null_mut(); MAX_SRC];

    for i in 0..MAX_SRC {
        if !tensor_ref.src[i].is_null() {
            let src_tensor = tensor_ref.src[i] as *mut Tensor;
            // Find the node for this source tensor in the graph
            for j in 0..graph.n_nodes {
                if !graph.nodes[j].is_null() {
                    let node = unsafe { &*graph.nodes[j] };
                    if !node.tensor.is_null() && node.tensor == src_tensor {
                        prev_nodes[n_prev] = graph.nodes[j];
                        n_prev += 1;
                        break;
                    }
                }
            }
        }
    }

    // Create the graph node
    let node = GraphNode {
        tensor,
        prev: prev_nodes,
        next: [std::ptr::null_mut(); MAX_SRC],
        n_prev,
        n_next: 0,
        op_params,
        op,
        grad: std::ptr::null_mut(),
        data: std::ptr::null_mut(),
    };

    let node_ptr = Box::into_raw(Box::new(node));
    graph.nodes[node_idx] = node_ptr;
    graph.n_nodes += 1;

    // Set up next links on previous nodes for dependency tracking
    for prev_node_ptr in prev_nodes.iter_mut().take(n_prev) {
        let prev_node_raw = *prev_node_ptr;
        if !prev_node_raw.is_null() {
            let prev_node = unsafe { &mut *prev_node_raw };
            if prev_node.n_next < MAX_SRC {
                prev_node.next[prev_node.n_next] = node_ptr;
                prev_node.n_next += 1;
            }
        }
    }

    // Move from visiting to visited
    visiting.remove(&tensor);
    visited.insert(tensor);

    Ok(node_idx)
}

/// Build forward graph for a single tensor.
///
/// Clears the graph first, then builds by traversing the tensor's source
/// tensors recursively. Returns the node index of the target tensor,
/// or an error status.
///
/// This mirrors `ggml_build_forward` from ggml.h.
pub fn build_forward(graph: &mut Graph, tensor: *mut Tensor) -> Result<usize, crate::Status> {
    graph.clear();

    let mut visiting = std::collections::HashSet::new();
    let mut visited = std::collections::HashSet::new();
    build_forward_impl(graph, tensor, &mut visiting, &mut visited)
}

/// Expand the forward graph with a new tensor.
///
/// Like `build_forward` but does not clear the graph first.
/// The tensor and its dependencies are added to the existing graph.
///
/// This mirrors `ggml_build_forward_expand` from ggml.h.
pub fn build_forward_expand(
    graph: &mut Graph,
    tensor: *mut Tensor,
) -> Result<usize, crate::Status> {
    let mut visiting = std::collections::HashSet::new();
    let mut visited = std::collections::HashSet::new();
    build_forward_impl(graph, tensor, &mut visiting, &mut visited)
}

/// Build forward graph from all inputs to target tensors.
///
/// Clears the graph, then builds the forward graph for each target tensor.
/// Each target is expanded into the graph using `build_forward_expand`.
pub fn build_forward_forward(
    graph: &mut Graph,
    targets: &[*mut Tensor],
    target_count: usize,
) -> Result<usize, crate::Status> {
    graph.clear();
    let mut last_idx = 0;
    for target in targets.iter().take(target_count) {
        last_idx = build_forward_expand(graph, *target)?;
    }
    Ok(last_idx)
}

/// Build forward graph for all tensors up to a target.
///
/// Clears the graph and builds the forward graph for the target tensor.
pub fn build_forward_all(graph: &mut Graph, target: *mut Tensor) -> Result<usize, crate::Status> {
    build_forward(graph, target)
}

/// Evaluate the computation graph.
///
/// Executes all nodes in the graph in topological order (inputs first,
/// outputs last). Each node's operation is computed using the CPU backend.
/// Independent nodes (same topological layer) are parallelized using rayon.
///
/// # Arguments
/// * `graph` - The computation graph to execute
/// * `n_threads` - Number of threads to use for parallel execution
///
/// # Returns
/// * `Ok(())` on success
/// * `Err(crate::Status::Failed)` if any node fails to execute
pub fn graph_compute(graph: &mut Graph, n_threads: usize) -> Result<(), crate::Status> {
    use rayon::prelude::*;

    let n_threads = n_threads.max(1);

    // Get topological layers: each layer contains nodes whose dependencies
    // are all satisfied by earlier layers. Layers can be executed in parallel.
    let layers = get_topological_layers(graph);

    // Handle empty graph case
    if layers.is_empty() {
        if graph.n_nodes > 0 {
            // Graph has nodes but no valid order (likely a cycle).
            // Execute all nodes anyway to avoid hanging.
            return execute_graph_fallback(graph, n_threads);
        } else {
            return Ok(());
        }
    }

    // Execute layers sequentially (layers depend on each other),
    // but parallelize nodes within each layer.
    let had_error = Arc::new(AtomicBool::new(false));

    // Capture graph as a usize for safe Sync capture in rayon closures.
    // *mut T is !Sync, but usize is Sync + Send.
    let graph_addr = graph as *const Graph as usize;

    for layer in &layers {
        // Collect valid node indices for this layer.
        let node_indices: Vec<usize> = layer
            .iter()
            .copied()
            .filter(|&node_idx| {
                let base = graph_addr as *const Graph;
                let node_ptr = unsafe { (*base).nodes[node_idx] };
                node_idx < unsafe { (*base).n_nodes }
                    && !node_ptr.is_null()
                    && !unsafe { &*node_ptr }.tensor.is_null()
            })
            .collect();

        let error_flag = had_error.clone();
        let base_addr = graph_addr;

        // Use rayon to parallelize execution within this layer.
        // Each node in a layer is independent (no mutual dependencies),
        // so we can safely execute them concurrently.
        node_indices.par_iter().for_each(move |node_idx| {
            if error_flag.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }

            let base = base_addr as *const Graph;
            let node_ptr = unsafe { (*base).nodes[*node_idx] };
            let tensor_ptr = unsafe { &*node_ptr }.tensor;

            let tensor = unsafe { &mut *tensor_ptr };

            // Execute the operation for this node
            if execute_node_op(tensor).is_err() {
                error_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        });

        if had_error.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(crate::Status::Failed);
        }
    }

    graph.modified = false;
    Ok(())
}

/// Fallback sequential execution when graph has no valid topological order.
fn execute_graph_fallback(graph: &mut Graph, n_threads: usize) -> Result<(), crate::Status> {
    // Initialize thread pool for any parallel work
    let mut pool = crate::threading::ThreadPool::new(n_threads.max(1));
    pool.spawn();

    for node_idx in 0..graph.n_nodes {
        let node_ptr = graph.nodes[node_idx];
        if node_ptr.is_null() {
            continue;
        }

        let tensor_ptr = unsafe { &mut *node_ptr }.tensor;
        if tensor_ptr.is_null() {
            continue;
        }

        let tensor = unsafe { &mut *tensor_ptr };

        if execute_node_op(tensor).is_err() {
            pool.join();
            graph.modified = false;
            return Err(crate::Status::Failed);
        }
    }

    pool.join();
    graph.modified = false;
    Ok(())
}

/// Execute a single node's operation
///
/// Dispatches the operation stored in `tensor.op` to the appropriate
/// CPU backend execution function. Returns `Err` if required source
/// tensors are null for operations that need them.
pub(crate) fn execute_node_op(tensor: &mut Tensor) -> Result<(), crate::Status> {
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
        Op::Sqrt
            // Backward: dx = dy * (1 / (2 * sqrt(x)))
            if !tensor.src[0].is_null() => {
                let x = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !x.grad.is_null() {
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_sqrt_back(grad, x);
                } else {
                    let t_ptr = tensor as *mut Tensor;
                    unsafe {
                        cpu::tensor_ops::sqrt_tensor(&mut *t_ptr);
                    }
                }
            }

        // Log
        Op::Log
            // Backward: dx = dy * (1 / x)
            if !tensor.src[0].is_null() => {
                let x = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !x.grad.is_null() {
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_log_back(grad, x);
                } else {
                    let t_ptr = tensor as *mut Tensor;
                    unsafe {
                        cpu::tensor_ops::log_tensor(&mut *t_ptr);
                    }
                }
            }

        // Sqr
        Op::Sqr
            // Backward: dx = dy * (2 * x)
            if !tensor.src[0].is_null() => {
                let x = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !x.grad.is_null() {
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_sqr_back(grad, x);
                } else {
                    let t_ptr = tensor as *mut Tensor;
                    unsafe {
                        cpu::tensor_ops::sqr_tensor(&mut *t_ptr);
                    }
                }
            }

        // Reciprocal
        Op::Recipro
            // Backward: dx = dy * (-1 / x^2)
            if !tensor.src[0].is_null() => {
                let x = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !x.grad.is_null() {
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_recipro_back(grad, x);
                } else {
                    let t_ptr = tensor as *mut Tensor;
                    unsafe {
                        cpu::tensor_ops::reciprocal_tensor(&mut *t_ptr);
                    }
                }
            }

        // Sin
        Op::Sin
            // Backward: dx = dy * cos(x)
            if !tensor.src[0].is_null() => {
                let x = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !x.grad.is_null() {
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_sin_back(grad, x);
                } else {
                    let t_ptr = tensor as *mut Tensor;
                    unsafe {
                        cpu::tensor_ops::sin_tensor(&mut *t_ptr);
                    }
                }
            }

        // Cos
        Op::Cos
            // Backward: dx = dy * (-sin(x))
            if !tensor.src[0].is_null() => {
                let x = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !x.grad.is_null() {
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_cos_back(grad, x);
                } else {
                    let t_ptr = tensor as *mut Tensor;
                    unsafe {
                        cpu::tensor_ops::cos_tensor(&mut *t_ptr);
                    }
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
            // Sum backward: propagate gradients (gradient = 1/n for each element)
            if tensor.src[0].is_null() {
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::execute_reduction(&mut *t_ptr, ReductionOp::Sum, &*t_ptr);
                }
            } else {
                // Backward pass for sum
                let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::reduction_ops::execute_reduction_sum_back(&mut *t_ptr, src);
                }
            }
        }
        Op::Mean => {
            // Mean backward: propagate gradients (gradient = 1/n for each element)
            if tensor.src[0].is_null() {
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::execute_reduction(&mut *t_ptr, ReductionOp::Mean, &*t_ptr);
                }
            } else {
                // Backward pass for mean
                let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::reduction_ops::execute_reduction_mean_back(&mut *t_ptr, src);
                }
            }
        }
        Op::SumRows => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::SumRows, &*t_ptr);
            }
        }
        // SumRows backward: distribute gradient uniformly across each row
        Op::SumRowsBack => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::reduction_ops::execute_reduction_sum_rows_back(&mut *t_ptr, &*t_ptr);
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
        // Cumsum backward: gradient accumulates from each position
        Op::CumsumBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::cumsum_back(&mut *t_ptr, src);
            }
        }
        // Cummax backward: gradient accumulates at max positions
        Op::CummaxBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::cummax_back(&mut *t_ptr, src);
            }
        }
        Op::Argmax => {
            // Forward argmax: find the index of the maximum element per row
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_reduction(&mut *t_ptr, ReductionOp::Argmax, src);
            }
        }

        // Argmax backward: propagate gradients only to the max indices
        Op::ArgmaxBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::reduction_ops::execute_reduction_argmax_back(&mut *t_ptr, src, &[]);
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
        Op::LayerNorm => {
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(&mut *t_ptr, NormalizationOp::LayerNorm, &*t_ptr, eps);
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

        // GroupNorm backward
        Op::GroupNormBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let eps = f32::from_bits(tensor.op_params[1] as u32);
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(
                    &mut *t_ptr,
                    NormalizationOp::GroupNormBack,
                    src,
                    eps,
                );
            }
        }

        // L2Norm backward
        Op::L2NormBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(
                    &mut *t_ptr,
                    NormalizationOp::L2NormBack,
                    src,
                    eps,
                );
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
        Op::Scale
            // Backward: dx0 = dy * scale
            if !tensor.src[0].is_null() => {
                let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
                if !src.grad.is_null() {
                    let scale_val = f32::from_bits(tensor.op_params[0] as u32);
                    let grad = unsafe { &mut *(tensor as *mut Tensor) };
                    execute_scale_back(grad, src, scale_val);
                } else {
                    let scale_val = f32::from_bits(tensor.op_params[0] as u32);
                    cpu::tensor_ops::scale_tensor(tensor, scale_val);
                }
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
        Op::Cont
            if !tensor.is_contiguous() => {
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::tensor_ops::dup_tensor(&mut *t_ptr, &*t_ptr);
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

        // GLU backward
        Op::GLUBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let glu_op = crate::types::GLUOp::from_usize(tensor.op_params[0] as usize);
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            cpu::execute_glu_back(tensor, glu_op, src);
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

        // Matrix multiplication backward: dA = dy * B^T, dB = A^T * dy
        // src[0]: matrix A (forward input)
        // src[1]: matrix B (forward input)
        // dst.grad: upstream gradient dy
        Op::MulMatBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            cpu::matmul::execute_mul_mat_back(tensor, src0, src1);
        }

        // MulMatIdBack - indirect matrix multiplication backward
        // Scatter gradient to indexed rows of src0, compute gradient for src1
        // src[0]: key matrix A (forward input)
        // src[1]: value matrix B (forward input)
        // src[2]: indices (forward input)
        // dst.grad: upstream gradient dy
        Op::MulMatIdBack => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() || tensor.src[2].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let indices = unsafe { &*(tensor.src[2] as *mut Tensor) };
            cpu::execute_mul_mat_id_back(tensor, src0, src1, indices);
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

            // If src[2] is provided (backward mode), propagate gradients
            if !tensor.src[2].is_null() {
                let grad = unsafe { &*(tensor.src[2] as *mut Tensor) };
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::binary_ops::execute_binary_add1_back(&mut *t_ptr, src0, grad);
                }
            } else {
                // Forward pass
                let mut result = Tensor::new(src0.type_, &src0.ne);
                result.data = tensor.data;
                cpu::execute_binary(&mut result, BinaryOp::Add, src0, src1);
            }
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

        // AddId - add id to tensor (adds a constant offset)
        Op::AddId => {
            let offset = tensor.op_params[0];

            // If src[1] is provided (backward mode), propagate gradients
            if !tensor.src[1].is_null() {
                let _grad = unsafe { &*(tensor.src[1] as *mut Tensor) };
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::binary_ops::execute_binary_add_id_back(&mut *t_ptr, offset as usize);
                }
            } else {
                // Forward pass
                let t_ptr = tensor as *mut Tensor;
                unsafe {
                    cpu::tensor_ops::add_id_tensor(&mut *t_ptr, offset as usize);
                }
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

            // If src[1] is provided, this is the backward pass
            if !tensor.src[2].is_null() {
                let src2 = unsafe { &*(tensor.src[2] as *mut Tensor) };
                unsafe {
                    cpu::reduction_ops::execute_reduction_count_equal_back(&mut *t_ptr, src0, src2);
                }
            } else {
                // Forward pass: count equal elements
                unsafe {
                    cpu::tensor_ops::count_equal(&mut *t_ptr, src0, src1);
                }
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
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::roll_tensor(&mut *t_ptr, src, shift as i64, axis as usize);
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

        // Upscale backward: broadcast gradients back to original size
        Op::UpscaleBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let scale_factor = tensor.op_params[0] as u32;
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::upscale_back(&mut *t_ptr, src, scale_factor);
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

        // Interpolate backward: reverse interpolation to propagate gradients
        Op::InterpolateBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::interpolate_back(&mut *t_ptr, src);
            }
        }

        // Pad
        Op::Pad => {
            let pad_before = tensor.op_params[0];
            let pad_after = tensor.op_params[1];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pad_tensor(&mut *t_ptr, src, pad_before, pad_after);
            }
        }

        // PadReflect1D
        Op::PadReflect1D => {
            let pad_size = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pad_reflect_1d(&mut *t_ptr, src, pad_size);
            }
        }

        // TopK
        Op::TopK => {
            let k = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::top_k_tensor(&mut *t_ptr, src, k as usize);
            }
        }

        // Argsort
        Op::Argsort => {
            let descending = tensor.op_params[0];
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::argsort_tensor(&mut *t_ptr, src, descending != 0);
            }
        }

        // Argsort backward: route gradients according to inverse permutation
        Op::ArgsortBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::argsort_back(&mut *t_ptr, src);
            }
        }

        // TopK backward: route gradients to top-k indices
        Op::TopKBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::top_k_back(&mut *t_ptr, src);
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

        // Pool1D backward: compute gradients w.r.t. the input tensor
        Op::Pool1DBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let pool_type = tensor.op_params[0];
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::pool_1d_back(&mut *t_ptr, src, pool_type);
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

        // FWHT - Fast Walsh-Hadamard Transform
        Op::FWHT => {
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::tensor_ops::fwht_tensor(&mut *t_ptr);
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

        // MulMatId - indirect matrix multiplication
        // src[0] = key matrix, src[1] = value matrix, src[2] = indices
        Op::MulMatId => {
            if tensor.src[0].is_null() || tensor.src[1].is_null() || tensor.src[2].is_null() {
                return Err(crate::Status::Failed);
            }
            let src0 = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let src1 = unsafe { &*(tensor.src[1] as *mut Tensor) };
            let indices = unsafe { &*(tensor.src[2] as *mut Tensor) };
            cpu::execute_mul_mat_id(tensor, src0, src1, indices);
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

        // LayerNormBack - LayerNorm backward
        Op::LayerNormBack => {
            if tensor.src[0].is_null() {
                return Err(crate::Status::Failed);
            }
            let eps = f32::from_bits(tensor.op_params[0] as u32);
            let src = unsafe { &*(tensor.src[0] as *mut Tensor) };
            let t_ptr = tensor as *mut Tensor;
            unsafe {
                cpu::execute_normalization(
                    &mut *t_ptr,
                    crate::types::NormalizationOp::LayerNormBack,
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
            let n_dims = tensor.op_params[0];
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
            let n_dims = tensor.op_params[0];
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
                // Check if tensor has a custom function pointer registered
                if (*t_ptr).has_custom_op() {
                    let custom_op = (*t_ptr).get_custom_op();
                    if !custom_op.is_null() {
                        // Cast to CustomOp and execute directly
                        let custom = &mut *(custom_op as *mut crate::custom_ops::CustomOp);
                        custom.execute((*t_ptr).data, src.data, std::ptr::null(), std::ptr::null());
                    } else {
                        // Fall back to default map_custom behavior
                        cpu::tensor_ops::map_custom(&mut *t_ptr, src, 0);
                    }
                } else {
                    // No custom op, fall back to default behavior
                    cpu::tensor_ops::map_custom(&mut *t_ptr, src, 0);
                }
            }
        }

        // Other ops are stubs
        _ => {}
    }

    Ok(())
}

// ============================================================================
// Unary backward helper functions
// ============================================================================

/// Sqrt backward: dx = dy * (1 / (2 * sqrt(x)))
fn execute_sqrt_back(grad: &mut Tensor, x: &Tensor) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let x_data = unsafe { std::slice::from_raw_parts(x.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(x.grad as *mut f32, n) };

    for i in 0..n {
        let x_val = x_data[i];
        let dy_val = dy[i];
        let deriv = if x_val.abs() > 1e-8 {
            1.0 / (2.0 * x_val)
        } else {
            f32::INFINITY
        };
        dx[i] = dy_val * deriv;
    }
}

/// Log backward: dx = dy * (1 / x)
fn execute_log_back(grad: &mut Tensor, x: &Tensor) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let x_data = unsafe { std::slice::from_raw_parts(x.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(x.grad as *mut f32, n) };

    for i in 0..n {
        let x_val = x_data[i];
        let dy_val = dy[i];
        let deriv = if x_val.abs() > 1e-8 {
            1.0 / x_val
        } else {
            f32::INFINITY
        };
        dx[i] = dy_val * deriv;
    }
}

/// Sqr backward: dx = dy * (2 * x)
fn execute_sqr_back(grad: &mut Tensor, x: &Tensor) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let x_data = unsafe { std::slice::from_raw_parts(x.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(x.grad as *mut f32, n) };

    for i in 0..n {
        dx[i] = dy[i] * (2.0 * x_data[i]);
    }
}

/// Reciprocal backward: dx = dy * (-1 / x^2)
fn execute_recipro_back(grad: &mut Tensor, x: &Tensor) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let x_data = unsafe { std::slice::from_raw_parts(x.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(x.grad as *mut f32, n) };

    for i in 0..n {
        let x_val = x_data[i];
        let deriv = if x_val.abs() > 1e-8 {
            -1.0 / (x_val * x_val)
        } else {
            f32::NEG_INFINITY
        };
        dx[i] = dy[i] * deriv;
    }
}

/// Sin backward: dx = dy * cos(x)
fn execute_sin_back(grad: &mut Tensor, x: &Tensor) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let x_data = unsafe { std::slice::from_raw_parts(x.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(x.grad as *mut f32, n) };

    for i in 0..n {
        dx[i] = dy[i] * x_data[i].cos();
    }
}

/// Cos backward: dx = dy * (-sin(x))
fn execute_cos_back(grad: &mut Tensor, x: &Tensor) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let x_data = unsafe { std::slice::from_raw_parts(x.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(x.grad as *mut f32, n) };

    for i in 0..n {
        dx[i] = dy[i] * (-x_data[i].sin());
    }
}

/// Scale backward: dx0 = dy * scale
fn execute_scale_back(grad: &mut Tensor, src: &Tensor, scale: f32) {
    let n = grad.nelements() as usize;
    let dy = unsafe { std::slice::from_raw_parts(grad.data as *const f32, n) };
    let dx = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n) };

    for i in 0..n {
        dx[i] = dy[i] * scale;
    }
}

/// Free the graph plan
pub fn graph_plan_free(plan: &mut GraphPlan) {
    plan.free_work();
}

/// Get the estimated work buffer size needed for the graph.
///
/// Calculates the work buffer size based on:
/// - The largest tensor in the graph (as scratch space)
/// - Additional headroom for operation-specific temporary buffers
///
/// The returned size is suitable for passing to `graph_plan` to allocate
/// a work buffer for scratch space during computation.
pub fn graph_plan_work_size(graph: &Graph) -> usize {
    // Find the largest tensor in the graph
    let mut max_tensor_bytes: usize = 0;
    let mut total_tensor_bytes: usize = 0;

    for i in 0..graph.n_nodes {
        if !graph.nodes[i].is_null() {
            let node = unsafe { &*graph.nodes[i] };
            if !node.tensor.is_null() {
                let tensor = unsafe { &*node.tensor };
                let tensor_bytes = tensor.nbytes();
                total_tensor_bytes += tensor_bytes;
                if tensor_bytes > max_tensor_bytes {
                    max_tensor_bytes = tensor_bytes;
                }
            }
        }
    }

    // Work buffer sizing strategy:
    // - Minimum 1 MB for small graphs
    // - 4x the largest tensor for operation scratch space
    // - At least 1/8 of total tensor size as overhead
    let mut result = max_tensor_bytes.saturating_mul(4);
    result = result.max(1024 * 1024); // Minimum 1 MB
    result = result.max(total_tensor_bytes / 8); // At least 1/8 of total

    // Add headroom for nested operations (conv, im2col, attention, etc.)
    result = result.saturating_mul(2);

    // Align to MEM_ALIGN boundary
    result.next_multiple_of(MEM_ALIGN)
}

/// Create a graph plan for repeated execution.
///
/// Pre-computes the topological execution order and allocates
/// work buffer. The plan can then be used for efficient repeated
/// execution without recomputing the order.
///
/// # Arguments
/// * `graph` - The computation graph to plan
/// * `n_threads` - Number of threads to use
///
/// # Returns
/// A `GraphPlan` with pre-computed execution order and work buffer.
/// The work buffer is automatically allocated and will be freed when
/// the plan is dropped.
pub fn graph_plan(graph: &Graph, n_threads: usize) -> GraphPlan {
    let work_size = graph_plan_work_size(graph);
    let order = get_topological_order(graph);

    let mut plan = GraphPlan::new(work_size, None);
    plan.n_threads = n_threads;

    // Store the execution order
    let n = order.len().min(MAX_PLAN_NODES);
    plan.order[..n].copy_from_slice(&order[..n]);
    plan.n_nodes = n;

    plan
}

/// Check if the plan's work buffer was successfully allocated.
pub fn graph_plan_has_work(plan: &GraphPlan) -> bool {
    !plan.work_data.is_null()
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
#[allow(dead_code)]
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
#[allow(dead_code)]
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

/// Compute topological **layers** of nodes using Kahn's algorithm.
///
/// Each layer contains nodes whose dependencies are all in earlier layers.
/// Nodes within the same layer can execute in parallel.
///
/// # Returns
/// A vector of layers, where each layer is a slice of node indices.
/// Layers are ordered so that all dependencies of a node appear in
/// earlier layers.
pub fn get_topological_layers(graph: &Graph) -> Vec<Vec<usize>> {
    let n = graph.n_nodes;
    if n == 0 {
        return Vec::new();
    }

    // Compute in-degree for each node and build adjacency list
    let mut in_degree = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];

    for (i, &node_ptr) in graph.nodes.iter().enumerate().take(n) {
        if node_ptr.is_null() {
            continue;
        }
        let node = unsafe { &*node_ptr };

        // For each dependency (prev), add edge from prev -> current
        for j in 0..node.n_prev {
            if !node.prev[j].is_null() {
                // Find the index of this prev node
                for (k, &prev_ptr) in graph.nodes.iter().enumerate().take(n) {
                    if !prev_ptr.is_null() && prev_ptr == node.prev[j] {
                        adj[k].push(i);
                        in_degree[i] += 1;
                        break;
                    }
                }
            }
        }
    }

    // Kahn's algorithm with level tracking
    let mut current_layer: Vec<usize> = Vec::new();
    let mut layers: Vec<Vec<usize>> = Vec::new();

    for (i, &deg) in in_degree.iter().enumerate() {
        if !graph.nodes[i].is_null() && deg == 0 {
            current_layer.push(i);
        }
    }

    let mut remaining = n;
    while !current_layer.is_empty() {
        layers.push(current_layer.clone());

        let mut next_layer = Vec::new();
        for &u in &current_layer {
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    next_layer.push(v);
                    remaining -= 1;
                }
            }
        }

        current_layer = next_layer;
    }

    // If we didn't process all nodes, there's a cycle — add remaining
    if remaining > 0 {
        let mut remaining_nodes = Vec::new();
        for (i, &deg) in in_degree.iter().enumerate() {
            if !graph.nodes[i].is_null() && deg > 0 {
                remaining_nodes.push(i);
            }
        }
        if !remaining_nodes.is_empty() {
            layers.push(remaining_nodes);
        }
    }

    layers
}

/// Get topological order of nodes using Kahn's algorithm.
///
/// Returns nodes in execution order (inputs/dependencies first, outputs last).
/// This is the order needed for forward graph computation.
pub fn get_topological_order(graph: &Graph) -> Vec<usize> {
    let n = graph.n_nodes;
    if n == 0 {
        return Vec::new();
    }

    // Compute in-degree for each node and build adjacency list
    let mut in_degree = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];

    for (i, &node_ptr) in graph.nodes.iter().enumerate().take(n) {
        if node_ptr.is_null() {
            continue;
        }
        let node = unsafe { &*node_ptr };

        // For each dependency (prev), add edge from prev -> current
        for j in 0..node.n_prev {
            if !node.prev[j].is_null() {
                // Find the index of this prev node
                for (k, &prev_ptr) in graph.nodes.iter().enumerate().take(n) {
                    if !prev_ptr.is_null() && prev_ptr == node.prev[j] {
                        adj[k].push(i);
                        in_degree[i] += 1;
                        break;
                    }
                }
            }
        }
    }

    // Kahn's algorithm: start with nodes that have in-degree 0
    // Use VecDeque for proper FIFO queue behavior
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for (i, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }

    let mut order = Vec::new();
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    // If we didn't process all nodes, there's a cycle - return in-order
    if order.len() != n {
        return (0..n).collect();
    }

    order
}

/// Get the reverse topological order of nodes for backward pass.
///
/// Returns nodes in gradient computation order (outputs first, inputs last).
/// This is the reverse of forward topological order.
///
/// For graphs built by `build_forward`, the reverse of insertion order
/// gives the correct gradient computation order.
pub fn get_backward_graph_order(graph: &Graph) -> Vec<usize> {
    let forward_order = get_topological_order(graph);
    let mut order = forward_order;
    order.reverse();
    order
}

/// Determine the backward operation for a given forward operation.
fn get_backward_op(forward_op: Op, _forward_params: &[i32; MAX_OP_PARAMS]) -> Op {
    match forward_op {
        Op::Add => Op::Add1,
        Op::Sub => Op::Sub,
        Op::Mul => Op::Mul,
        Op::Div => Op::Div,
        Op::Sum => Op::Sum,
        Op::SumRows => Op::SumRowsBack,
        Op::Mean => Op::Mean,
        Op::Argmax => Op::ArgmaxBack,
        Op::Cumsum => Op::CumsumBack,
        Op::Cummax => Op::CummaxBack,
        Op::Norm => Op::Norm,
        Op::RMSNorm => Op::RMSNormBack,
        Op::LayerNorm => Op::LayerNormBack,
        Op::GroupNorm => Op::GroupNormBack,
        Op::L2Norm => Op::L2NormBack,
        Op::MulMat => Op::MulMatBack,
        Op::MulMatId => Op::MulMatIdBack,
        Op::Scale => Op::Scale,
        Op::Softmax => Op::SoftmaxBack,
        Op::RoPE => Op::RoPEBack,
        Op::Sin => Op::Sin,
        Op::Cos => Op::Cos,
        Op::Sqrt => Op::Sqrt,
        Op::Log => Op::Log,
        Op::Sqr => Op::Sqr,
        Op::Recipro => Op::Recipro,
        Op::Cont => Op::Cont,
        Op::Reshape => Op::Reshape,
        Op::View => Op::View,
        Op::Permute => Op::Permute,
        Op::Transpose => Op::Transpose,
        Op::Repeat => Op::RepeatBack,
        Op::SiluBack => Op::SiluBack,
        Op::Unary => Op::Unary,
        Op::GetRows => Op::GetRowsBack,
        Op::CrossEntropyLoss => Op::CrossEntropyLossBack,
        Op::Pool2D => Op::Pool2DBack,
        Op::LeakyRelu => Op::LeakyRelu,
        Op::Clamp => Op::Clamp,
        Op::CountEqual => Op::CountEqual,
        Op::GLU => Op::GLUBack,
        Op::Argsort => Op::ArgsortBack,
        Op::TopK => Op::TopKBack,
        Op::Upscale => Op::UpscaleBack,
        Op::Interpolate => Op::InterpolateBack,
        Op::Pool1D => Op::Pool1DBack,
        _ => Op::None,
    }
}

/// Build backward graph for a single tensor.
///
/// Creates the backward graph needed for computing gradients.
/// The backward graph is built in reverse topological order of the
/// forward graph.
///
/// # Arguments
/// * `graph` - The forward computation graph
/// * `target` - The target tensor to compute gradients for
///
/// # Returns
/// A pointer to the backward node for the target tensor
pub fn build_backward(
    graph: &mut Graph,
    target: *mut Tensor,
) -> Result<*mut GraphNode, &'static str> {
    // Get forward topological order
    let forward_order = get_topological_order(graph);

    // Build backward nodes in reverse topological order
    for &node_idx in forward_order.iter().rev() {
        if node_idx >= graph.n_nodes {
            continue;
        }

        let node_ptr = graph.nodes[node_idx];
        if node_ptr.is_null() {
            continue;
        }

        let node = unsafe { &*node_ptr };
        let tensor = node.tensor;
        if tensor.is_null() {
            continue;
        }

        let forward_op = unsafe { &*tensor }.op;
        let backward_op = get_backward_op(forward_op, &unsafe { &*tensor }.op_params);

        if backward_op == Op::None {
            continue;
        }

        // Create backward node
        let backward_node = GraphNode::new(tensor, backward_op);
        let backward_node_ptr = Box::into_raw(Box::new(backward_node));

        // Add to grad nodes
        if graph.n_grad_nodes < graph.n_nodes_max {
            graph.grad_nodes[graph.n_grad_nodes] = backward_node_ptr;
            graph.n_grad_nodes += 1;
        } else {
            return Err("Backward graph full");
        }
    }

    // Return pointer to the target's backward node
    for i in 0..graph.n_grad_nodes {
        if !graph.grad_nodes[i].is_null() {
            let bn = unsafe { &*graph.grad_nodes[i] };
            if !bn.tensor.is_null() && bn.tensor == target {
                return Ok(graph.grad_nodes[i]);
            }
        }
    }

    Err("Target tensor not found in backward graph")
}

/// Build backward graph for all tensors up to a target.
///
/// This is a convenience wrapper around `build_backward` that returns
/// a Result<()> for API compatibility.
pub fn build_backward_all(graph: &mut Graph, tensor: *mut Tensor) -> Result<(), &'static str> {
    build_backward(graph, tensor)?;
    Ok(())
}

/// Execute the backward pass on the computation graph.
///
/// Computes gradients by executing backward nodes in reverse topological order.
/// Each backward node computes the gradient of its corresponding forward node.
///
/// # Arguments
/// * `graph` - The computation graph (must have backward nodes built first)
/// * `n_threads` - Number of threads to use for parallel execution
///
/// # Returns
/// * `Ok(())` on success
/// * `Err(crate::Status::Failed)` if any backward node fails to execute
pub fn graph_compute_backward(graph: &mut Graph, n_threads: usize) -> Result<(), crate::Status> {
    let n_threads = n_threads.max(1);

    // Initialize thread pool
    let mut pool = crate::threading::ThreadPool::new(n_threads);
    pool.spawn();

    // Execute backward nodes in their order (reverse topological)
    for i in 0..graph.n_grad_nodes {
        let node_ptr = graph.grad_nodes[i];
        if node_ptr.is_null() {
            continue;
        }

        let node = unsafe { &*node_ptr };
        let tensor_ptr = node.tensor;
        if tensor_ptr.is_null() {
            continue;
        }

        let tensor = unsafe { &mut *tensor_ptr };

        // Execute the backward operation
        execute_node_op(tensor)?;
    }

    pool.join();
    graph.modified = false;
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

/// Get the gradient of a tensor.
///
/// # Safety
///
/// `tensor` must be a valid pointer if non-null.
pub unsafe fn graph_get_grad(tensor: *mut Tensor) -> *mut std::ffi::c_void {
    if tensor.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { &*tensor }.grad
}

/// Set the gradient of a tensor.
///
/// # Safety
///
/// `tensor` must be a valid pointer if non-null.
pub unsafe fn graph_set_grad(tensor: *mut Tensor, grad: *mut std::ffi::c_void) {
    if !tensor.is_null() {
        unsafe { &mut *tensor }.grad = grad;
    }
}

/// Create a view tensor for gradients.
///
/// # Safety
///
/// `tensor` must be a valid pointer with data pointing to allocated memory.
pub unsafe fn graph_view_grad(tensor: *mut Tensor, offset: usize) -> *mut std::ffi::c_void {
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

// ============================================================================
// Graph Copy and View Operations
// ============================================================================

/// Copy a graph from one graph to another
///
/// This copies all nodes from the source graph to the destination graph.
/// The destination graph must have sufficient capacity (`n_nodes_max`).
///
/// # Arguments
/// * `dst` - Destination graph to copy to
/// * `src` - Source graph to copy from
///
/// # Returns
/// * `Ok(())` on success
/// * `Err(&str)` if the destination graph doesn't have enough capacity
pub fn graph_cpy(dst: &mut Graph, src: &Graph) -> Result<(), &'static str> {
    // Clear the destination graph
    dst.clear();
    dst.n_threads = src.n_threads;

    // Copy nodes
    for i in 0..src.n_nodes {
        if i < dst.n_nodes_max {
            if let Some(node) = src.node(i) {
                // Clone the graph node
                let graph_node = GraphNode::new(node.tensor, node.op);
                let ptr = Box::into_raw(Box::new(graph_node));
                dst.add_node(ptr)?;

                // Copy next pointers (we'll fix them later in a real implementation)
                dst.node_mut(i).unwrap().n_next = node.n_next;
                dst.node_mut(i).unwrap().n_prev = node.n_prev;
            }
        }
    }

    Ok(())
}

/// Create a view of a graph
///
/// This creates a new graph that shares the same nodes as the source graph,
/// but with its own execution state (node count, etc.).
///
/// # Arguments
/// * `graph` - Source graph to view
/// * `n_threads` - Number of threads to use for this graph view
///
/// # Returns
/// A new `Graph` that views the source graph
pub fn graph_view(graph: &Graph, n_threads: usize) -> Graph {
    let mut view = Graph::new();
    view.n_threads = n_threads;
    view.n_nodes_max = graph.n_nodes;

    // Copy nodes (shallow copy - same GraphNode pointers)
    for i in 0..graph.n_nodes {
        if i < view.n_nodes_max {
            if let Some(node) = graph.node(i) {
                // Store pointer to same node (view shares nodes)
                view.nodes[i] = node.tensor as *mut GraphNode;
                view.n_nodes += 1;
            }
        }
    }

    view.modified = graph.modified;
    view
}

/// Get the size (number of nodes) in a graph
///
/// This is a public accessor for `graph.n_nodes`, providing
/// the GGML C API compatibility function `ggml_graph_size`.
///
/// # Arguments
/// * `graph` - Reference to the graph
///
/// # Returns
/// The number of nodes in the graph
pub fn graph_size(graph: &Graph) -> usize {
    graph.n_nodes()
}

/// Get the minimum memory size required for a graph
///
/// This walks through all graph nodes and computes the maximum
/// tensor memory requirement, which represents the minimum buffer
/// size needed to execute the graph.
///
/// This corresponds to `ggml_graph_mem_size` in the C API.
///
/// # Arguments
/// * `graph` - Reference to the graph
///
/// # Returns
/// The minimum memory size in bytes required to execute this graph
pub fn graph_mem_size(graph: &Graph) -> usize {
    let mut max_size: usize = 0;

    for i in 0..graph.n_nodes {
        if let Some(node) = graph.node(i) {
            // Get the tensor size, padded to alignment
            let tensor_size = unsafe { (*node.tensor).nbytes_pad() };
            if tensor_size > max_size {
                max_size = tensor_size;
            }
        }
    }

    max_size
}

/// Deep copy a graph with new node allocations
///
/// This creates a completely independent copy of the graph,
/// including new allocations for all tensors. This is different
/// from `graph_view` which creates a shallow view sharing the same nodes.
///
/// This corresponds to `ggml_graph_dup` in the C API.
///
/// # Arguments
/// * `graph` - Source graph to duplicate
///
/// # Returns
/// A new `Graph` with deep-copied nodes, or an error if the graph is too large
pub fn graph_dup(graph: &Graph) -> Result<Graph, &'static str> {
    let mut dup = Graph::new();
    dup.n_threads = graph.n_threads;

    for i in 0..graph.n_nodes {
        if let Some(node) = graph.node(i) {
            // Clone the tensor data
            let tensor = unsafe { &*node.tensor };
            let mut new_tensor = Tensor::new(tensor.type_, &tensor.ne);

            // Copy tensor data if it exists
            if !tensor.data.is_null() {
                let tensor_bytes = tensor.nbytes();
                // Allocate new memory for the tensor data
                let data_ptr = unsafe {
                    std::alloc::alloc_zeroed(
                        std::alloc::Layout::from_size_align(tensor_bytes, MEM_ALIGN).unwrap(),
                    )
                } as *mut std::ffi::c_void;
                // Copy the data
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tensor.data as *const u8,
                        data_ptr as *mut u8,
                        tensor_bytes,
                    );
                }
                new_tensor.data = data_ptr;
            }

            // Copy operation parameters
            new_tensor.op = tensor.op;
            new_tensor.op_params = tensor.op_params;
            new_tensor.flags = tensor.flags;

            // Clone source tensor pointers (shallow for sources)
            let mut new_src = [std::ptr::null_mut(); MAX_SRC];
            for (j, src_ptr) in tensor.src.iter().enumerate() {
                if !src_ptr.is_null() {
                    new_src[j] = *src_ptr;
                }
            }
            new_tensor.src = new_src;

            // Copy view information
            new_tensor.view_src = tensor.view_src;
            new_tensor.view_offs = tensor.view_offs;

            // Copy name
            new_tensor.name = tensor.name;

            // Create the graph node with the new tensor
            let tensor_ptr = Box::into_raw(Box::new(new_tensor));
            let graph_node = GraphNode::new(tensor_ptr, tensor.op);
            let node_ptr = Box::into_raw(Box::new(graph_node));

            dup.add_node(node_ptr)?;

            // Copy next/prev relationships
            let dup_node = dup.node_mut(dup.n_nodes() - 1).unwrap();
            dup_node.n_prev = node.n_prev;
            dup_node.n_next = node.n_next;
            dup_node.op_params = node.op_params;
        }
    }

    Ok(dup)
}

/// Reset all graph nodes to zero state
///
/// This clears all nodes from the graph and resets it to an empty state,
/// while preserving the allocated capacity.
///
/// This corresponds to `ggml_graph_reset` in the C API.
///
/// # Arguments
/// * `graph` - Mutable reference to the graph to reset
pub fn graph_reset(graph: &mut Graph) {
    graph.clear();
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

        // Create tensors on the heap for safe pointer handling
        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let t2 = Box::new(Tensor::new(Type::F32, &ne));
        let mut result = Box::new(Tensor::new(Type::F32, &ne));
        result.op = Op::Add;
        result.set_src(0, &mut *t1);

        let result_ptr = &mut *result as *mut Tensor;

        // Build forward graph
        let _ = build_forward(&mut graph, result_ptr);
        assert!(graph.n_nodes > 0);

        // Build backward graph
        let _ = build_backward(&mut graph, result_ptr);

        // For an Add operation, backward should create backward nodes
        assert!(graph.n_grad_nodes > 0);

        // Manually leak the boxes to avoid double-free with graph node pointers
        let _t1 = Box::into_raw(t1);
        let _t2 = Box::into_raw(t2);
        let _result = Box::into_raw(result);
    }

    #[test]
    fn test_unary_op_from_usize() {
        assert_eq!(UnaryOp::from_usize(0), UnaryOp::Absolute);
        assert_eq!(UnaryOp::from_usize(6), UnaryOp::ReLU);
        assert_eq!(UnaryOp::from_usize(7), UnaryOp::Sigmoid);
        assert_eq!(UnaryOp::from_usize(99), UnaryOp::Absolute); // Default
    }

    #[test]
    fn test_build_forward_simple() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];
        let tensor = Box::new(Tensor::new(Type::F32, &ne));
        let tensor_ptr = &*tensor as *const Tensor as *mut Tensor;

        let result = build_forward(&mut graph, tensor_ptr);
        assert!(result.is_ok());
        assert_eq!(graph.n_nodes, 1);

        // Verify the node has correct operation
        let node_idx = result.unwrap();
        let node = unsafe { &*graph.nodes[node_idx] };
        assert_eq!(node.op, Op::None);
    }

    #[test]
    fn test_build_forward_with_dependencies() {
        let mut graph = Graph::new();
        let ne = [5, 0, 0, 0];

        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t2 = Box::new(Tensor::new(Type::F32, &ne));
        let mut result = Box::new(Tensor::new(Type::F32, &ne));

        result.op = Op::Add;
        result.set_src(0, &mut *t1);
        result.set_src(1, &mut *t2);

        let result_ptr = &*result as *const Tensor as *mut Tensor;

        let result_idx = build_forward(&mut graph, result_ptr).unwrap();

        // Should have 3 nodes: t1, t2, result
        assert_eq!(graph.n_nodes, 3);
        assert_eq!(result_idx, 2);

        // Result node should have 2 previous nodes
        let result_node = unsafe { &*graph.nodes[result_idx] };
        assert_eq!(result_node.n_prev, 2);
    }

    #[test]
    #[allow(unused_must_use)]
    fn test_build_forward_expand() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        let t2 = Box::new(Tensor::new(Type::F32, &ne));
        let t3 = Box::new(Tensor::new(Type::F32, &ne));

        let t2_ptr = &*t2 as *const Tensor as *mut Tensor;
        let t3_ptr = &*t3 as *const Tensor as *mut Tensor;

        // Build initial graph
        build_forward(&mut graph, t2_ptr);
        assert_eq!(graph.n_nodes, 1); // just t2

        // Expand with another tensor
        build_forward_expand(&mut graph, t3_ptr);
        assert_eq!(graph.n_nodes, 2);
    }

    #[test]
    fn test_topological_order_empty() {
        let graph = Graph::new();
        let order = get_topological_order(&graph);
        assert!(order.is_empty());
    }

    #[test]
    fn test_topological_order_no_deps() {
        let mut graph = Graph::new();
        let ne = [5, 0, 0, 0];

        for _ in 0..3 {
            let tensor = Box::new(Tensor::new(Type::F32, &ne));
            let ptr = &*tensor as *const Tensor as *mut Tensor;
            let node = Box::into_raw(Box::new(GraphNode::new(ptr, Op::None)));
            graph.add_node(node).unwrap();
        }

        let order = get_topological_order(&graph);
        // All nodes have in-degree 0, so order should be [0, 1, 2]
        assert_eq!(order.len(), 3);
        assert_eq!(order[0], 0);
        assert_eq!(order[2], 2);
    }

    #[test]
    fn test_backward_graph_order_reverse() {
        let mut graph = Graph::new();
        let ne = [5, 0, 0, 0];

        // Build 3 tensors with dependencies: t2 depends on t1, t3 depends on t2
        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t2 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t3_inner = Box::new(Tensor::new(Type::F32, &ne));
        t3_inner.op = Op::Mul;
        t3_inner.set_src(0, &mut *t2);

        t2.op = Op::Add;
        t2.set_src(0, &mut *t1);

        // Build forward starting from t3 (which depends on t2 which depends on t1)
        let t3_ptr = &*t3_inner as *const Tensor as *mut Tensor;
        build_forward(&mut graph, t3_ptr).unwrap();

        // Backward order should be: t3, t2, t1 (reverse)
        let backward_order = get_backward_graph_order(&graph);
        assert_eq!(backward_order.len(), 3);
        // Last node (t3) should come first in backward order
        assert_eq!(backward_order[0], 2);
        assert_eq!(backward_order[2], 0);
    }

    #[test]
    fn test_graph_plan() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t2 = Box::new(Tensor::new(Type::F32, &ne));
        let mut result = Box::new(Tensor::new(Type::F32, &ne));

        result.op = Op::Add;
        result.set_src(0, &mut *t1);
        result.set_src(1, &mut *t2);

        let result_ptr = &*result as *const Tensor as *mut Tensor;
        build_forward(&mut graph, result_ptr).unwrap();

        // Create a plan
        let plan = graph_plan(&graph, 4);
        assert!(plan.n_nodes > 0);
        assert!(plan.n_threads > 0);
        assert!(plan.work_size > 0);

        // Verify work buffer allocation
        assert!(graph_plan_has_work(&plan));
        assert!(plan.work_data_ptr().is_some());
        assert_eq!(plan.work_size(), plan.work_size);
    }

    #[test]
    fn test_graph_plan_work_size() {
        let mut graph = Graph::new();
        let ne = [1024, 1024, 0, 0];

        let t1 = Box::new(Tensor::new(Type::F32, &ne));
        let t2 = Box::new(Tensor::new(Type::F32, &ne));

        let t1_ptr = &*t1 as *const Tensor as *mut Tensor;
        let t2_ptr = &*t2 as *const Tensor as *mut Tensor;
        build_forward(&mut graph, t1_ptr).unwrap();
        let _ = build_forward_expand(&mut graph, t2_ptr);

        // Work size should be at least 1 MB (minimum)
        let work_size = graph_plan_work_size(&graph);
        assert!(work_size >= 1024 * 1024);

        // Work size should be aligned to MEM_ALIGN (16 bytes)
        assert_eq!(work_size % MEM_ALIGN, 0);
    }

    #[test]
    fn test_graph_plan_empty_graph() {
        let graph = Graph::new();
        let plan = graph_plan(&graph, 4);

        // Empty graph should still have a plan with minimum work buffer
        assert_eq!(plan.n_nodes, 0);
        assert!(plan.work_size >= 1024 * 1024);
        assert!(graph_plan_has_work(&plan));
    }

    #[test]
    fn test_graph_plan_drop() {
        let mut graph = Graph::new();

        let t1 = Box::new(Tensor::new(Type::F32, &[64, 64, 0, 0]));
        let t1_ptr = &*t1 as *const Tensor as *mut Tensor;
        build_forward(&mut graph, t1_ptr).unwrap();

        {
            let plan = graph_plan(&graph, 4);
            let work_ptr = plan.work_data_ptr().unwrap();
            assert!(!work_ptr.is_null());

            // Plan drops here, work buffer should be freed
        }
    }

    #[test]
    fn test_graph_compute_empty() {
        let mut graph = Graph::new();
        let result = graph_compute(&mut graph, 4);
        assert!(result.is_ok());
    }

    #[test]
    fn test_get_backward_op_mapping() {
        use crate::graph::get_backward_op;

        // Test various forward -> backward mappings
        assert_eq!(get_backward_op(Op::Add, &[0; MAX_OP_PARAMS]), Op::Add1);
        assert_eq!(get_backward_op(Op::Mul, &[0; MAX_OP_PARAMS]), Op::Mul);
        assert_eq!(get_backward_op(Op::Div, &[0; MAX_OP_PARAMS]), Op::Div);
        assert_eq!(
            get_backward_op(Op::Softmax, &[0; MAX_OP_PARAMS]),
            Op::SoftmaxBack
        );
        assert_eq!(
            get_backward_op(Op::RMSNorm, &[0; MAX_OP_PARAMS]),
            Op::RMSNormBack
        );
        assert_eq!(get_backward_op(Op::RoPE, &[0; MAX_OP_PARAMS]), Op::RoPEBack);
        assert_eq!(get_backward_op(Op::None, &[0; MAX_OP_PARAMS]), Op::None);
        assert_eq!(get_backward_op(Op::Dup, &[0; MAX_OP_PARAMS]), Op::None);

        // Test new backward mappings
        assert_eq!(
            get_backward_op(Op::Cumsum, &[0; MAX_OP_PARAMS]),
            Op::CumsumBack
        );
        assert_eq!(
            get_backward_op(Op::Cummax, &[0; MAX_OP_PARAMS]),
            Op::CummaxBack
        );
        assert_eq!(
            get_backward_op(Op::Argsort, &[0; MAX_OP_PARAMS]),
            Op::ArgsortBack
        );
        assert_eq!(get_backward_op(Op::TopK, &[0; MAX_OP_PARAMS]), Op::TopKBack);
        assert_eq!(
            get_backward_op(Op::Upscale, &[0; MAX_OP_PARAMS]),
            Op::UpscaleBack
        );
        assert_eq!(
            get_backward_op(Op::Interpolate, &[0; MAX_OP_PARAMS]),
            Op::InterpolateBack
        );
        assert_eq!(
            get_backward_op(Op::Pool1D, &[0; MAX_OP_PARAMS]),
            Op::Pool1DBack
        );
        assert_eq!(
            get_backward_op(Op::GroupNorm, &[0; MAX_OP_PARAMS]),
            Op::GroupNormBack
        );
        assert_eq!(
            get_backward_op(Op::L2Norm, &[0; MAX_OP_PARAMS]),
            Op::L2NormBack
        );
    }

    #[test]
    fn test_build_forward_cycles() {
        // Test that build_forward handles cycles gracefully
        let mut graph = Graph::new();
        let ne = [5, 0, 0, 0];

        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t2 = Box::new(Tensor::new(Type::F32, &ne));

        // Create a cycle: t1 -> t2 -> t1
        t1.op = Op::Dup;
        t1.set_src(0, &mut *t2);
        t2.op = Op::Dup;
        t2.set_src(0, &mut *t1);

        let tensor_ptr = &*t1 as *const Tensor as *mut Tensor;

        // Should succeed with cycle detection
        let result = build_forward(&mut graph, tensor_ptr);
        assert!(result.is_ok());
    }

    #[test]
    fn test_topological_layers_empty_graph() {
        let graph = Graph::new();
        let layers = get_topological_layers(&graph);
        assert!(layers.is_empty());
    }

    #[test]
    fn test_topological_layers_single_node() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        let tensor = Box::new(Tensor::new(Type::F32, &ne));
        let tensor_ptr = &*tensor as *const Tensor as *mut Tensor;
        build_forward(&mut graph, tensor_ptr).unwrap();

        let layers = get_topological_layers(&graph);
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].len(), 1);
    }

    #[test]
    fn test_topological_layers_dependencies() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t2 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t3 = Box::new(Tensor::new(Type::F32, &ne));

        t3.op = Op::Add;
        t3.set_src(0, &mut *t1);
        t3.set_src(1, &mut *t2);

        let t3_ptr = &*t3 as *const Tensor as *mut Tensor;
        build_forward(&mut graph, t3_ptr).unwrap();

        let layers = get_topological_layers(&graph);
        // Should have 2 layers: [t1, t2] (indep), [t3] (depends on both)
        assert_eq!(layers.len(), 2);
        // Layer 0 should have 2 independent nodes
        assert_eq!(layers[0].len(), 2);
        // Layer 1 should have the dependent node
        assert_eq!(layers[1].len(), 1);
    }

    #[test]
    fn test_topological_layers_all_independent() {
        let mut graph = Graph::new();
        let ne = [5, 0, 0, 0];

        for _ in 0..5 {
            let tensor = Box::new(Tensor::new(Type::F32, &ne));
            let ptr = &*tensor as *const Tensor as *mut Tensor;
            let node = Box::into_raw(Box::new(GraphNode::new(ptr, Op::None)));
            graph.add_node(node).unwrap();
        }

        let layers = get_topological_layers(&graph);
        // All 5 nodes are independent, so they should all be in one layer
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].len(), 5);
    }

    #[test]
    fn test_graph_compute_parallel() {
        use crate::context::Context;
        use crate::InitParams;

        let mut graph = Graph::new();

        // Create tensors with allocated data using Context
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let _t1 = ctx.new_tensor_1d(Type::F32, 10);
        let _t2 = ctx.new_tensor_1d(Type::F32, 10);
        let t3 = ctx.new_tensor_1d(Type::F32, 10);

        let t3_ptr = &t3 as *const Tensor as *mut Tensor;
        build_forward(&mut graph, t3_ptr).unwrap();

        // Graph compute should succeed
        let result = graph_compute(&mut graph, 4);
        assert!(result.is_ok());

        // Verify graph is marked unmodified
        assert!(!graph.is_modified());
    }

    #[test]
    fn test_topological_layers_many() {
        // Test with a diamond dependency pattern
        //     t1  t2
        //      \/  \/
        //      t3  t4
        //        \/ /
        //        t5
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        let mut t1 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t2 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t3 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t4 = Box::new(Tensor::new(Type::F32, &ne));
        let mut t5 = Box::new(Tensor::new(Type::F32, &ne));

        t3.op = Op::Add;
        t3.set_src(0, &mut *t1);
        t3.set_src(1, &mut *t2);

        t4.op = Op::Mul;
        t4.set_src(0, &mut *t1);
        t4.set_src(1, &mut *t2);

        t5.op = Op::Add;
        t5.set_src(0, &mut *t3);
        t5.set_src(1, &mut *t4);

        let t5_ptr = &*t5 as *const Tensor as *mut Tensor;
        build_forward(&mut graph, t5_ptr).unwrap();

        let layers = get_topological_layers(&graph);
        // Layer 0: [t1, t2] (no deps)
        // Layer 1: [t3, t4] (depend on layer 0)
        // Layer 2: [t5] (depends on layer 1)
        assert_eq!(layers.len(), 3);
        assert_eq!(layers[0].len(), 2);
        assert_eq!(layers[1].len(), 2);
        assert_eq!(layers[2].len(), 1);
    }

    #[test]
    fn test_graph_cpy() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        // Create a simple tensor and node
        let tensor = Box::new(Tensor::new(Type::F32, &ne));
        let tensor_ptr = &*tensor as *const Tensor as *mut Tensor;
        let node = Box::into_raw(Box::new(GraphNode::new(tensor_ptr, Op::None)));
        graph.add_node(node).unwrap();

        // Set node count
        graph.n_nodes = 1;

        // Copy the graph
        let mut dst_graph = Graph::new();
        graph_cpy(&mut dst_graph, &graph).unwrap();

        // Verify the copy
        assert_eq!(dst_graph.n_nodes(), 1);
        assert_eq!(dst_graph.n_threads, graph.n_threads);
    }

    #[test]
    fn test_graph_view() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];

        // Create a simple tensor and node
        let tensor = Box::new(Tensor::new(Type::F32, &ne));
        let tensor_ptr = &*tensor as *const Tensor as *mut Tensor;
        let node = Box::into_raw(Box::new(GraphNode::new(tensor_ptr, Op::None)));
        graph.add_node(node).unwrap();

        // Set node count
        graph.n_nodes = 1;

        // Create a view
        let view = graph_view(&graph, 8);

        // Verify the view
        assert_eq!(view.n_nodes(), 1);
        assert_eq!(view.n_threads, 8);
        assert_eq!(view.n_nodes_max, graph.n_nodes);
    }

    #[test]
    fn test_graph_size() {
        let graph = Graph::new();
        assert_eq!(graph_size(&graph), 0);

        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];
        let tensor = Box::new(Tensor::new(Type::F32, &ne));
        let tensor_ptr = &*tensor as *const Tensor as *mut Tensor;
        let node = Box::into_raw(Box::new(GraphNode::new(tensor_ptr, Op::None)));
        graph.add_node(node).unwrap();
        graph.n_nodes = 1;

        assert_eq!(graph_size(&graph), 1);
    }

    #[test]
    fn test_graph_mem_size() {
        let graph = Graph::new();
        assert_eq!(graph_mem_size(&graph), 0);

        let mut graph = Graph::new();
        let ne = [10, 10, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);
        let tensor_bytes = tensor.nbytes_pad();
        let tensor_ptr = Box::into_raw(Box::new(tensor));
        let node = Box::into_raw(Box::new(GraphNode::new(tensor_ptr, Op::None)));
        graph.add_node(node).unwrap();
        graph.n_nodes = 1;

        let mem_size = graph_mem_size(&graph);
        assert!(mem_size >= tensor_bytes);
    }

    #[test]
    fn test_graph_reset() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];
        let tensor = Box::new(Tensor::new(Type::F32, &ne));
        let tensor_ptr = &*tensor as *const Tensor as *mut Tensor;
        let node = Box::into_raw(Box::new(GraphNode::new(tensor_ptr, Op::None)));
        graph.add_node(node).unwrap();
        graph.n_nodes = 1;

        assert_eq!(graph.n_nodes(), 1);

        graph_reset(&mut graph);

        assert_eq!(graph.n_nodes(), 0);
    }

    #[test]
    fn test_graph_dup() {
        let mut graph = Graph::new();
        let ne = [10, 0, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);
        let tensor_ptr = Box::into_raw(Box::new(tensor));
        let node = Box::into_raw(Box::new(GraphNode::new(tensor_ptr, Op::None)));
        graph.add_node(node).unwrap();
        graph.n_nodes = 1;

        // Deep copy the graph
        let dup = graph_dup(&graph).unwrap();

        // Verify the duplicate
        assert_eq!(dup.n_nodes(), graph.n_nodes());
        assert_eq!(dup.n_threads, graph.n_threads);

        // Verify it's a deep copy (different nodes)
        assert!(dup.node(0).unwrap().tensor as usize != graph.node(0).unwrap().tensor as usize);
    }
}
