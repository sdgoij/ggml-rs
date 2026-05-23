//! Computation graph for forward and backward passes

use crate::tensor::Tensor;
use crate::types::*;
use crate::{DEFAULT_N_THREADS, MAX_DIMS, MAX_SRC};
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
pub fn graph_compute(_graph: &mut Graph, _n_threads: usize) -> Result<(), crate::Status> {
    // TODO: Implement graph execution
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
pub fn new_graph(ctx: &crate::context::Context) -> Graph {
    Graph::new()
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
}
