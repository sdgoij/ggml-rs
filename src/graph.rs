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
