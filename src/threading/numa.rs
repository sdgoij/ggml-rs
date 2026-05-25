//! NUMA (Non-Uniform Memory Access) support
//!
//! This module provides NUMA-aware thread distribution and memory allocation
//! for improved performance on multi-socket and multi-node systems.

/// Represents a NUMA node
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumaNode {
    /// Node ID
    pub id: usize,
    /// Number of threads in this node
    pub n_threads: usize,
    /// Memory available in this node (bytes)
    pub memory_size: usize,
}

/// NUMA architecture information
pub struct NumAINfo {
    /// Number of NUMA nodes
    pub n_nodes: usize,
    /// Information about each NUMA node
    pub nodes: Vec<NumaNode>,
}

impl NumAINfo {
    /// Detect NUMA topology
    pub fn detect() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::detect_windows()
        }

        #[cfg(unix)]
        {
            Self::detect_posix()
        }

        #[cfg(not(any(target_os = "windows", unix)))]
        {
            Self::detect_default()
        }
    }

    /// Get the best NUMA node for a given thread
    pub fn get_best_node(&self, thread_id: usize) -> usize {
        if self.n_nodes == 0 {
            return 0;
        }

        // Round-robin distribution across nodes
        thread_id % self.n_nodes
    }

    /// Get the number of threads in a specific NUMA node
    pub fn node_thread_count(&self, node_id: usize) -> Option<usize> {
        self.nodes.get(node_id).map(|node| node.n_threads)
    }

    /// Find the NUMA node with the most memory
    pub fn get_largest_node(&self) -> Option<usize> {
        self.nodes
            .iter()
            .enumerate()
            .max_by_key(|(_, node)| node.memory_size)
            .map(|(id, _)| id)
    }
}

#[cfg(target_os = "windows")]
impl NumAINfo {
    /// Detect NUMA topology on Windows
    fn detect_windows() -> Self {
        // Get NUMA node association for each processor
        let n_processors = num_cpus::get();

        // For simplicity, assume all processors are in one NUMA node
        // In a real implementation, we would use Windows-specific APIs
        // like GetNumaNodeProcessorMaskEx to get detailed topology

        NumAINfo {
            n_nodes: 1,
            nodes: vec![NumaNode {
                id: 0,
                n_threads: n_processors,
                memory_size: usize::MAX, // Unknown
            }],
        }
    }
}

#[cfg(unix)]
impl NumAINfo {
    /// Detect NUMA topology on Unix-like systems
    fn detect_posix() -> Self {
        // Check if numactl is available
        if let Ok(output) = std::process::Command::new("numactl").arg("--show").output() {
            if output.status.success() {
                return Self::parse_numactl_output(&output.stdout);
            }
        }

        Self::detect_default()
    }

    /// Parse numactl --show output
    fn parse_numactl_output(output: &[u8]) -> Self {
        let content = String::from_utf8_lossy(output);
        let mut n_nodes = 0;

        // Count NUMA nodes by parsing cpulist entries
        for line in content.lines() {
            if line.contains("cpulist: 0") {
                n_nodes += 1;
            }
        }

        if n_nodes == 0 {
            return Self::detect_default();
        }

        Self {
            n_nodes,
            nodes: (0..n_nodes)
                .map(|id| NumaNode {
                    id,
                    n_threads: num_cpus::get() / n_nodes,
                    memory_size: usize::MAX,
                })
                .collect(),
        }
    }
}

impl NumAINfo {
    /// Detect default NUMA topology (single node)
    #[allow(dead_code)]
    fn detect_default() -> Self {
        let n_processors = num_cpus::get();

        NumAINfo {
            n_nodes: 1,
            nodes: vec![NumaNode {
                id: 0,
                n_threads: n_processors,
                memory_size: usize::MAX,
            }],
        }
    }
}

/// NUMA-aware thread pool that distributes threads across nodes
pub struct NumAThreadPool {
    /// NUMA information
    numa_info: NumAINfo,
    /// Number of threads per node
    #[allow(dead_code)]
    threads_per_node: usize,
}

impl NumAThreadPool {
    /// Create a new NUMA-aware thread pool
    pub fn new(threads_per_node: usize) -> Self {
        Self {
            numa_info: NumAINfo::detect(),
            threads_per_node,
        }
    }

    /// Get NUMA information
    pub fn numa_info(&self) -> &NumAINfo {
        &self.numa_info
    }

    /// Get the number of NUMA nodes
    pub fn n_nodes(&self) -> usize {
        self.numa_info.n_nodes
    }

    /// Distribute work items across NUMA nodes
    ///
    /// Returns a vector of (node_id, start_index, end_index) tuples
    pub fn distribute_work(&self, total_items: usize) -> Vec<(usize, usize, usize)> {
        if self.numa_info.n_nodes == 0 {
            return vec![(0, 0, total_items)];
        }

        let mut distributions = Vec::new();
        let items_per_node = total_items / self.numa_info.n_nodes;
        let remainder = total_items % self.numa_info.n_nodes;

        let mut start = 0;
        for node_id in 0..self.numa_info.n_nodes {
            let end = start + items_per_node + if node_id < remainder { 1 } else { 0 };
            distributions.push((node_id, start, end));
            start = end;
        }

        distributions
    }

    /// Execute a function on a specific NUMA node
    pub fn execute_on_node<F>(&self, node_id: usize, f: F)
    where
        F: FnOnce() + Send,
    {
        if node_id >= self.numa_info.n_nodes {
            return;
        }

        // In a real implementation, we would use affinity masks
        // to pin threads to specific NUMA nodes
        f();
    }
}

impl Default for NumAThreadPool {
    fn default() -> Self {
        Self::new(num_cpus::get())
    }
}

/// Get NUMA information for the system
pub fn get_numa_info() -> NumAINfo {
    NumAINfo::detect()
}

/// Get the number of NUMA nodes
pub fn get_numa_node_count() -> usize {
    get_numa_info().n_nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numa_info_detection() {
        let numa_info = NumAINfo::detect();
        assert!(numa_info.n_nodes >= 1);
        assert_eq!(numa_info.nodes.len(), numa_info.n_nodes);
    }

    #[test]
    fn test_numa_best_node() {
        let numa_info = NumAINfo::detect();

        for thread_id in 0..10 {
            let node = numa_info.get_best_node(thread_id);
            assert!(node < numa_info.n_nodes);
        }
    }

    #[test]
    fn test_numa_thread_pool_creation() {
        let pool = NumAThreadPool::new(4);
        assert!(pool.n_nodes() >= 1);
    }

    #[test]
    fn test_numa_work_distribution() {
        let pool = NumAThreadPool::new(4);
        let distributions = pool.distribute_work(100);

        let total_items: usize = distributions
            .iter()
            .map(|(_, start, end)| end - start)
            .sum();
        assert_eq!(total_items, 100);
    }

    #[test]
    fn test_numa_work_distribution_zero() {
        let pool = NumAThreadPool::new(4);
        let distributions = pool.distribute_work(0);

        if !distributions.is_empty() {
            let (_, start, end) = &distributions[0];
            assert_eq!(*start, 0);
            assert_eq!(*end, 0);
        }
    }

    #[test]
    fn test_get_numa_info() {
        let numa_info = get_numa_info();
        assert!(numa_info.n_nodes >= 1);
    }

    #[test]
    fn test_get_numa_node_count() {
        let count = get_numa_node_count();
        assert!(count >= 1);
    }
}
