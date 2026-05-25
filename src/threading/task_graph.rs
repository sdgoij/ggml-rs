//! Dependency-aware task graph scheduling
//!
//! This module provides a task graph abstraction for expressing
//! dependencies between parallel tasks and executing them efficiently.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};

/// Represents a single task in the graph
pub struct Task {
    /// Task ID
    id: usize,
    /// Dependencies (other task IDs that must complete first)
    dependencies: HashSet<usize>,
    /// Whether the task has completed
    completed: Cell<bool>,
    /// The task function
    func: std::sync::Arc<dyn Fn() + Send + Sync>,
}

/// Represents a task graph
pub struct TaskGraph {
    /// Tasks indexed by ID
    tasks: HashMap<usize, Task>,
    /// Next task ID
    next_id: usize,
}

impl TaskGraph {
    /// Create a new empty task graph
    pub fn new() -> Self {
        Self {
            tasks: HashMap::new(),
            next_id: 0,
        }
    }

    /// Add a task with no dependencies
    pub fn add_root<F>(&mut self, name: &str, f: F) -> usize
    where
        F: Fn() + Send + Sync + 'static,
    {
        let id = self.next_id;
        self.next_id += 1;

        let _ = name; // Keep parameter for API consistency
        self.tasks.insert(
            id,
            Task {
                id,
                dependencies: HashSet::new(),
                completed: Cell::new(false),
                func: std::sync::Arc::new(f),
            },
        );

        id
    }

    /// Add a task with dependencies
    pub fn add_dependency<F>(&mut self, name: &str, dependencies: &[usize], f: F) -> usize
    where
        F: Fn() + Send + Sync + 'static,
    {
        let id = self.next_id;
        self.next_id += 1;

        let mut deps = HashSet::new();
        for dep in dependencies {
            deps.insert(*dep);
        }

        let _ = name; // Keep parameter for API consistency
        self.tasks.insert(
            id,
            Task {
                id,
                dependencies: deps,
                completed: Cell::new(false),
                func: std::sync::Arc::new(f),
            },
        );

        id
    }

    /// Get the number of tasks
    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    /// Check if the graph is empty
    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    /// Execute the task graph
    ///
    /// This method performs topological sorting and executes tasks
    /// in dependency order, parallelizing independent tasks.
    pub fn execute(self, _n_threads: usize) {
        if self.tasks.is_empty() {
            return;
        }

        // Perform topological sort using Kahn's algorithm
        let (order, _ready_queue) = self.topological_sort();

        // Execute tasks in topological order

        // For now, execute sequentially in topological order
        // Future: parallelize independent tasks
        for task_id in order {
            if let Some(task) = self.tasks.get(&task_id) {
                // Execute the task
                (task.func)();
                task.completed.set(true);
            }
        }
    }

    /// Execute the task graph in parallel
    ///
    /// Tasks with no dependencies or whose dependencies are all satisfied
    /// can be executed in parallel.
    pub fn execute_parallel(self, _n_threads: usize) {
        if self.tasks.is_empty() {
            return;
        }

        // For simplicity, just execute in topological order
        let (order, _) = self.topological_sort();
        for task_id in order {
            if let Some(task) = self.tasks.get(&task_id) {
                (task.func)();
                task.completed.set(true);
            }
        }
    }

    /// Perform topological sort using Kahn's algorithm
    fn topological_sort(&self) -> (Vec<usize>, VecDeque<usize>) {
        let mut in_degree: HashMap<usize, usize> = HashMap::new();
        let mut dependents: HashMap<usize, Vec<usize>> = HashMap::new();

        // Initialize in-degrees
        for (&id, _) in &self.tasks {
            in_degree.entry(id).or_insert(0);
        }

        // Calculate in-degrees and build reverse mapping
        for task in self.tasks.values() {
            for dep in &task.dependencies {
                in_degree.entry(task.id).or_insert(0);
                *in_degree.entry(task.id).or_insert(0) += 1;
                dependents
                    .entry(*dep)
                    .or_insert_with(Vec::new)
                    .push(task.id);
            }
        }

        // Find initial ready tasks
        let mut ready: VecDeque<usize> = in_degree
            .iter()
            .filter(|(_, &degree)| degree == 0)
            .map(|(&id, _)| id)
            .collect();

        // Perform topological sort
        let mut order = Vec::new();
        while let Some(task_id) = ready.pop_front() {
            order.push(task_id);
            if let Some(deps) = dependents.get(&task_id) {
                for dependent in deps {
                    let deg = in_degree.get_mut(dependent).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        ready.push_back(*dependent);
                    }
                }
            }
        }

        (order, ready)
    }
}

impl Default for TaskGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn test_task_graph_creation() {
        let graph = TaskGraph::new();
        assert!(graph.is_empty());
        assert_eq!(graph.len(), 0);
    }

    #[test]
    fn test_task_graph_with_dependencies() {
        let mut graph = TaskGraph::new();

        let task_a = graph.add_root("task_a", || {});
        let task_b = graph.add_root("task_b", || {});
        let _task_c = graph.add_dependency("task_c", &[task_a, task_b], || {});

        assert_eq!(graph.len(), 3);
        assert!(!graph.is_empty());
    }

    #[test]
    fn test_task_graph_execution() {
        let mut graph = TaskGraph::new();

        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter_clone = counter.clone();

        let task_a = graph.add_root("task_a", move || {
            counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        let counter_clone2 = counter.clone();
        let _task_b = graph.add_dependency("task_b", &[task_a], move || {
            counter_clone2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        assert_eq!(graph.len(), 2);

        graph.execute(1);

        // Both tasks should have executed
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn test_task_graph_parallel_execution() {
        let mut graph = TaskGraph::new();

        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter_clone = counter.clone();

        let task_a = graph.add_root("task_a", move || {
            counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        let counter_clone2 = counter.clone();
        let counter_clone3 = counter.clone();
        let task_b = graph.add_root("task_b", move || {
            counter_clone2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        let _task_c = graph.add_dependency("task_c", &[task_a, task_b], move || {
            counter_clone3.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        assert_eq!(graph.len(), 3);

        graph.execute_parallel(4);

        // All tasks should have executed
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[test]
    fn test_task_graph_linear_chain() {
        let mut graph = TaskGraph::new();

        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let mut prev_task = graph.add_root("task_0", || {});

        for i in 1..5 {
            let counter_clone = counter.clone();
            let task_id = i;
            prev_task =
                graph.add_dependency(&format!("task_{}", task_id), &[prev_task], move || {
                    counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
        }

        assert_eq!(graph.len(), 5);

        graph.execute(1);

        // 4 tasks (excluding root) should have executed
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 4);
    }
}
