//! GGUF (GPT-Generated Unified Format) module
//!
//! GGUF is the model file format used by llama.cpp and related projects.
//! This module provides reading and writing support for GGUF files.

pub mod reader;
pub mod types;
pub mod writer;

pub use reader::GgufReader;
pub use types::*;
pub use writer::GgufWriter;
