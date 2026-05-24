// build.rs

fn main() {
    println!("cargo:rerun-if-changed=Cargo.toml");
    // ggml/ directory is now for reference only, not compiled
}
