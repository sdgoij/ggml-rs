// build.rs

fn main() {
    println!("cargo:rerun-if-changed=ggml/src");
    println!("cargo:rerun-if-changed=Cargo.toml");

    // Just compile the minimal set of files to get started
    // We'll use the Rust crate to handle compilation correctly
    cc::Build::new()
        .files(&[
            "ggml/src/ggml.c",
            "ggml/src/ggml.cpp",
            "ggml/src/ggml-cpu/ggml-cpu.cpp",
        ])
        .include("ggml/include")
        .include("ggml/src")
        .include("ggml/src/ggml-cpu")
        .cpp(true)
        .flag("/O2")
        .flag("/wd4244")
        .flag("/wd4267")
        .std("c++17") // Use C++17 standard
        .warnings(false)
        .flag_if_supported("/wd4244")
        .flag_if_supported("/wd4267")
        .define("GGML_VERSION", "\"0.1.0\"")
        .define("GGML_COMMIT", "\"rust-port\"")
        .compile("ggml");

    println!("cargo:rustc-link-lib=static=ggml");
}
