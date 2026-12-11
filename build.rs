fn main() {
    // sherpa-onnx's shared libraries are copied next to the binary; find them there.
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
}
