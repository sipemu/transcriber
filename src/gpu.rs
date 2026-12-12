//! Speaker recognition on the graphics card: sherpa-onnx's GPU build with NVIDIA's CUDA 11
//! libraries, which onnxruntime needs and Arch no longer ships (it has CUDA 13). Both are
//! downloaded into the app's data folder; the app then starts itself again with them on the
//! library path, ahead of the CPU libraries next to the program.
//!
//! On an RTX 4060 this made the speaker search about 1.5 times faster (52 s instead of 76 s
//! for ten minutes): sherpa-onnx hands the graphics card one piece of audio at a time.

use std::path::PathBuf;
use std::process::Command;

use anyhow::{Context, Result, bail};

use crate::download::{data_dir, download};
use crate::tr;

const SHERPA_GPU: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.12.9/sherpa-onnx-v1.12.9-linux-x64-gpu.tar.bz2";
const SHERPA_DIR: &str = "sherpa-onnx-v1.12.9-linux-x64-gpu";

/// NVIDIA's CUDA 11 libraries from PyPI, each with the folder its library lands in and the
/// SHA256 PyPI lists for it.
const WHEELS: [(&str, &str, &str); 5] = [
    ("https://files.pythonhosted.org/packages/45/3e/84db02be49fe6d6df6e42f69fd64501c22d0f9ada9c9877f885612085d20/nvidia_cuda_runtime_cu11-11.8.89-py3-none-manylinux1_x86_64.whl", "cuda_runtime", "f587bd726eb2f7612cf77ce38a2c1e65cf23251ff49437f6161ce0d647f64f7c"),
    ("https://files.pythonhosted.org/packages/46/be/c222e33e60d28ecd496a46fc4d78ccae0ee28e1fd7dc705b6288b4cad27e/nvidia_cublas_cu11-11.11.3.6-py3-none-manylinux1_x86_64.whl", "cublas", "39fb40e8f486dd8a2ddb8fdeefe1d5b28f5b99df01c87ab3676f057a74a5a6f3"),
    ("https://files.pythonhosted.org/packages/74/79/b912a77e38e41f15a0581a59f5c3548d1ddfdda3225936fb67c342719e7a/nvidia_cufft_cu11-10.9.0.58-py3-none-manylinux1_x86_64.whl", "cufft", "222f9da70c80384632fd6035e4c3f16762d64ea7a843829cb278f98b3cb7dd81"),
    ("https://files.pythonhosted.org/packages/49/28/c47f8e2439ddbcbeae3cf74d43ed572b651d630ea72863d5357f3759eb66/nvidia_curand_cu11-10.3.0.86-py3-none-manylinux1_x86_64.whl", "curand", "ac439548c88580269a1eb6aeb602a5aed32f0dbb20809a31d9ed7d01d77f6bf5"),
    ("https://files.pythonhosted.org/packages/85/2d/3f083fcff1c302119f48e7b30a5f7b23db793f262f900943a9eb456b9e4d/nvidia_cudnn_cu11-8.9.6.50-py3-none-manylinux1_x86_64.whl", "cudnn", "319a8f7ca3d65139f1b69998595c7076ae0e4271a325e5dfde50a3ca31f55584"),
];

/// Whether this system can have it: the libraries are Linux builds.
pub const SUPPORTED: bool = cfg!(target_os = "linux");

/// About the size of all downloads, and of the unpacked libraries, for the settings.
pub const DOWNLOAD_GB: f32 = 1.5;
pub const DISK_GB: f32 = 2.7;

fn gpu_dir() -> PathBuf {
    data_dir().join("gpu")
}

/// The folders with the GPU libraries, sherpa-onnx's first.
fn lib_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![gpu_dir().join(SHERPA_DIR).join("lib")];
    dirs.extend(WHEELS.iter().map(|(_, name, _)| gpu_dir().join("nvidia").join(name).join("lib")));
    dirs
}

pub fn installed() -> bool {
    lib_dirs().iter().all(|d| d.is_dir())
}

/// Whether this process runs the speaker models on the graphics card.
pub fn active() -> bool {
    crate::diarize::provider() == "cuda"
}

/// Downloads and unpacks the libraries, reporting the fraction done.
pub fn install(mut progress: impl FnMut(f32)) -> Result<()> {
    std::fs::create_dir_all(gpu_dir())?;
    let steps = WHEELS.len() as f32 + 1.0;
    for (i, (url, name, sha)) in WHEELS.iter().enumerate() {
        if gpu_dir().join("nvidia").join(name).join("lib").is_dir() {
            continue;
        }
        let wheel = gpu_dir().join(format!("{name}.whl"));
        download(url, &wheel, Some(sha), |f| progress((i as f32 + f) / steps))?;
        // A wheel is a zip file; only its libraries are needed.
        let ok = Command::new("unzip")
            .args(["-q", "-o"])
            .arg(&wheel)
            .arg("nvidia/*")
            .arg("-d")
            .arg(gpu_dir())
            .status()
            .context(tr!("unzip konnte nicht gestartet werden", "Could not start unzip"))?
            .success();
        let _ = std::fs::remove_file(&wheel);
        if !ok {
            bail!("{}", tr!("{} konnte nicht entpackt werden", "Could not unpack {}", name));
        }
    }
    if !gpu_dir().join(SHERPA_DIR).is_dir() {
        let archive = gpu_dir().join("sherpa-gpu.tar.bz2");
        let sha = "bee43141fdf21f833e45a35cce935df7aa0413ba20abbc612294277dbc20b171";
        download(SHERPA_GPU, &archive, Some(sha), |f| progress((WHEELS.len() as f32 + f) / steps))?;
        let ok = Command::new("tar").arg("xjf").arg(&archive).arg("-C").arg(gpu_dir()).status()?.success();
        let _ = std::fs::remove_file(&archive);
        if !ok {
            bail!("{}", tr!("sherpa-onnx (GPU) konnte nicht entpackt werden", "Could not unpack sherpa-onnx (GPU)"));
        }
    }
    progress(1.0);
    Ok(())
}

/// Starts the program again with the GPU libraries when they are wanted and installed, and
/// this process does not use them yet. Returns only if it did not.
pub fn relaunch_if_wanted(wanted: bool) {
    if !SUPPORTED || !wanted || active() || !installed() {
        return;
    }
    #[cfg(unix)]
    relaunch();
}

#[cfg(unix)]
fn relaunch() {
    let Ok(program) = std::env::current_exe() else { return };
    let mut path: Vec<String> = lib_dirs().iter().map(|d| d.display().to_string()).collect();
    if let Ok(existing) = std::env::var("LD_LIBRARY_PATH") {
        path.push(existing);
    }
    use std::os::unix::process::CommandExt;
    let error = Command::new(program)
        .args(std::env::args_os().skip(1))
        .env("LD_LIBRARY_PATH", path.join(":"))
        .env("TRANSCRIBER_SHERPA_PROVIDER", "cuda")
        .exec();
    eprintln!("Neustart mit GPU-Bibliotheken fehlgeschlagen: {error}");
}
