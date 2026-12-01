use std::env;
use std::process::Command;

fn main() {
    if env::var_os("CARGO_FEATURE_UPSCALE").is_none() {
        return;
    }

    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
    println!("cargo:rustc-link-arg=-ltorch_cuda");
    println!("cargo:rustc-link-arg=/lib/x86_64-linux-gnu/libnvidia-ml.so.1");

    let libtorch = env::var("LIBTORCH").ok().or_else(|| {
        let out = Command::new("python")
            .args([
                "-c",
                "import pathlib, torch; print((pathlib.Path(torch.__file__).parent / 'lib').resolve())",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let path = String::from_utf8(out.stdout).ok()?;
        Some(path.trim().to_string())
    });

    if let Some(libtorch) = libtorch {
        let lib = if libtorch.ends_with("/lib") {
            libtorch
        } else {
            format!("{libtorch}/lib")
        };
        println!("cargo:rustc-link-arg=-L{lib}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
    }

    let root = env::var("LIBTORCH").ok().or_else(|| {
        let out = Command::new("python")
            .args([
                "-c",
                "import pathlib, torch; print(pathlib.Path(torch.__file__).parent.resolve())",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        Some(String::from_utf8(out.stdout).ok()?.trim().to_string())
    });
    if let Some(root) = root {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++17")
            .warnings(false)
            .flag("-D_GLIBCXX_USE_CXX11_ABI=1")
            .file("src/leaky_relu.cpp");
        let include = format!("{root}/include");
        let api_include = format!("{root}/include/torch/csrc/api/include");
        if std::path::Path::new(&include).exists() {
            build.include(&include);
        }
        if std::path::Path::new(&api_include).exists() {
            build.include(&api_include);
        }
        build.compile("ee_torch_ops");
        println!("cargo:rerun-if-changed=src/leaky_relu.cpp");
    }
}
