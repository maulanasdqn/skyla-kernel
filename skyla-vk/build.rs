use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

/// glslc from GLSLC, from the Vulkan SDK, or from PATH.
fn glslc() -> PathBuf {
    if let Ok(p) = env::var("GLSLC") {
        return p.into();
    }
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        for p in [
            Path::new(&sdk).join("Bin").join("glslc.exe"),
            Path::new(&sdk).join("bin").join("glslc"),
        ] {
            if p.exists() {
                return p;
            }
        }
    }
    "glslc".into()
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let mut shaders: Vec<_> = fs::read_dir(dir)
        .expect("reading shaders/")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "comp"))
        .collect();
    shaders.sort();

    let glslc = glslc();
    let mut table = String::from("pub fn spirv(name: &str) -> Option<&'static [u8]> {\n    match name {\n");
    for src in &shaders {
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let spv = out.join(format!("{stem}.spv"));
        let status = Command::new(&glslc)
            .args(["--target-env=vulkan1.1", "-O", "-I"])
            .arg(dir)
            .arg(src)
            .arg("-o")
            .arg(&spv)
            .status()
            .unwrap_or_else(|e| panic!("running {}: {e} (install shaderc, or set GLSLC)", glslc.display()));
        assert!(status.success(), "glslc failed on {}", src.display());
        table.push_str(&format!(
            "        {stem:?} => Some(include_bytes!({:?})),\n",
            spv.display().to_string()
        ));
    }
    table.push_str("        _ => None,\n    }\n}\n");
    fs::write(out.join("shaders.rs"), table).unwrap();
}
