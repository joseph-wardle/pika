//! Slang shaders, compiled by the `slangc` on `PATH` and cached.

use std::io::{Cursor, ErrorKind};
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use crate::cache;
use crate::json;

// Read at run time from the source tree, so Pika must run from a checkout.
const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");

const FLAGS: [&str; 5] = [
    "-target",
    "spirv",
    "-fvk-use-entrypoint-name",
    "-warnings-as-errors",
    "all",
];

pub struct Shader {
    pub slangc_version: String,
    pub spirv: Vec<u32>,
}

/// Pika's own shaders in `names`' order, and how many slangc compiled. Any may import any file in
/// `shaders/`, so one key covers them all.
pub fn builtins<const N: usize>(names: [&str; N]) -> Result<([Shader; N], usize), String> {
    let version = version()?;
    let mut files = std::fs::read_dir(SHADERS)
        .and_then(|d| {
            d.map(|e| e.map(|e| e.path()))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(|e| format!("cannot list {SHADERS}: {e}"))?;
    files.sort();
    let mut sources = Vec::new();
    for path in files {
        let bytes =
            std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        sources.push((
            path.file_name().unwrap().to_string_lossy().into_owned(),
            bytes,
        ));
    }
    let dir = cache::root()?.join(format!("shaders/{:016x}", key(&sources, version)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let loaded: Vec<_> = std::thread::scope(|s| {
        let threads: Vec<_> = names
            .map(|n| s.spawn(|| builtin(&dir, n)))
            .into_iter()
            .collect();
        threads.into_iter().map(|t| t.join()).collect()
    });
    let (mut shaders, mut compiled) = (Vec::with_capacity(N), 0);
    for result in loaded {
        let (spirv, fresh) = result.map_err(|_| "a shader compile panicked")??;
        compiled += usize::from(fresh);
        shaders.push(Shader {
            slangc_version: version.to_owned(),
            spirv,
        });
    }
    let Ok(shaders) = shaders.try_into() else {
        unreachable!("one shader per name")
    };
    Ok((shaders, compiled))
}

/// Lengths go in too, so moving bytes from one file to the next changes the key.
fn key(sources: &[(String, Vec<u8>)], version: &str) -> u64 {
    let flags = FLAGS.join(" ");
    let lengths: Vec<[u8; 16]> = (sources.iter())
        .map(|(name, bytes)| {
            let mut l = [0; 16];
            l[..8].copy_from_slice(&(name.len() as u64).to_le_bytes());
            l[8..].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            l
        })
        .collect();
    let mut parts: Vec<&[u8]> = vec![flags.as_bytes(), version.as_bytes()];
    for ((name, bytes), l) in sources.iter().zip(&lengths) {
        parts.extend([&l[..], name.as_bytes(), bytes]);
    }
    cache::fnv1a(&parts)
}

/// Its SPIR-V, and whether slangc ran rather than the cache answering.
fn builtin(dir: &Path, name: &str) -> Result<(Vec<u32>, bool), String> {
    let spv = dir.join(format!("{name}.spv"));
    let read = || {
        let bytes =
            std::fs::read(&spv).map_err(|e| format!("cannot read {}: {e}", spv.display()))?;
        words(&bytes, &spv.display().to_string())
    };
    let why = match read() {
        Ok(spirv) => return Ok((spirv, false)),
        Err(why) => why,
    };
    // Absent, or cut short by a write that never finished.
    if spv.exists() {
        cache::discard(&spv, &why)?;
    }
    let path = format!("{SHADERS}/{name}.slang");
    let out = dir.join(format!("{name}.{}.spv", cache::unique()));
    let mut args = vec![path.as_str(), "-o", out.to_str().unwrap()];
    args.extend(FLAGS);
    let output = slangc(&args)?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&out);
        return Err(format!(
            "slangc failed on {path}:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    std::fs::rename(&out, &spv).map_err(|e| format!("cannot write {}: {e}", spv.display()))?;
    Ok((read()?, true))
}

pub struct Compiled {
    pub shader: Shader,
    pub reflection: String,
    /// The capture's entries, which bind what `shader`'s do.
    pub capture: Shader,
    pub capture_reflection: String,
    /// slangc ran for either, rather than the cache answering.
    pub fresh: bool,
}

/// Compiles `<dir>/surface.slang` and `<dir>/capture.slang`, each keyed on every input its SPIR-V
/// depends on, so an edit to one's frame leaves the other cached.
pub fn surface(dir: &Path) -> Result<Compiled, String> {
    let version = version()?;
    let drawn = [
        "frame.slang",
        "light.slang",
        "vertex.slang",
        "view.slang",
        "geometry.slang",
    ];
    let (shader, reflection, fresh) = module(dir, "surface", &drawn, version)?;
    let furnace = [
        "furnace.slang",
        "square.slang",
        "view.slang",
        "geometry.slang",
    ];
    let (capture, capture_reflection, capture_fresh) = module(dir, "capture", &furnace, version)?;
    Ok(Compiled {
        shader,
        reflection,
        capture,
        capture_reflection,
        fresh: fresh || capture_fresh,
    })
}

/// `<dir>/<name>.slang` with `pixel.slang` and the fixed shaders it includes.
fn module(
    dir: &Path,
    name: &str,
    includes: &[&str],
    version: &str,
) -> Result<(Shader, String, bool), String> {
    let read = |file: &str| {
        std::fs::read(dir.join(file))
            .map_err(|e| format!("cannot read {}/{file}: {e}", dir.display()))
    };
    let mut sources = vec![read(&format!("{name}.slang"))?, read("pixel.slang")?];
    for include in includes {
        sources.push(fixed(include)?);
    }
    let flags = [FLAGS.join(" "), SURFACE_FLAGS.join(" ")].concat();
    let mut parts: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    parts.extend([flags.as_bytes(), version.as_bytes()]);
    let key = format!("{name}.{:016x}", cache::fnv1a(&parts));
    let spv = dir.join(format!("{key}.spv"));
    let json = dir.join(format!("{key}.json"));
    let cached = compiled(&spv, &json);
    let fresh = cached.is_err();
    let (spirv, reflection) = match cached {
        Ok(pair) => pair,
        Err(why) => {
            // Absent, or cut short by a write that never finished.
            if spv.exists() {
                cache::discard(&spv, &why)?;
            }
            compile_surface(dir, name, &key, &spv, &json)?;
            compiled(&spv, &json)?
        }
    };
    let shader = Shader {
        slangc_version: version.to_owned(),
        spirv,
    };
    Ok((shader, reflection, fresh))
}

fn compiled(spv: &Path, json: &Path) -> Result<(Vec<u32>, String), String> {
    let spirv = std::fs::read(spv).map_err(|e| format!("cannot read {}: {e}", spv.display()))?;
    let reflection = std::fs::read_to_string(json)
        .map_err(|e| format!("cannot read {}: {e}", json.display()))?;
    json::parse(&reflection).map_err(|e| format!("{}: {e}", json.display()))?;
    Ok((words(&spirv, &spv.display().to_string())?, reflection))
}

fn compile_surface(
    dir: &Path,
    name: &str,
    key: &str,
    spv: &Path,
    json: &Path,
) -> Result<(), String> {
    let path = dir.join(format!("{name}.slang"));
    // Renamed into place with the SPIR-V last, so others see a whole pair or nothing.
    let unique = cache::unique();
    let tmp = |name: &str| dir.join(format!("{key}.{unique}.{name}"));
    let (out, reflected) = (tmp("spv"), tmp("json"));
    let mut args = vec![
        path.to_str().unwrap(),
        "-I",
        SHADERS,
        "-o",
        out.to_str().unwrap(),
    ];
    args.extend(FLAGS);
    args.extend(SURFACE_FLAGS);
    args.extend(["-reflection-json", reflected.to_str().unwrap()]);
    let output = slangc(&args)?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&reflected);
        return Err(format!(
            "slangc failed on {}:\n{}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    std::fs::rename(&reflected, json)
        .and_then(|()| std::fs::rename(&out, spv))
        .map_err(|e| format!("cannot write {}: {e}", spv.display()))
}

fn fixed(name: &str) -> Result<Vec<u8>, String> {
    std::fs::read(format!("{SHADERS}/{name}"))
        .map_err(|e| format!("cannot read {SHADERS}/{name}: {e}"))
}

// The generator declares textures in its uniform block, which slangc warns about.
// bake/check.sh passes the same flags.
const SURFACE_FLAGS: [&str; 2] = ["-warnings-disable", "31106,31107"];

/// `read_spv` checks only the magic number, which a truncated entry passes before crashing the
/// driver. So this also checks that the instructions end on the last word with OpFunctionEnd.
fn words(bytes: &[u8], path: &str) -> Result<Vec<u32>, String> {
    let words = ash::util::read_spv(&mut Cursor::new(bytes))
        .map_err(|e| format!("{path} is not SPIR-V: {e}"))?;
    const HEADER: usize = 5;
    const FUNCTION_END: u32 = 56;
    let (mut at, mut last) = (HEADER, 0);
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 {
            break;
        }
        last = words[at] & 0xffff;
        at += count;
    }
    if at != words.len() || last != FUNCTION_END {
        return Err(format!("{path} is cut short"));
    }
    Ok(words)
}

fn version() -> Result<&'static str, String> {
    static VERSION: OnceLock<Result<String, String>> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            // slangc prints its version to stderr.
            slangc(&["-v"]).map(|o| String::from_utf8_lossy(&o.stderr).trim().to_owned())
        })
        .as_deref()
        .map_err(Clone::clone)
}

fn slangc(args: &[&str]) -> Result<std::process::Output, String> {
    Command::new("slangc").args(args).output().map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            "slangc is not on PATH. Install Slang 2026.9.2 \
             (https://github.com/shader-slang/slang/releases) and put its bin/ on PATH."
                .into()
        } else {
            format!("could not run slangc: {e}")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn spirv_must_be_whole() {
        // The header, then OpCapability Shader, then OpFunctionEnd.
        let module = [
            0x0723_0203,
            0x0001_0000,
            0,
            1,
            0,
            0x0002_0011,
            1,
            0x0001_0038,
        ];
        assert_eq!(words(&bytes(&module), "m").unwrap(), module);
        // Cut mid-instruction, before the last instruction, and right after the header.
        for cut in [6, 7, 5] {
            let error = words(&bytes(&module[..cut]), "m").unwrap_err();
            assert!(error.contains("cut short"), "{cut}: {error}");
        }
        assert!(words(&bytes(&module)[..30], "m").is_err());
        assert!(words(b"not spirv at all", "m").is_err());
    }

    #[test]
    fn any_edit_changes_the_key() {
        let file = |name: &str, text: &str| (name.to_owned(), text.as_bytes().to_vec());
        let sources = [file("frame.slang", "ab"), file("mesh.slang", "c")];
        let base = key(&sources, "v1");
        assert_eq!(key(&sources.clone(), "v1"), base);
        // The control: each change must give another key.
        let edited = [file("frame.slang", "ax"), file("mesh.slang", "c")];
        let moved = [file("frame.slang", "a"), file("mesh.slang", "bc")];
        let renamed = [file("frame.slang", "ab"), file("film.slang", "c")];
        for other in [&edited, &moved, &renamed] {
            assert_ne!(key(other, "v1"), base);
        }
        assert_ne!(key(&sources, "v2"), base);
    }
}
