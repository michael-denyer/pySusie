use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::node::{Case, List, Message, Node, TraceRecord, Value};

const FORMAT: &str = "susie-golden";
const FORMAT_VERSION: u32 = 1;

/// The largest leaf file the loader reads, 4 GiB. A shape that needs more is refused before its
/// file is opened.
pub const MAX_LEAF_BYTES: u64 = 1 << 32;

/// The largest manifest the loader reads, 1 GiB.
pub const MAX_MANIFEST_BYTES: u64 = 1 << 30;

#[derive(Debug)]
pub enum LoadError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Json(serde_json::Error),
    Format(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            LoadError::Json(e) => write!(f, "manifest.json: {e}"),
            LoadError::Format(msg) => write!(f, "golden format: {msg}"),
        }
    }
}

impl std::error::Error for LoadError {}

fn format_error(msg: impl Into<String>) -> LoadError {
    LoadError::Format(msg.into())
}

/// Where a case's leaf files come from.
pub trait LeafSource {
    /// Returns the bytes of leaf `file`, which its shape says holds `len` bytes. A source that can
    /// see a file's size before reading it refuses any other size unread.
    fn read(&self, file: &str, len: usize) -> Result<Vec<u8>, LoadError>;
}

/// Leaf files in a case directory. Rejects any name that is not a plain file name, and any file
/// that is not a regular file of the expected size.
pub struct DirSource(pub PathBuf);

impl LeafSource for DirSource {
    fn read(&self, file: &str, len: usize) -> Result<Vec<u8>, LoadError> {
        check_file_name(file)?;
        let path = self.0.join(file);
        let (handle, size) = open_regular(&path)?;
        if size != len as u64 {
            return Err(format_error(format!(
                "{file} holds {size} bytes, its shape needs {len}"
            )));
        }
        read_exactly(handle, size, &path)
    }
}

/// Leaf files held in memory, for tests and fuzzing. `fallback`, when set, is returned for any
/// valid name not in `files`.
#[derive(Default)]
pub struct MemorySource {
    pub files: HashMap<String, Vec<u8>>,
    pub fallback: Option<Vec<u8>>,
}

impl LeafSource for MemorySource {
    fn read(&self, file: &str, _len: usize) -> Result<Vec<u8>, LoadError> {
        check_file_name(file)?;
        self.files
            .get(file)
            .or(self.fallback.as_ref())
            .cloned()
            .ok_or_else(|| format_error(format!("leaf file {file:?} is missing")))
    }
}

fn check_file_name(file: &str) -> Result<(), LoadError> {
    let plain = !file.is_empty()
        && file != "."
        && file != ".."
        && !file.contains(['/', '\\', '\0'])
        && file != "manifest.json";
    if plain {
        Ok(())
    } else {
        Err(format_error(format!(
            "leaf file name {file:?} is not a plain file name"
        )))
    }
}

/// Reads `<dir>/manifest.json` and the leaf files it names.
pub fn load_case(dir: &Path) -> Result<Case, LoadError> {
    let manifest = read_manifest(dir)?;
    parse_case(&manifest, &DirSource(dir.to_path_buf()))
}

/// Reads `<dir>/manifest.json`, refusing it unread when it is not a regular file or holds more
/// than [`MAX_MANIFEST_BYTES`].
pub fn read_manifest(dir: &Path) -> Result<String, LoadError> {
    let path = dir.join("manifest.json");
    let (handle, size) = open_regular(&path)?;
    if size > MAX_MANIFEST_BYTES {
        return Err(format_error(format!(
            "manifest.json holds {size} bytes, over the {MAX_MANIFEST_BYTES} byte limit"
        )));
    }
    let bytes = read_exactly(handle, size, &path)?;
    String::from_utf8(bytes).map_err(|e| LoadError::Io {
        path,
        source: io::Error::new(io::ErrorKind::InvalidData, e),
    })
}

// Opens `path` only when it is a regular file, and returns the file with its size. On unix a
// symbolic link is never followed, and a pipe or device is never opened unless it replaces the path
// between the check and the open, and then it is opened without blocking and refused. Elsewhere the
// open follows a link or blocks on a pipe that replaced the path after the check.
fn open_regular(path: &Path) -> Result<(File, u64), LoadError> {
    let io_error = |source| LoadError::Io {
        path: path.to_path_buf(),
        source,
    };
    let refuse = |why: &str| io_error(io::Error::new(io::ErrorKind::InvalidInput, why));
    let meta = fs::symlink_metadata(path).map_err(io_error)?;
    if meta.file_type().is_symlink() {
        return Err(refuse("is a symbolic link"));
    }
    if !meta.is_file() {
        return Err(refuse("is not a regular file"));
    }
    let file = open_unfollowed(path).map_err(io_error)?;
    // The path can be replaced between the check and the open, so check what was opened.
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() {
        return Err(refuse("is not a regular file"));
    }
    Ok((file, meta.len()))
}

#[cfg(unix)]
fn open_unfollowed(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    // O_NONBLOCK has no effect on a regular file; on a pipe it makes the open return at once.
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

#[cfg(not(unix))]
fn open_unfollowed(path: &Path) -> io::Result<File> {
    File::open(path)
}

// Reads all `size` bytes of `file` and refuses a file that grew or shrank since its size was taken.
fn read_exactly(file: File, size: u64, path: &Path) -> Result<Vec<u8>, LoadError> {
    let io_error = |source| LoadError::Io {
        path: path.to_path_buf(),
        source,
    };
    let (bytes, more) = read_reserved(file, size).map_err(io_error)?;
    if more || bytes.len() as u64 != size {
        return Err(io_error(io::Error::new(
            io::ErrorKind::InvalidData,
            "changed size while it was read",
        )));
    }
    Ok(bytes)
}

// Reads up to `size` bytes into a buffer reserved up front, so a failed allocation is an error,
// and says whether `reader` held more.
fn read_reserved(mut reader: impl Read, size: u64) -> io::Result<(Vec<u8>, bool)> {
    let len = usize::try_from(size).map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
    // A limit of exactly `size` lets read_to_end stop at a full buffer rather than grow it to look
    // for more, which a one-byte read does instead.
    reader.by_ref().take(size).read_to_end(&mut bytes)?;
    let more = reader.read(&mut [0u8; 1])? > 0;
    Ok((bytes, more))
}

/// Parses a manifest, reading its leaves from `source`.
pub fn parse_case(manifest: &str, source: &dyn LeafSource) -> Result<Case, LoadError> {
    let raw: RawManifest = serde_json::from_str(manifest).map_err(LoadError::Json)?;
    if raw.format != FORMAT {
        return Err(format_error(format!(
            "format is {:?}, expected {FORMAT:?}",
            raw.format
        )));
    }
    if raw.format_version != FORMAT_VERSION {
        return Err(format_error(format!(
            "format_version {} is not supported; this reader knows {FORMAT_VERSION}",
            raw.format_version
        )));
    }
    let trace = raw
        .trace
        .into_iter()
        .map(|r| {
            Ok(TraceRecord {
                iter: r.iter,
                l: r.l,
                fields: resolve(r.fields, source)?,
            })
        })
        .collect::<Result<_, LoadError>>()?;
    Ok(Case {
        case_id: raw.case_id,
        call: raw.call,
        seed: raw.seed,
        oracle: raw.oracle,
        inputs: resolve(raw.inputs, source)?,
        output: resolve(raw.output, source)?,
        messages: raw.messages,
        trace,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    format: String,
    format_version: u32,
    case_id: String,
    call: String,
    // Required, though it may be null: a manifest without the key is malformed.
    #[serde(deserialize_with = "Option::deserialize")]
    seed: Option<i64>,
    oracle: serde_json::Value,
    inputs: RawNode,
    output: RawNode,
    messages: Vec<Message>,
    trace: Vec<RawTrace>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTrace {
    iter: u32,
    l: u32,
    fields: RawNode,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum RawNode {
    Null {
        attrs: Option<Box<RawNode>>,
    },
    F64 {
        shape: Vec<usize>,
        file: String,
        attrs: Option<Box<RawNode>>,
    },
    I32 {
        shape: Vec<usize>,
        file: String,
        attrs: Option<Box<RawNode>>,
    },
    Lgl {
        shape: Vec<usize>,
        file: String,
        attrs: Option<Box<RawNode>>,
    },
    Str {
        shape: Vec<usize>,
        values: Vec<Option<String>>,
        attrs: Option<Box<RawNode>>,
    },
    List {
        names: Option<Vec<Option<String>>>,
        items: Vec<RawNode>,
        attrs: Option<Box<RawNode>>,
    },
}

fn resolve(raw: RawNode, source: &dyn LeafSource) -> Result<Node, LoadError> {
    let (value, attrs) = match raw {
        RawNode::Null { attrs } => (Value::Null, attrs),
        RawNode::F64 { shape, file, attrs } => {
            let bytes = leaf_bytes(source, &file, &shape, "f64", 8)?;
            let data = bytes
                .chunks_exact(8)
                .map(|c| f64::from_bits(u64::from_le_bytes(c.try_into().expect("8-byte chunk"))))
                .collect();
            (Value::F64 { shape, data }, attrs)
        }
        RawNode::I32 { shape, file, attrs } => {
            let data = read_i32(source, &file, &shape, "i32")?;
            (Value::I32 { shape, data }, attrs)
        }
        RawNode::Lgl { shape, file, attrs } => {
            let data = read_i32(source, &file, &shape, "lgl")?;
            if let Some(bad) = data
                .iter()
                .find(|v| !matches!(**v, 0 | 1 | crate::R_NA_INT))
            {
                return Err(format_error(format!(
                    "{file}: logical value {bad} is not 0, 1 or NA"
                )));
            }
            (Value::Lgl { shape, data }, attrs)
        }
        RawNode::Str {
            shape,
            values,
            attrs,
        } => {
            let expected = element_count(&shape)?;
            if values.len() != expected {
                return Err(format_error(format!(
                    "str node has {} values for shape {shape:?}",
                    values.len()
                )));
            }
            (Value::Str { shape, values }, attrs)
        }
        RawNode::List {
            names,
            items,
            attrs,
        } => {
            if let Some(n) = &names
                && n.len() != items.len()
            {
                return Err(format_error(format!(
                    "list has {} names for {} items",
                    n.len(),
                    items.len()
                )));
            }
            let items = items
                .into_iter()
                .map(|item| resolve(item, source))
                .collect::<Result<_, _>>()?;
            (Value::List(List { names, items }), attrs)
        }
    };
    let attrs = match attrs {
        None => None,
        Some(raw_attrs) => match resolve(*raw_attrs, source)? {
            Node {
                value: Value::List(list),
                attrs: None,
            } if list.names.is_some() => {
                if let Some(name) = list.duplicate_names().first() {
                    let name = name.as_ref().map_or("NA".into(), |n| format!("{n:?}"));
                    return Err(format_error(format!("attribute {name} appears twice")));
                }
                Some(list)
            }
            Node { attrs: Some(_), .. } => {
                return Err(format_error("an attrs list cannot carry attrs of its own"));
            }
            other => {
                return Err(format_error(format!(
                    "attrs must be a named list, found {}",
                    other.value.kind()
                )));
            }
        },
    };
    Ok(Node { value, attrs })
}

fn element_count(shape: &[usize]) -> Result<usize, LoadError> {
    if shape.is_empty() {
        return Err(format_error(
            "shape [] has no dimensions; a length-n vector is [n]",
        ));
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format_error(format!("shape {shape:?} overflows")))
}

fn leaf_bytes(
    source: &dyn LeafSource,
    file: &str,
    shape: &[usize],
    ext: &str,
    width: usize,
) -> Result<Vec<u8>, LoadError> {
    if file.rsplit_once('.').map(|(_, e)| e) != Some(ext) {
        return Err(format_error(format!("{file} is not a .{ext} file")));
    }
    let expected = element_count(shape)?
        .checked_mul(width)
        .ok_or_else(|| format_error(format!("shape {shape:?} overflows")))?;
    if expected as u64 > MAX_LEAF_BYTES {
        return Err(format_error(format!(
            "{file}: shape {shape:?} needs {expected} bytes, over the {MAX_LEAF_BYTES} byte limit"
        )));
    }
    let bytes = source.read(file, expected)?;
    if bytes.len() != expected {
        return Err(format_error(format!(
            "{file} holds {} bytes, shape {shape:?} needs {expected}",
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn read_i32(
    source: &dyn LeafSource,
    file: &str,
    shape: &[usize],
    ext: &str,
) -> Result<Vec<i32>, LoadError> {
    let bytes = leaf_bytes(source, file, shape, ext, 4)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("4-byte chunk")))
        .collect())
}

/// Unpacks a case packed into one byte string, the layout the fuzz target and its seeds use:
/// the manifest, a NUL byte, then one chunk per distinct leaf file name in the manifest, in sorted
/// order, each a little-endian `u32` length followed by that many bytes. A missing or short chunk
/// leaves the file absent. Any input unpacks to something; whether it loads is `parse_case`'s call.
pub fn unpack_bundle(data: &[u8]) -> (String, MemorySource) {
    let split = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    let manifest = String::from_utf8_lossy(&data[..split]).into_owned();
    let mut names = Vec::new();
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(&manifest) {
        for node in [&json["inputs"], &json["output"]] {
            collect_files(node, &mut names);
        }
        if let Some(trace) = json["trace"].as_array() {
            for record in trace {
                collect_files(&record["fields"], &mut names);
            }
        }
    }
    names.sort();
    names.dedup();
    let mut rest = data.get(split + 1..).unwrap_or_default();
    let mut files = HashMap::new();
    for name in names {
        let Some((len, tail)) = rest.split_first_chunk::<4>() else {
            break;
        };
        let len = u32::from_le_bytes(*len) as usize;
        let Some((chunk, tail)) = tail.split_at_checked(len) else {
            break;
        };
        files.insert(name, chunk.to_vec());
        rest = tail;
    }
    (
        manifest,
        MemorySource {
            files,
            fallback: None,
        },
    )
}

fn collect_files(json: &serde_json::Value, out: &mut Vec<String>) {
    match json {
        serde_json::Value::Object(map) => {
            for (key, value) in map {
                match (key.as_str(), value) {
                    ("file", serde_json::Value::String(name)) => out.push(name.clone()),
                    _ => collect_files(value, out),
                }
            }
        }
        serde_json::Value::Array(items) => items.iter().for_each(|v| collect_files(v, out)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::read_reserved;

    #[test]
    fn a_reader_longer_than_its_size_is_reported_without_growing_the_buffer() {
        let data = [7u8; 1000];
        let (bytes, more) = read_reserved(&data[..], 999).unwrap();
        assert!(more);
        assert_eq!((bytes.len(), bytes.capacity()), (999, 999));

        let (bytes, more) = read_reserved(&data[..], 1000).unwrap();
        assert!(!more);
        assert_eq!((bytes.len(), bytes.capacity()), (1000, 1000));

        let (bytes, more) = read_reserved(&data[..10], 20).unwrap();
        assert!(!more);
        assert_eq!(bytes.len(), 10);
    }
}
