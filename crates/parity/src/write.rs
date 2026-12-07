use std::fs;
use std::io;
use std::path::Path;

use serde_json::{Map, Value as Json, json};

use crate::node::{Case, List, Node, Value};

/// Writes `case` to `dir` in golden format v1, so a Rust result can be checked with the same
/// reader and comparator as an oracle case.
pub fn write_case(dir: &Path, case: &Case) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let mut writer = Writer { dir, next: 0 };
    let trace = case
        .trace
        .iter()
        .map(|r| Ok(json!({"iter": r.iter, "l": r.l, "fields": writer.node(&r.fields)?})))
        .collect::<io::Result<Vec<_>>>()?;
    let manifest = json!({
        "format": "susie-golden",
        "format_version": 1,
        "case_id": case.case_id,
        "call": case.call,
        "seed": case.seed,
        "oracle": case.oracle,
        "inputs": writer.node(&case.inputs)?,
        "output": writer.node(&case.output)?,
        "messages": case.messages,
        "trace": trace,
    });
    let text = serde_json::to_string_pretty(&manifest).map_err(io::Error::other)?;
    fs::write(dir.join("manifest.json"), text)
}

struct Writer<'a> {
    dir: &'a Path,
    next: usize,
}

impl Writer<'_> {
    fn node(&mut self, node: &Node) -> io::Result<Json> {
        let mut obj = match &node.value {
            Value::Null => kind("null"),
            Value::F64 { shape, data } => {
                let bytes = data
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                self.leaf("f64", shape, bytes)?
            }
            Value::I32 { shape, data } => self.leaf("i32", shape, int_bytes(data))?,
            Value::Lgl { shape, data } => self.leaf("lgl", shape, int_bytes(data))?,
            Value::Str { shape, values } => {
                let mut obj = kind("str");
                obj.insert("shape".into(), json!(shape));
                obj.insert("values".into(), json!(values));
                obj
            }
            Value::List(list) => self.list(list)?,
        };
        if let Some(attrs) = &node.attrs {
            obj.insert("attrs".into(), Json::Object(self.list(attrs)?));
        }
        Ok(Json::Object(obj))
    }

    fn list(&mut self, list: &List) -> io::Result<Map<String, Json>> {
        let mut obj = kind("list");
        if let Some(names) = &list.names {
            obj.insert("names".into(), json!(names));
        }
        let items = list
            .items
            .iter()
            .map(|item| self.node(item))
            .collect::<io::Result<Vec<_>>>()?;
        obj.insert("items".into(), Json::Array(items));
        Ok(obj)
    }

    fn leaf(
        &mut self,
        ext: &str,
        shape: &[usize],
        bytes: Vec<u8>,
    ) -> io::Result<Map<String, Json>> {
        self.next += 1;
        let file = format!("v{:04}.{ext}", self.next);
        fs::write(self.dir.join(&file), bytes)?;
        let mut obj = kind(ext);
        obj.insert("shape".into(), json!(shape));
        obj.insert("file".into(), json!(file));
        Ok(obj)
    }
}

fn kind(name: &str) -> Map<String, Json> {
    let mut obj = Map::new();
    obj.insert("kind".into(), json!(name));
    obj
}

fn int_bytes(data: &[i32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
