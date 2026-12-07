//! Minimal YAML AST loader with anchor/alias expansion, `<<` merge-key resolution, and an O(1)
//! cached node-count cap for `workflow-permissions`.

use saphyr_parser::{Event, Parser};
use std::collections::{HashMap, HashSet};

/// The most nodes a workflow may hold once its aliases are expanded, counting the copy each anchor
/// keeps. A real workflow holds a few thousand.
const MAX_NODES: usize = 100_000;

/// A YAML node as `workflow-permissions` reads it. An alias is already replaced by the node its
/// anchor marks, and `line` is where the node starts, or for an alias where it is used. `aliased`
/// marks a mapping that an alias put there.
#[derive(Clone)]
pub(crate) enum Node {
    Scalar {
        text: String,
        line: usize,
    },
    Map {
        entries: Vec<(Node, Node)>,
        line: usize,
        aliased: bool,
        size: usize,
    },
    Seq {
        items: Vec<Node>,
        line: usize,
        size: usize,
    },
}

impl Node {
    pub(crate) fn line(&self) -> usize {
        match self {
            Node::Scalar { line, .. } | Node::Map { line, .. } | Node::Seq { line, .. } => *line,
        }
    }

    /// The node as an alias at `at` puts it.
    fn used_at(mut self, at: usize) -> Node {
        match &mut self {
            Node::Scalar { line, .. } | Node::Seq { line, .. } => *line = at,
            Node::Map { line, aliased, .. } => {
                *line = at;
                *aliased = true;
            }
        }
        self
    }

    pub(crate) fn text(&self) -> Option<&str> {
        match self {
            Node::Scalar { text, .. } => Some(text),
            _ => None,
        }
    }

    /// The mapping's key-value pairs, with the pairs a `<<` merge key brings in, each carrying the
    /// merge key's line, where it is used. A key the mapping sets itself after the `<<` overrides
    /// the same key from the merge; one set before the `<<` does not.
    pub(crate) fn members(&self) -> Vec<(&Node, &Node, Option<usize>)> {
        let Node::Map { entries, .. } = self else {
            return Vec::new();
        };
        let mut after: HashSet<&str> = HashSet::new();
        let mut out = Vec::new();
        for (k, v) in entries.iter().rev() {
            if k.text() != Some("<<") {
                after.extend(k.text());
                out.push((k, v, None));
                continue;
            }
            let merged = match v {
                Node::Seq { items, .. } => items.iter().collect(),
                other => vec![other],
            };
            for map in merged {
                out.extend(
                    map.members()
                        .into_iter()
                        .filter(|(mk, _, _)| !mk.text().is_some_and(|t| after.contains(t)))
                        .map(|(mk, mv, _)| (mk, mv, Some(k.line()))),
                );
            }
        }
        out.reverse();
        out
    }

    /// The mapping's values under `key`, each with the line to report.
    pub(crate) fn entries(&self, key: &str) -> Vec<(&Node, usize)> {
        self.members()
            .into_iter()
            .filter(|(k, _, _)| k.text() == Some(key))
            .map(|(k, v, via)| (v, via.unwrap_or(k.line())))
            .collect()
    }

    /// How many nodes the tree holds, in O(1) time.
    pub(crate) fn size(&self) -> usize {
        match self {
            Node::Scalar { .. } => 1,
            Node::Map { size, .. } | Node::Seq { size, .. } => *size,
        }
    }
}

fn past_cap(line: usize) -> (usize, String) {
    (
        line,
        format!("its anchors and aliases hold more than {MAX_NODES} nodes"),
    )
}

/// A container the loader has opened and not yet closed.
enum Open {
    Map {
        entries: Vec<(Node, Node)>,
        key: Option<Node>,
        line: usize,
        anchor: usize,
        size: usize,
    },
    Seq {
        items: Vec<Node>,
        line: usize,
        anchor: usize,
        size: usize,
    },
}

/// The first document of `text`, or the line and message of the error that stops the parser.
pub(crate) fn load(text: &str) -> Result<Option<Node>, (usize, String)> {
    let mut anchors: HashMap<usize, Node> = HashMap::new();
    let mut open: Vec<Open> = Vec::new();
    let mut nodes = 0usize;
    let mut root = None;
    let mut documents = 0;
    for event in Parser::new_from_str(text) {
        let (event, span) = event.map_err(|e| (e.marker().line(), e.info().to_owned()))?;
        let line = span.start.line();
        let (node, anchor) = match event {
            Event::Scalar(value, _, anchor, _) => (
                Node::Scalar {
                    text: value.into_owned(),
                    line,
                },
                anchor,
            ),
            Event::Alias(id) => {
                let anchored = anchors.get(&id).ok_or((line, "unknown alias".to_owned()))?;
                nodes += anchored.size();
                if nodes > MAX_NODES {
                    return Err(past_cap(line));
                }
                (anchored.clone().used_at(line), 0)
            }
            Event::MappingStart(anchor, _) => {
                open.push(Open::Map {
                    entries: Vec::new(),
                    key: None,
                    line,
                    anchor,
                    size: 1,
                });
                continue;
            }
            Event::SequenceStart(anchor, _) => {
                open.push(Open::Seq {
                    items: Vec::new(),
                    line,
                    anchor,
                    size: 1,
                });
                continue;
            }
            Event::MappingEnd | Event::SequenceEnd => match open.pop() {
                Some(Open::Map {
                    entries,
                    line,
                    anchor,
                    size,
                    ..
                }) => (
                    Node::Map {
                        entries,
                        line,
                        aliased: false,
                        size,
                    },
                    anchor,
                ),
                Some(Open::Seq {
                    items,
                    line,
                    anchor,
                    size,
                }) => (Node::Seq { items, line, size }, anchor),
                None => continue,
            },
            Event::DocumentStart(_) => {
                documents += 1;
                if documents > 1 {
                    return Err((line, "it holds more than one YAML document".to_owned()));
                }
                continue;
            }
            _ => continue,
        };
        nodes += 1;
        if anchor != 0 {
            nodes += node.size();
            if nodes > MAX_NODES {
                return Err(past_cap(line));
            }
            anchors.insert(anchor, node.clone());
        }
        let child_size = node.size();
        match open.last_mut() {
            Some(Open::Map {
                entries, key, size, ..
            }) => match key.take() {
                Some(k) => {
                    *size += k.size() + child_size;
                    entries.push((k, node));
                }
                None => *key = Some(node),
            },
            Some(Open::Seq { items, size, .. }) => {
                *size += child_size;
                items.push(node);
            }
            None => root = Some(node),
        }
    }
    Ok(root)
}
