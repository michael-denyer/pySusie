//! Pure constructors and typed accessors for [`Node`] values, shared by tests and harnesses.

use crate::node::{List, Node, R_NA_INT, Value};

impl Node {
    /// An R `NULL` node with no attributes.
    pub fn null() -> Self {
        Node::new(Value::Null)
    }

    /// A 1-D double vector node.
    pub fn f64_vec(data: Vec<f64>) -> Self {
        let len = data.len();
        Node::new(Value::F64 {
            shape: vec![len],
            data,
        })
    }

    /// A scalar double node (length-1 vector).
    pub fn f64_scalar(value: f64) -> Self {
        Self::f64_vec(vec![value])
    }

    /// A 2-D column-major double matrix node.
    pub fn f64_matrix(nrow: usize, ncol: usize, data: Vec<f64>) -> Self {
        debug_assert_eq!(nrow * ncol, data.len());
        Node::new(Value::F64 {
            shape: vec![nrow, ncol],
            data,
        })
    }

    /// A 1-D integer vector node.
    pub fn i32_vec(data: Vec<i32>) -> Self {
        let len = data.len();
        Node::new(Value::I32 {
            shape: vec![len],
            data,
        })
    }

    /// A scalar integer node (length-1 vector).
    pub fn i32_scalar(value: i32) -> Self {
        Self::i32_vec(vec![value])
    }

    /// A 1-D logical vector node (`0`, `1`, or [`crate::R_NA_INT`]).
    pub fn lgl_vec(data: Vec<i32>) -> Self {
        let len = data.len();
        Node::new(Value::Lgl {
            shape: vec![len],
            data,
        })
    }

    /// A scalar logical node (length-1 vector).
    pub fn lgl_scalar(value: bool) -> Self {
        Self::lgl_vec(vec![i32::from(value)])
    }

    /// A 1-D logical vector node with all non-NA entries.
    pub fn lgl_bools(values: impl IntoIterator<Item = bool>) -> Self {
        Self::lgl_vec(values.into_iter().map(i32::from).collect())
    }

    /// A 1-D logical vector node where `None` is R's `NA`.
    pub fn lgl_opt_vec(values: impl IntoIterator<Item = Option<bool>>) -> Self {
        Self::lgl_vec(
            values
                .into_iter()
                .map(|v| v.map_or(R_NA_INT, i32::from))
                .collect(),
        )
    }

    /// A 1-D character vector node.
    pub fn str_vec(values: Vec<Option<String>>) -> Self {
        let len = values.len();
        Node::new(Value::Str {
            shape: vec![len],
            values,
        })
    }

    /// A 1-D character vector node with all non-NA entries.
    pub fn strs(values: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::str_vec(values.into_iter().map(|s| Some(s.into())).collect())
    }

    /// A scalar character node (length-1 vector).
    pub fn str_scalar(value: impl Into<String>) -> Self {
        Self::str_vec(vec![Some(value.into())])
    }

    /// A named R list node.
    pub fn named_list(fields: Vec<(String, Node)>) -> Self {
        let mut names = Vec::with_capacity(fields.len());
        let mut items = Vec::with_capacity(fields.len());
        for (name, item) in fields {
            names.push(Some(name));
            items.push(item);
        }
        Node::new(Value::List(List {
            names: Some(names),
            items,
        }))
    }

    /// An unnamed R list node.
    pub fn unnamed_list(items: Vec<Node>) -> Self {
        Node::new(Value::List(List { names: None, items }))
    }

    /// Attaches named R attributes to this node.
    pub fn with_attrs(mut self, attrs: Vec<(String, Node)>) -> Self {
        if attrs.is_empty() {
            self.attrs = None;
        } else {
            let mut names = Vec::with_capacity(attrs.len());
            let mut items = Vec::with_capacity(attrs.len());
            for (name, item) in attrs {
                names.push(Some(name));
                items.push(item);
            }
            self.attrs = Some(List {
                names: Some(names),
                items,
            });
        }
        self
    }

    /// Attaches a `names` attribute to this node.
    pub fn with_names(self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.with_attrs(vec![("names".into(), Node::strs(names))])
    }

    /// Attaches a `class` attribute to this node.
    pub fn with_class(self, class: impl Into<String>) -> Self {
        self.with_attrs(vec![("class".into(), Node::str_scalar(class))])
    }

    /// An R `data.frame` with custom `row.names`.
    pub fn data_frame_with_row_names(columns: Vec<(String, Node)>, row_names: Node) -> Self {
        Self::named_list(columns).with_attrs(vec![
            ("row.names".into(), row_names),
            ("class".into(), Node::str_scalar("data.frame")),
        ])
    }

    /// An R `data.frame` with compact integer `row.names` (`1..=nrows`).
    pub fn data_frame(columns: Vec<(String, Node)>, nrows: usize) -> Self {
        Self::data_frame_with_row_names(columns, Node::i32_vec((1..=nrows as i32).collect()))
    }

    pub fn is_null(&self) -> bool {
        matches!(self.value, Value::Null)
    }

    pub fn shape(&self) -> Option<&[usize]> {
        self.value.shape()
    }

    pub fn as_f64s(&self) -> Option<&[f64]> {
        match &self.value {
            Value::F64 { data, .. } => Some(data),
            _ => None,
        }
    }

    pub fn as_f64s_mut(&mut self) -> Option<&mut Vec<f64>> {
        match &mut self.value {
            Value::F64 { data, .. } => Some(data),
            _ => None,
        }
    }

    /// Mutable lookup of a named field when this node is a named list.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Node> {
        let Value::List(list) = &mut self.value else {
            return None;
        };
        let index = list
            .names
            .as_ref()?
            .iter()
            .position(|n| n.as_deref() == Some(name))?;
        list.items.get_mut(index)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self.as_f64s()? {
            [v] => Some(*v),
            _ => None,
        }
    }

    pub fn as_i32s(&self) -> Option<&[i32]> {
        match &self.value {
            Value::I32 { data, .. } => Some(data),
            _ => None,
        }
    }

    pub fn as_lgls(&self) -> Option<&[i32]> {
        match &self.value {
            Value::Lgl { data, .. } => Some(data),
            _ => None,
        }
    }

    pub fn as_strs(&self) -> Option<&[Option<String>]> {
        match &self.value {
            Value::Str { values, .. } => Some(values),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&List> {
        match &self.value {
            Value::List(list) => Some(list),
            _ => None,
        }
    }

    /// The `i`-th item when this node is a list.
    pub fn item(&self, i: usize) -> Option<&Node> {
        self.as_list()?.items.get(i)
    }
}
