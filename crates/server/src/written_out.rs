//! How much llguidance writes out for a JSON schema whose references stand beside other keywords.
//!
//! A reference alone is one rule of the grammar, however often it is used. Beside other keywords, or beside another reference
//! in `allOf`, llguidance joins its definition with them and writes the result out, once for each place and for each pair of
//! options (json/schema.rs `intersect`). Definitions that refer to each other so make a schema of a few hundred bytes stand for
//! any amount. llguidance limits this for one schema, and a forced call has one schema for each parameter. [`steps`] does
//! the same joins on the bare shape of a schema and counts them.
//!
//! The estimate is work too, for each parameter anew: each look and each step takes one from the request's count.

use std::collections::HashMap;
use std::rc::Rc;

use serde_json::Value;

use crate::work::spend;

/// llguidance's own limit for one schema (`SchemaBuilderOptions::max_size`). It refuses a schema behind it.
const MOST: u64 = 50_000;
/// What the `n` named values of an object cost beyond themselves. One takes llguidance about five times as long as an
/// option, and an object with very many takes time with their square (measured with llguidance 1.9.1: 1,000 names 0.07 s,
/// 3,000 names 0.5 s, 6,000 names 2.3 s).
fn names(n: usize) -> usize {
    4 * n + n * n / 100
}

/// How deep joins and definitions may stand inside one another here. llguidance ends a join at 128.
const MAX_DEPTH: usize = 192;

/// How many schemas, keywords, options, listed values and type names are looked at for one schema, with one more for each 32
/// bytes of a reference. A schema that a request may hold has
/// fewer, unless it says the same many times over: with type names that a list repeats, or a reference written in many ways.
const MAX_VISITS: usize = 300_000;

/// Keywords that say nothing about a value (json/schema.rs `META_AND_ANNOTATIONS`). `x-guidance` is taken out before.
const SAYS_NOTHING: [&str; 16] = [
    "$anchor", "$defs", "definitions", "$schema", "$id", "id", "$comment", "title", "description", "default", "readOnly", "writeOnly", "examples", "contentMediaType",
    "contentEncoding", "x-guidance",
];
const TYPES: [&str; 6] = ["null", "boolean", "number", "string", "array", "object"];

/// The shape of a schema as llguidance holds it: what decides how many joins follow.
#[derive(Clone)]
enum Shape<'a> {
    Any,
    Never,
    Ref(&'a str),
    Options(Vec<Shape<'a>>),
    /// null, a boolean, a number or a string
    Plain(char),
    Array(Vec<Shape<'a>>, Option<Box<Shape<'a>>>),
    Object(Vec<(&'a str, Shape<'a>)>, Option<Box<Shape<'a>>>),
}
use Shape::*;

struct Count<'a> {
    root: &'a Value,
    /// The shapes of the definitions met so far. None: it is being read.
    made: HashMap<&'a str, Option<Rc<Shape<'a>>>>,
    /// References that stand alone: their definitions are read last, each once.
    later: Vec<&'a str>,
    depth: usize,
    /// What was looked at so far, at most [`MAX_VISITS`].
    visits: usize,
    /// The steps that read a schema.
    read: u64,
    /// The steps of the joins before the first one with a definition: the schema says itself what they join.
    plain: u64,
    /// The steps of the joins since then. None: no definition was joined with anything yet.
    joined: Option<u64>,
}

/// The steps that llguidance needs for `schema`, at most its own limit each: those for what stands there, and those for
/// joining definitions.
pub(crate) fn steps(schema: &Value) -> (u64, u64) {
    let mut count = Count { root: schema, made: HashMap::new(), later: Vec::new(), depth: 0, visits: 0, read: 0, plain: 0, joined: None };
    let whole = count.all(schema).is_some();
    // What the count did not reach can join definitions, where there is a reference at all.
    let joined = if whole || (count.joined.is_none() && !refers(schema)) { count.joined.unwrap_or(0) } else { MOST };
    ((count.read + count.plain).min(MOST), joined)
}

/// Whether a reference stands anywhere in `v`.
fn refers(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.iter().any(refers),
        Value::Object(o) => o.contains_key("$ref") || o.values().any(refers),
        _ => false,
    }
}

impl<'a> Count<'a> {
    fn all(&mut self, schema: &'a Value) -> Option<()> {
        self.read(schema)?;
        while let Some(reference) = self.later.pop() {
            self.definition(reference)?;
        }
        Some(())
    }

    /// `n` steps of a join. None: the limit is reached.
    fn step(&mut self, n: usize) -> Option<()> {
        let steps = self.joined.as_mut().unwrap_or(&mut self.plain);
        *steps = steps.saturating_add(n as u64);
        (*steps < MOST && spend(n)).then_some(())
    }

    /// Before each look at something, and so before each call of [`Self::read`]: `n` more. None: the limit is reached.
    fn visit(&mut self, n: usize) -> Option<()> {
        self.visits = self.visits.saturating_add(n);
        (self.visits < MAX_VISITS && spend(n)).then_some(())
    }

    fn reads(&mut self, n: usize) {
        self.read = self.read.saturating_add(n as u64);
    }

    /// One level further in; `work` is done there.
    fn deeper<T>(&mut self, work: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        if self.depth == MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let result = work(self);
        self.depth -= 1;
        result
    }

    fn definition(&mut self, reference: &'a str) -> Option<Rc<Shape<'a>>> {
        self.visit(1 + reference.len() / 32)?;
        if let Some(made) = self.made.get(reference) {
            // A definition joined with itself: llguidance refuses the schema there.
            return Some(made.clone().unwrap_or_else(|| Rc::new(Never)));
        }
        self.made.insert(reference, None);
        let shape = match crate::grammar::limits::resolve_ref(self.root, reference) {
            Some(target) => self.deeper(|c| c.read(target))?,
            None => Never,
        };
        let shape = Rc::new(shape);
        self.made.insert(reference, Some(shape.clone()));
        Some(shape)
    }

    /// The shape of `schema` (json/schema.rs `compile_contents_map`).
    fn read(&mut self, schema: &'a Value) -> Option<Shape<'a>> {
        self.visit(1 + schema.as_object().map_or(0, |o| o.len()))?;
        self.reads(1);
        let Value::Object(o) = schema else { return Some(if schema == &Value::Bool(false) { Never } else { Any }) };
        let mut whole = Any;
        // Keywords without a place of their own are one part; its place among the others changes the count by little.
        let own = |k: &str| !SAYS_NOTHING.contains(&k) && !["const", "enum", "allOf", "anyOf", "oneOf", "$ref"].contains(&k);
        if o.keys().any(|k| own(k)) {
            whole = self.deeper(|c| c.types(schema))?;
        }
        for (key, value) in o {
            let list = || value.as_array().into_iter().flatten();
            whole = match key.as_str() {
                "const" => {
                    self.reads(1);
                    self.join(whole, plain(value))?
                }
                "enum" => {
                    self.visit(list().count())?;
                    self.reads(list().count());
                    self.join(whole, Options(list().map(plain).collect()))?
                }
                "allOf" => {
                    for part in list() {
                        let part = self.deeper(|c| c.read(part))?;
                        whole = self.join(whole, part)?;
                    }
                    whole
                }
                "anyOf" | "oneOf" => {
                    let options = list().map(|part| self.deeper(|c| c.read(part))).collect::<Option<Vec<_>>>()?;
                    self.join(whole, Options(options))?
                }
                "$ref" => {
                    let Some(reference) = value.as_str() else { return Some(Never) };
                    self.join(whole, Ref(reference))?
                }
                _ => whole,
            };
        }
        if let Ref(reference) = whole {
            self.later.push(reference);
        }
        Some(whole)
    }

    /// The part of `schema` that its types and their keywords make.
    fn types(&mut self, schema: &'a Value) -> Option<Shape<'a>> {
        // A name that a list repeats is a type of its own each time, for llguidance too. So lists inside one another multiply.
        let kinds: Vec<&str> = match schema.get("type") {
            Some(Value::String(kind)) => vec![kind],
            Some(Value::Array(kinds)) => {
                self.visit(kinds.len())?;
                kinds.iter().filter_map(Value::as_str).collect()
            }
            _ => TYPES.to_vec(),
        };
        let mut options = Vec::new();
        for kind in kinds {
            self.reads(1);
            options.push(match kind {
                "array" => {
                    let (items, more) = (schema.get("items"), schema.get("additionalItems"));
                    let (first, rest) = match items {
                        Some(Value::Array(first)) => (Some(first), more),
                        _ if more.is_some() => (None, items),
                        _ => (schema.get("prefixItems").and_then(Value::as_array), items),
                    };
                    let first = first.into_iter().flatten().map(|s| self.read(s)).collect::<Option<Vec<_>>>()?;
                    Array(first, self.optional(rest)?)
                }
                "object" => {
                    // A pattern counts as a name of its own, which no other name equals.
                    let named = ["properties", "patternProperties"].into_iter().filter_map(|k| schema.get(k)?.as_object()).flatten();
                    let named = named.map(|(k, s)| Some((k.as_str(), self.read(s)?))).collect::<Option<Vec<_>>>()?;
                    self.reads(names(named.len()));
                    Object(named, self.optional(schema.get("additionalProperties"))?)
                }
                kind => Plain(letter(kind)),
            });
        }
        Some(if options.len() == 1 { options.remove(0) } else { Options(options) })
    }

    fn optional(&mut self, schema: Option<&'a Value>) -> Option<Option<Box<Shape<'a>>>> {
        Some(match schema {
            Some(s) => Some(Box::new(self.read(s)?)),
            None => None,
        })
    }

    /// A copy; each part of it is a step.
    fn copy(&mut self, shape: &Shape<'a>) -> Option<Shape<'a>> {
        self.step(size(shape))?;
        Some(shape.clone())
    }

    /// What fits both (json/schema.rs `intersect`).
    fn join(&mut self, a: Shape<'a>, b: Shape<'a>) -> Option<Shape<'a>> {
        self.step(1)?;
        Some(match (a, b) {
            (Any, x) | (x, Any) => x,
            (Never, _) | (_, Never) => Never,
            (Ref(r), x) | (x, Ref(r)) => {
                self.joined.get_or_insert(0);
                let definition = self.definition(r)?;
                let definition = self.copy(&definition)?;
                self.deeper(|c| c.join(definition, x))?
            }
            (Options(options), x) | (x, Options(options)) => {
                let mut left = Vec::new();
                for option in options {
                    let x = self.copy(&x)?;
                    match self.deeper(|c| c.join(option, x))? {
                        Never => {}
                        Options(more) => left.extend(more),
                        one => left.push(one),
                    }
                }
                match left.len() {
                    0 => Never,
                    1 => left.remove(0),
                    _ => Options(left),
                }
            }
            (Plain(a), Plain(b)) if a == b => Plain(a),
            (Array(mut a, a_rest), Array(mut b, b_rest)) => {
                let length = a.len().max(b.len());
                for (list, rest) in [(&mut a, &a_rest), (&mut b, &b_rest)] {
                    while list.len() < length {
                        let more = match rest {
                            Some(rest) => self.copy(rest)?,
                            None => Any,
                        };
                        list.push(more);
                    }
                }
                let first = a.into_iter().zip(b).map(|(a, b)| self.deeper(|c| c.join(a, b))).collect::<Option<Vec<_>>>()?;
                Array(first, self.rests(a_rest, b_rest)?)
            }
            (Object(a, a_rest), Object(b, b_rest)) => {
                self.step(b.len() + a.iter().chain(&b).map(|(k, _)| k.len() / 32).sum::<usize>())?;
                let places: HashMap<&str, usize> = b.iter().enumerate().map(|(i, (k, _))| (*k, i)).collect();
                let mut b: Vec<_> = b.into_iter().map(|(k, s)| (k, Some(s))).collect();
                let mut named = Vec::new();
                for (k, a) in a {
                    let b = match (places.get(k).and_then(|i| b[*i].1.take()), &b_rest) {
                        (Some(b), _) => b,
                        (None, Some(rest)) => self.copy(rest)?,
                        (None, None) => Any,
                    };
                    named.push((k, self.deeper(|c| c.join(a, b))?));
                }
                for (k, b) in b.into_iter().filter_map(|(k, b)| Some((k, b?))) {
                    let a = match &a_rest {
                        Some(rest) => self.copy(rest)?,
                        None => Any,
                    };
                    named.push((k, self.deeper(|c| c.join(a, b))?));
                }
                Object(named, self.rests(a_rest, b_rest)?)
            }
            _ => Never,
        })
    }

    fn rests(&mut self, a: Option<Box<Shape<'a>>>, b: Option<Box<Shape<'a>>>) -> Option<Option<Box<Shape<'a>>>> {
        Some(match (a, b) {
            (Some(a), Some(b)) => Some(Box::new(self.deeper(|c| c.join(*a, *b))?)),
            (a, b) => a.or(b),
        })
    }
}

fn letter(kind: &str) -> char {
    match kind {
        "null" => '0',
        "boolean" => 'b',
        "string" => 's',
        _ => 'n',
    }
}

/// The shape of one listed value. Its parts are not looked at: an object or an array fits any of its kind.
fn plain<'a>(value: &Value) -> Shape<'a> {
    match value {
        Value::Null => Plain('0'),
        Value::Bool(_) => Plain('b'),
        Value::Number(_) => Plain('n'),
        Value::String(_) => Plain('s'),
        Value::Array(_) => Array(Vec::new(), None),
        Value::Object(_) => Object(Vec::new(), None),
    }
}

fn size(shape: &Shape) -> usize {
    1 + match shape {
        Options(l) => l.iter().map(size).sum(),
        Array(first, rest) => first.iter().chain(rest.as_deref()).map(size).sum(),
        Object(named, rest) => names(named.len()) + named.iter().map(|(_, s)| s).chain(rest.as_deref()).map(size).sum::<usize>(),
        _ => 0,
    }
}
