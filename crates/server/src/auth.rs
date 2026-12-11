//! API-key authentication (`dgx-serve --api-key KEY | --api-key-file PATH`).
//!
//! With a key configured, every route but `/health` requires it, as
//! `Authorization: Bearer <key>` (OpenAI clients) or `x-api-key: <key>`
//! (Anthropic clients). A missing or wrong key gets HTTP 401 with the OpenAI
//! error body, or the Anthropic envelope under `/v1/messages`. Without a key
//! the router is returned unchanged, so loopback recipes and harnesses that
//! send no key keep working. The key is compared in constant time and never
//! logged.

use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde_json::json;

/// The key from `--api-key-file` (its contents, trimmed) if given, else from
/// `--api-key`; None when neither is given. An empty key is an error.
pub fn load_api_key(key: Option<String>, file: Option<&Path>) -> anyhow::Result<Option<String>> {
    let k = match (file, key) {
        (Some(p), _) => std::fs::read_to_string(p).with_context(|| format!("reading the API key file {}", p.display()))?.trim().to_string(),
        (None, Some(k)) => k.trim().to_string(),
        (None, None) => return Ok(None),
    };
    anyhow::ensure!(!k.is_empty(), "the API key is empty");
    Ok(Some(k))
}

/// `app` behind the key check when `key` is Some; `app` unchanged otherwise.
pub fn protect(app: Router, key: Option<String>) -> Router {
    match key {
        Some(k) => app.layer(middleware::from_fn_with_state(Arc::<str>::from(k), require_key)),
        None => app,
    }
}

async fn require_key(State(key): State<Arc<str>>, req: Request, next: Next) -> Response {
    let ok = req.uri().path() == "/health" || presented(req.headers()).iter().any(|k| ct_eq(k.as_bytes(), key.as_bytes()));
    if ok {
        return next.run(req).await;
    }
    unauthorized(req.uri().path())
}

/// The keys a request presents: the `Authorization: Bearer` token and the
/// `x-api-key` header, each if present.
fn presented(h: &HeaderMap) -> Vec<&str> {
    let mut out = Vec::new();
    if let Some(v) = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let v = v.trim();
        if v.get(..7).is_some_and(|s| s.eq_ignore_ascii_case("bearer ")) {
            out.push(v[7..].trim());
        }
    }
    if let Some(v) = h.get("x-api-key").and_then(|v| v.to_str().ok()) {
        out.push(v.trim());
    }
    out
}

/// Equality whose time depends on the lengths only, not on where the bytes differ.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u64;
    for i in 0..a.len().max(b.len()) {
        diff |= u64::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

fn unauthorized(path: &str) -> Response {
    let body = if path.starts_with("/v1/messages") {
        json!({"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
    } else {
        json!({"error": {"message": "Invalid or missing API key: send Authorization: Bearer <key> or x-api-key: <key>.",
                         "type": "AuthenticationError", "param": null, "code": 401}})
    };
    (StatusCode::UNAUTHORIZED, [(header::WWW_AUTHENTICATE, "Bearer")], Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ct_eq_compares_whole_keys() {
        assert!(ct_eq(b"secret", b"secret"));
        assert!(!ct_eq(b"secret", b"secreT"));
        assert!(!ct_eq(b"secret", b"secret2"));
        assert!(!ct_eq(b"", b"x"));
    }

    #[test]
    fn bearer_and_x_api_key_are_read() {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "bearer  k1 ".parse().unwrap());
        h.insert("x-api-key", "k2".parse().unwrap());
        assert_eq!(presented(&h), vec!["k1", "k2"]);
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "Basic k1".parse().unwrap());
        assert!(presented(&h).is_empty());
    }
}
