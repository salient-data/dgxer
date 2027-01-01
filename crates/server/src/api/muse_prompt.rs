//! Muse Glimmer's chat prompt: the request goes to its own encoder ([`crate::encoder_muse`]), and no chat template is
//! read. Compiled only with `DGX_MODEL=muse`, as a child of `api`, whose checks of a request it shares.

use std::collections::HashSet;
use std::sync::RwLock;

use super::*;
use crate::encoder_muse::{Settings, encode};
use crate::pyjson::{Py, loads};

/// A date that a test has put in place of the clock's ([`pin_current_date`]).
static PINNED_DATE: RwLock<Option<String>> = RwLock::new(None);

/// States `date` (`YYYY-MM-DD`) in every later prompt of this process; None: the clock's date again. For tests.
pub fn pin_current_date(date: Option<&str>) {
    *PINNED_DATE.write().unwrap_or_else(|e| e.into_inner()) = date.map(str::to_string);
}

/// The date that the prompt states: today's in UTC, or the pinned one.
pub fn current_date() -> String {
    if let Some(d) = PINNED_DATE.read().unwrap_or_else(|e| e.into_inner()).clone() {
        return d;
    }
    utc_date(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()))
}

/// The UTC date `seconds` after the start of 1970, as `YYYY-MM-DD` (Howard Hinnant's civil-from-days rule).
fn utc_date(seconds: u64) -> String {
    let z = seconds / 86_400 + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The date that the prompt states: `chat_template_kwargs.current_date`, which the model's template takes too, else [`current_date`]. The text goes into
/// the system message, so anything but the form `YYYY-MM-DD` is refused.
fn requested_date(body: &Value) -> Result<String, ApiError> {
    match body.get("chat_template_kwargs").and_then(|c| c.get("current_date")) {
        None | Some(Value::Null) => Ok(current_date()),
        Some(Value::String(d)) if is_date(d) => Ok(d.clone()),
        Some(v) => Err(ApiError::bad_param(format!("chat_template_kwargs.current_date must be a date as YYYY-MM-DD, got {}", crate::encoder_qwen4::shown(&v.to_string())), "chat_template_kwargs")),
    }
}

/// `YYYY-MM-DD` with a month from 1 to 12 and a day from 1 to 31.
fn is_date(d: &str) -> bool {
    let b = d.as_bytes();
    let form = b.len() == 10 && b.iter().enumerate().all(|(i, c)| if i == 4 || i == 7 { *c == b'-' } else { c.is_ascii_digit() });
    form && (1..=12).contains(&d[5..7].parse().unwrap_or(0)) && (1..=31).contains(&d[8..].parse().unwrap_or(0))
}

/// Muse's effort for a requested effort name. It has no way to skip reasoning, so `none` is its lowest effort. None for
/// any name outside [`REASONING_EFFORTS`].
pub fn muse_effort(requested: &str) -> Option<&'static str> {
    match requested {
        "none" | "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

/// The request's effort for the encoder: `reasoning_effort` of the request, else of `chat_template_kwargs`.
/// `enable_thinking: false` is the lowest effort, whatever effort stands beside it. None: not stated, so the model's
/// default. The server's own `default_template_kwargs` are not read: no option sets them, and for Muse they are empty.
fn requested_effort(body: &Value) -> Result<Option<&'static str>, ApiError> {
    let kwargs = body.get("chat_template_kwargs").and_then(Value::as_object);
    let kwarg = |k: &str| kwargs.and_then(|c| c.get(k)).filter(|v| !v.is_null());
    let name = body.get("reasoning_effort").filter(|v| !v.is_null()).or_else(|| kwarg("reasoning_effort"));
    let level = match name {
        None => None,
        Some(v) => Some(v.as_str().and_then(muse_effort).ok_or_else(|| {
            ApiError::bad_param(format!("reasoning_effort must be one of {REASONING_EFFORTS:?}, got {v}"), "reasoning_effort")
        })?),
    };
    Ok(if kwarg("enable_thinking") == Some(&Value::Bool(false)) { Some("low") } else { level })
}

fn member<'a>(v: &'a Py, key: &str) -> Option<&'a Py> {
    match v {
        Py::Dict(d) => d.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn member_mut<'a>(v: &'a mut Py, key: &str) -> Option<&'a mut Py> {
    match v {
        Py::Dict(d) => d.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// Gives every part list the form that Qwen3.8's chat route gives it with image input off ([`text_only_message`]): a
/// list with a media or file part becomes one string with a note for each such part, and a list of text stays a list.
/// An unknown part is that route's 400. `messages` is the request's own list, in the order of `request`'s.
fn note_media(request: &mut Py, messages: &[Value]) -> Result<(), ApiError> {
    let Some(Py::List(list)) = member_mut(request, "messages") else { return Ok(()) };
    for (i, (m, sent)) in list.iter_mut().zip(messages).enumerate() {
        if !matches!(sent.get("content"), Some(Value::Array(_))) {
            continue;
        }
        let noted = text_only_message(i, sent, false)?;
        if let Some(content) = member_mut(m, "content") {
            *content = Py::from_json(&noted["content"]);
        }
    }
    Ok(())
}

/// Parallel results go in call order, by the rule that Qwen's prompts follow (`template::order_parallel_results`): when
/// an assistant message with two or more calls is followed by exactly as many `tool` messages, every call id is unique
/// and not empty, and each result's `tool_call_id` names another of those calls. Any other run stays as sent. `sent` is
/// the request's message list, in the order of `request`'s.
fn order_results(request: &mut Py, sent: &[Value]) {
    let Some(Py::List(list)) = member_mut(request, "messages") else { return };
    if list.len() != sent.len() {
        return;
    }
    fn is(m: &Value, role: &str) -> bool {
        m.get("role").and_then(Value::as_str) == Some(role)
    }
    let mut i = 0;
    while i < sent.len() {
        let ids: Vec<&str> = match sent[i].get("tool_calls") {
            Some(Value::Array(calls)) if is(&sent[i], "assistant") => {
                calls.iter().map(|c| c.get("id").and_then(Value::as_str).unwrap_or("")).collect()
            }
            _ => Vec::new(),
        };
        let start = i + 1;
        let run = sent[start..].iter().take_while(|m| is(m, "tool")).count();
        i = start + run;
        let n = ids.len();
        let unique = ids.iter().all(|s| !s.is_empty()) && ids.iter().collect::<HashSet<_>>().len() == n;
        if n < 2 || run != n || !unique {
            continue;
        }
        let slot: Option<Vec<usize>> = sent[start..start + n]
            .iter()
            .map(|m| m.get("tool_call_id").and_then(Value::as_str).and_then(|id| ids.iter().position(|c| *c == id)))
            .collect();
        let Some(slot) = slot else { continue };
        if slot.iter().collect::<HashSet<_>>().len() != n {
            continue;
        }
        let results = list[start..start + n].to_vec();
        for (result, at) in results.into_iter().zip(slot) {
            list[start + at] = result;
        }
    }
}

/// The tools that reach the prompt: the function tools. A tool of another type is left out, as
/// [`validate_qwen38_tool_input`] has already said in the log. A deferred tool is refused.
fn function_tools(request: &Py) -> Result<Vec<Py>, ApiError> {
    let Some(Py::List(tools)) = member(request, "tools") else { return Ok(Vec::new()) };
    let mut out = Vec::with_capacity(tools.len());
    for (i, t) in tools.iter().enumerate() {
        if matches!(member(t, "type"), Some(Py::Str(s)) if s != "function") {
            continue;
        }
        // The encoder looks in the function itself; a client may set the flag beside it.
        if !matches!(member(t, "defer_loading"), None | Some(Py::Null) | Some(Py::Bool(false))) {
            return Err(ApiError::bad_param(format!("tools.{i}: defer_loading is not supported"), "tools"));
        }
        out.push(t.clone());
    }
    Ok(out)
}

/// The schema of a `response_format` of type `json_schema`, which the prompt states.
fn answer_schema(request: &Py) -> Option<&Py> {
    let format = member(request, "response_format")?;
    if !matches!(member(format, "type"), Some(Py::Str(t)) if t == "json_schema") {
        return None;
    }
    // Where the server's own `response_schema` finds it.
    let within = member(format, "json_schema").filter(|j| !matches!(j, Py::Null)).unwrap_or(format);
    member(within, "schema").filter(|s| !matches!(s, Py::Null))
}

/// With image input on: the pictures of the user and tool messages are read and checked, and every part list gets the form
/// that Qwen3.8's chat route gives it ([`vision_content`]), in which a picture's part names its place among the returned
/// ones. Returns the pictures in request order, each with the message and content index of its part.
fn read_pictures(request: &mut Py, messages: &[Value], cfg: &VisionConfig) -> Result<Vec<PlacedPicture>, ApiError> {
    let (read, media, places) = vision_content(messages, cfg)?;
    if let Some(Py::List(list)) = member_mut(request, "messages") {
        for ((m, sent), read) in list.iter_mut().zip(messages).zip(&read) {
            if matches!(sent.get("content"), Some(Value::Array(_)))
                && let Some(content) = member_mut(m, "content")
            {
                *content = Py::from_json(&read["content"]);
            }
        }
    }
    Ok(media.into_iter().zip(places).collect())
}

/// A request's prompt ids, and its pictures in the order of the prompt, each with its `offset` there.
pub(super) struct Prompt {
    pub(super) ids: Vec<u32>,
    pub(super) media: Vec<MediaSpan>,
    pub(super) places: Vec<(usize, usize)>,
}

/// The prompt of a chat request. `body` has passed [`render_chat_raw`]'s checks; `raw` and `limit` as there.
pub(super) fn prompt(st: &AppState, body: &Value, raw: Option<&[u8]>, limit: usize) -> Result<Prompt, ApiError> {
    // Read with Python's JSON rules where the request's bytes are at hand: integers of any size keep their digits.
    let mut request = raw.and_then(|r| std::str::from_utf8(r).ok()).and_then(loads).unwrap_or_else(|| Py::from_json(body));
    let sent = body.get("messages").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let read = match &st.vision {
        Some(_) => Some(read_pictures(&mut request, sent, &st.cfg.vision)?),
        None => {
            note_media(&mut request, sent)?;
            None
        }
    };
    mark_unfinished_calls(&mut request);
    order_results(&mut request, sent);
    let tools = function_tools(&request)?;
    let kwargs = body.get("chat_template_kwargs").and_then(Value::as_object);
    let add = body.get("add_generation_prompt").filter(|v| !v.is_null()).or_else(|| kwargs.and_then(|c| c.get("add_generation_prompt")));
    let date = requested_date(body)?;
    let settings = Settings {
        reasoning_effort: requested_effort(body)?,
        current_date: &date,
        schema: answer_schema(&request),
        add_generation_prompt: add.and_then(Value::as_bool).unwrap_or(true),
        pictures: read.as_ref().map(Vec::len),
    };
    let Some(Py::List(messages)) = member(&request, "messages") else {
        return Err(ApiError::bad_param("messages is required", "messages"));
    };
    let encoded = encode(messages, Some(&tools), &settings).map_err(|r| refusal_error(r, &mut std::io::stderr()))?;
    let server_fault = |message: String| ApiError { status: StatusCode::INTERNAL_SERVER_ERROR, message, param: None, code: None };
    // The results of parallel calls can stand in another order than the request's: the pictures follow them.
    let mut read: Vec<Option<PlacedPicture>> = read.unwrap_or_default().into_iter().map(Some).collect();
    let (mut media, mut places, mut segments) = (Vec::new(), Vec::new(), Vec::new());
    for &(at, k) in &encoded.pictures {
        let (span, place) = read.get_mut(k).and_then(Option::take).ok_or_else(|| server_fault("a picture of the request stands twice in the prompt".into()))?;
        segments.push((at, span.tokens));
        media.push(span);
        places.push(place);
    }
    let (ids, offsets) = st
        .tok
        .encode_segments_with_pictures(&encoded.segments, &segments, limit)
        .map_err(|e| server_fault(format!("encoding the prompt segments failed: {e}")))?;
    for (m, offset) in media.iter_mut().zip(offsets) {
        m.offset = offset;
    }
    // A prompt of `limit` ids or more may be cut short; the caller refuses it.
    if ids.len() < limit {
        check_placed_pictures(&st.tok, &ids, &media)?;
    }
    // An empty prompt would be answered as if it held the request.
    if ids.is_empty() {
        return Err(server_fault("the request's prompt is empty".into()));
    }
    Ok(Prompt { ids, media, places })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_requested_date_replaces_the_clocks_and_other_text_is_refused() {
        let of = |v: Value| requested_date(&json!({"chat_template_kwargs": {"current_date": v}}));
        assert_eq!(of(json!("2026-12-28")).ok().as_deref(), Some("2026-12-28"));
        for bad in [json!("28.12.2026"), json!("2026-13-01"), json!("2026-12-00"), json!("2026-12-28."), json!("2026-12-2\u{e9}"), json!(""), json!(20261228), json!("<|eot|>")] {
            assert!(of(bad.clone()).is_err_and(|e| e.status == StatusCode::BAD_REQUEST), "{bad}");
        }
        for clock in [json!({}), json!({"chat_template_kwargs": null}), json!({"chat_template_kwargs": {"current_date": null}})] {
            assert!(requested_date(&clock).is_ok_and(|d| is_date(&d)), "{clock}");
        }
    }

    #[test]
    fn utc_dates_at_the_edges_of_months_and_leap_years() {
        // Days since 1970-01-01, then the date.
        for (days, want) in [
            (0, "1970-01-01"),
            (11_016, "2000-02-29"),
            (11_017, "2000-03-01"),
            (20_453, "2025-12-31"),
            (20_454, "2026-01-01"),
            (20_815, "2026-12-28"),
            (21_243, "2028-02-29"),
        ] {
            assert_eq!(utc_date(days * 86_400), want, "day {days}");
            assert_eq!(utc_date(days * 86_400 + 86_399), want, "the last second of day {days}");
        }
    }

    #[test]
    fn every_accepted_effort_name_has_a_muse_effort() {
        for name in REASONING_EFFORTS {
            assert!(muse_effort(name).is_some_and(|level| crate::encoder_muse::EFFORTS.iter().any(|(n, _)| *n == level)), "{name}");
        }
        assert_eq!(["none", "minimal", "max"].map(muse_effort), [Some("low"), Some("low"), Some("xhigh")]);
        assert_eq!(["", "off", "Low"].map(muse_effort), [None; 3]);
    }

    #[test]
    fn thinking_turned_off_is_the_lowest_effort() {
        let of = |body: Value| requested_effort(&body).map_err(|e| e.message);
        assert_eq!(of(json!({})), Ok(None));
        assert_eq!(of(json!({"reasoning_effort": "max"})), Ok(Some("xhigh")));
        assert_eq!(of(json!({"chat_template_kwargs": {"reasoning_effort": "medium"}})), Ok(Some("medium")));
        assert_eq!(of(json!({"chat_template_kwargs": {"enable_thinking": false}})), Ok(Some("low")));
        assert_eq!(of(json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}})), Ok(Some("low")));
        assert_eq!(of(json!({"chat_template_kwargs": {"enable_thinking": true}})), Ok(None));
        for bad in [json!({"reasoning_effort": "off"}), json!({"reasoning_effort": 3}), json!({"chat_template_kwargs": {"reasoning_effort": "huge"}})] {
            assert!(of(bad.clone()).is_err_and(|m| m.starts_with("reasoning_effort must be one of")), "{bad}");
        }
    }
}
