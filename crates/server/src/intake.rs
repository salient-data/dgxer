//! A request's accepted pictures ([`MediaSpan`]) become what the engine takes ([`PictureInput`]).
//!
//! This is the last step before `submit`: every other check of the request has passed. A picture whose rows the engine
//! has is not decoded. The others take their room in [`AppState::picture_memory`], all of a request at once, and are
//! decoded one after the other in [`AppState::decode_pool`]. A request waits at most [`AppState::picture_wait`] in all,
//! for that room and then for a decoder's turn.
//!
//! While it waits for a decoder, a request has its share of the picture memory and its holds. That cannot close a circle
//! of waits. A decoder's slot and bytes go only to a decode thread, or to a caller that waits for a slot alone. A decode
//! thread takes nothing else: no picture memory, no hold and nothing of the engine. So it ends and gives them back,
//! whatever the requests hold.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use tokio::sync::oneshot;
use tokio::time::Instant;

use crate::api::{ApiError, AppState};
use crate::pictures::{Hold, HostBytes, PictureId, PictureIndex, PictureInput, Pixels};
use crate::pixels::{ImageSpec, Stop};
use crate::vision::{FACTOR, MediaSpan};

/// Host memory for the decoded pictures of all requests together.
pub(crate) const PICTURE_MEMORY_BYTES: u64 = 2 << 30;
/// How long a request waits for its share of it and for its decoders' turns, in all.
pub(crate) const PICTURE_WAIT: Duration = Duration::from_secs(60);

/// Resolves when the other end is dropped: the future that waits for the request's preparation is gone, so the client
/// has left.
pub(crate) type ClientLeft = oneshot::Receiver<Infallible>;

/// A handler keeps the first half while it waits for the blocking thread that has the second.
pub(crate) fn watch_client() -> (oneshot::Sender<Infallible>, ClientLeft) {
    oneshot::channel()
}

/// The pictures of a request for an engine whose rows are in `index`, or the error that ends the request. `places`: the
/// message and content index of each picture in `media`.
///
/// It blocks its thread, so it is called from a blocking thread. On a runtime worker tokio panics in `block_on`.
pub(crate) fn pictures(
    st: &AppState,
    media: &[MediaSpan],
    places: &[(usize, usize)],
    index: &PictureIndex,
    left: ClientLeft,
) -> Result<Vec<PictureInput>, ApiError> {
    tokio::runtime::Handle::current().block_on(async {
        tokio::select! {
            biased;
            _ = left => Err(unavailable("the client left before the request's pictures were read")),
            done = read(st, media, places, index) => done,
        }
    })
}

async fn read(st: &AppState, media: &[MediaSpan], places: &[(usize, usize)], index: &PictureIndex) -> Result<Vec<PictureInput>, ApiError> {
    let ids: Vec<PictureId> = media.iter().map(id_of).collect();
    let (share, holds, mut left) = room_and_holds(st, media, &ids, index).await?;
    let mut out: Vec<PictureInput> = Vec::with_capacity(media.len());
    for (n, ((m, id), held)) in media.iter().zip(ids).zip(holds).enumerate() {
        let pixels = match held {
            Some(hold) => Pixels::Held(hold),
            None => {
                // The same picture again in this request: its pixels are copied, not decoded twice.
                let again = out.iter().find_map(|p| match &p.pixels {
                    Pixels::New(rgb, _) if p.id == id => Some(rgb.clone()),
                    _ => None,
                });
                let rgb = match again {
                    Some(rgb) => rgb,
                    None => decode(st, m, id, places[n], n, &mut left).await?,
                };
                Pixels::New(rgb, share.clone().ok_or_else(|| internal("no memory was taken for a picture"))?)
            }
        };
        out.push(PictureInput { start: m.offset, id, pixels });
    }
    Ok(out)
}

/// The room for the pictures the engine does not have, and then a hold on each one it does have.
///
/// Nothing is held during the wait for room. A request that has the room may be in the engine's queue and need rows
/// there, and the engine cannot drop rows that are held: the two would wait for each other. So a picture counts as the
/// engine's by a look that keeps nothing. If it is gone when the room is there, all is given back and the request starts
/// again with that picture counted, within [`AppState::picture_wait`] in all. The last value is what is left of that time.
async fn room_and_holds(
    st: &AppState,
    media: &[MediaSpan],
    ids: &[PictureId],
    index: &PictureIndex,
) -> Result<(Option<Arc<HostBytes>>, Vec<Option<Hold>>, Duration), ApiError> {
    let until = Instant::now() + st.picture_wait;
    // The pictures whose pixels take room. One that was gone once stays counted, so this ends.
    let mut counted: Vec<bool> = ids.iter().map(|id| !index.contains(id)).collect();
    loop {
        // What the request will hold as pixels: the resized size of each counted picture.
        let new = media.iter().zip(&counted).filter(|(_, counted)| **counted);
        let bytes: u64 = new.map(|(m, _)| 3 * u64::from(m.resized_width) * u64::from(m.resized_height)).sum();
        let share = match bytes {
            0 => None,
            n => Some(st.picture_memory.take(n, until.saturating_duration_since(Instant::now())).await.ok_or_else(no_room)?),
        };
        let holds: Vec<Option<Hold>> = ids.iter().map(|id| index.hold(id)).collect();
        let mut gone = false;
        for (held, counted) in holds.iter().zip(&mut counted) {
            if held.is_none() && !*counted {
                (*counted, gone) = (true, true);
            }
        }
        if !gone {
            return Ok((share, holds, until.saturating_duration_since(Instant::now())));
        }
    }
}

fn id_of(m: &MediaSpan) -> PictureId {
    // The grid counts patches of 16 pixels; a token is 2 x 2 of them.
    PictureId { digest: m.digest, h: m.grid_thw[1] / 2, w: m.grid_thw[2] / 2 }
}

/// The resized pixels of picture `n` (from 0) of the request. It waits for a decoder at most `left`, and takes the time it
/// waited from `left`.
async fn decode(
    st: &AppState,
    m: &MediaSpan,
    id: PictureId,
    place: (usize, usize),
    n: usize,
    left: &mut Duration,
) -> Result<Vec<u8>, ApiError> {
    let spec = ImageSpec::of(m, &st.cfg.vision);
    let done = st.decode_pool.try_resize(m.data.clone(), spec, left).await.map_err(|stop| match stop {
        Stop::NoRoom => no_room(),
        Stop::Failed(e) => internal(e),
    })?;
    let rgb = done.map_err(|e| {
        let (i, j) = place;
        ApiError::bad_param(format!("messages.{i}.content.{j}: image {} of the request: {e}", n + 1), "messages")
    })?;
    // The engine reads 32 h rows of 32 w pixels, and the prompt has h * w tokens for them.
    let side = |tokens: u32| tokens as usize * FACTOR as usize;
    if (rgb.width, rgb.height) != (side(id.w), side(id.h)) || id.h as usize * id.w as usize != m.tokens {
        return Err(internal(format!("a picture of {} tokens was resized to {}x{}", m.tokens, rgb.width, rgb.height)));
    }
    Ok(rgb.data)
}

fn no_room() -> ApiError {
    unavailable("the server is reading other large pictures; send the request again in a few seconds")
}

fn unavailable(message: &str) -> ApiError {
    ApiError { status: StatusCode::SERVICE_UNAVAILABLE, message: message.into(), param: None, code: None }
}

fn internal(message: impl Into<String>) -> ApiError {
    ApiError { status: StatusCode::INTERNAL_SERVER_ERROR, message: message.into(), param: None, code: None }
}
