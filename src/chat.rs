//! Drives one reply: send, read chunks, decode, hand text to the caller.
//! Shared by every backend; it never prints.

use std::future::Future;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::Client;

use crate::error::LlmError;
use crate::message::Message;
use crate::provider::{ChatOptions, Provider, RetryPolicy, StreamEvent, Usage};

#[derive(Debug, Clone)]
pub struct StreamSettings {
    pub retry: RetryPolicy,
    /// Longest wait for the next chunk. A total request timeout would kill long replies.
    pub idle_timeout: Duration,
}

impl Default for StreamSettings {
    fn default() -> Self {
        Self {
            retry: RetryPolicy::default(),
            idle_timeout: Duration::from_secs(60),
        }
    }
}

#[derive(Debug)]
pub struct Reply {
    pub text: String,
    pub usage: Usage,
    /// From sending the request to the first text piece: the latency the user feels.
    pub time_to_first_token: Option<Duration>,
    pub elapsed: Duration,
}

/// Shortest first-to-last-piece window that gives a meaningful rate.
/// A short reply can arrive in one burst, and tokens / ~0s is noise.
const MIN_RATE_WINDOW: Duration = Duration::from_millis(100);

impl Reply {
    /// Generation speed. Uses the server's own timing when it reports one (Ollama);
    /// otherwise the time from first to last piece. `None` when that is too short to measure.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let tokens = self.usage.output_tokens? as f64;
        let window = match self.usage.generation_time {
            Some(t) => t,
            None => self.elapsed.saturating_sub(self.time_to_first_token?),
        };
        (window >= MIN_RATE_WINDOW).then(|| tokens / window.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(
        tokens: u64,
        generation_time: Option<Duration>,
        ttft_ms: u64,
        elapsed_ms: u64,
    ) -> Reply {
        Reply {
            text: String::new(),
            usage: Usage {
                output_tokens: Some(tokens),
                generation_time,
                ..Usage::default()
            },
            time_to_first_token: Some(Duration::from_millis(ttft_ms)),
            elapsed: Duration::from_millis(elapsed_ms),
        }
    }

    #[test]
    fn rate_from_first_to_last_piece() {
        let r = reply(100, None, 500, 1500);
        assert_eq!(r.tokens_per_second(), Some(100.0));
    }

    #[test]
    fn rate_prefers_server_timing() {
        let r = reply(42, Some(Duration::from_millis(500)), 0, 9000);
        assert_eq!(r.tokens_per_second(), Some(84.0));
    }

    #[test]
    fn no_rate_for_a_single_burst() {
        let r = reply(10, None, 1600, 1601);
        assert_eq!(r.tokens_per_second(), None);
    }
}

#[derive(Debug)]
pub enum Outcome {
    Complete(Reply),
    /// `cancel` fired. The partial text was already passed to `on_text`.
    Cancelled,
}

/// Streams one reply, calling `on_text` for each piece as it arrives.
///
/// Returns when the server signals the end, `cancel` completes, the stream breaks,
/// or no chunk arrives within `settings.idle_timeout`.
pub async fn stream_reply(
    client: &Client,
    provider: &Provider,
    opts: &ChatOptions,
    history: &[Message],
    settings: &StreamSettings,
    mut on_text: impl FnMut(&str),
    cancel: impl Future<Output = ()>,
) -> Result<Outcome, LlmError> {
    tokio::pin!(cancel);
    let start = Instant::now();

    let resp = tokio::select! {
        () = &mut cancel => return Ok(Outcome::Cancelled),
        resp = provider.send(client, opts, history, &settings.retry) => resp?,
    };

    let mut stream = resp.bytes_stream();
    let mut decoder = provider.decoder();
    let mut text = String::new();
    let mut time_to_first_token = None;

    loop {
        let next = tokio::select! {
            // Returning drops `stream`, which closes the connection, so the server stops generating.
            () = &mut cancel => return Ok(Outcome::Cancelled),
            next = tokio::time::timeout(settings.idle_timeout, stream.next()) => next,
        };

        let chunk = match next {
            Err(_) => return Err(LlmError::IdleTimeout(settings.idle_timeout)),
            Ok(None) => return Err(LlmError::StreamEnded),
            Ok(Some(Err(e))) => return Err(LlmError::Network(e.without_url())),
            Ok(Some(Ok(bytes))) => bytes,
        };

        for event in decoder.push(&chunk)? {
            match event {
                StreamEvent::Text(piece) => {
                    time_to_first_token.get_or_insert_with(|| start.elapsed());
                    on_text(&piece);
                    text.push_str(&piece);
                }
                StreamEvent::Done(usage) => {
                    return Ok(Outcome::Complete(Reply {
                        text,
                        usage,
                        time_to_first_token,
                        elapsed: start.elapsed(),
                    }));
                }
            }
        }
    }
}
