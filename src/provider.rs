//! The backends behind one enum, the common stream output, and the retrying send.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::time::Duration;

use reqwest::header::HeaderValue;
use reqwest::{Client, RequestBuilder, StatusCode};

use crate::error::{LlmError, api_error_message};
use crate::gemini::{self, GeminiDecoder};
use crate::message::Message;
use crate::ollama::{self, OllamaDecoder};

pub const OLLAMA_URL: &str = "http://localhost:11434";
pub const GEMINI_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Upper bound for a server-requested retry delay.
const MAX_SERVER_DELAY: Duration = Duration::from_secs(60);

/// What every backend's stream turns into.
#[derive(Debug)]
pub enum StreamEvent {
    Text(String),
    Done(Usage),
}

#[derive(Debug, Default, Clone)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// Pure generation time, if the server reports it (Ollama does, Gemini does not).
    pub generation_time: Option<Duration>,
    /// Set when the reply was cut short or blocked.
    pub note: Option<String>,
}

pub struct ChatOptions {
    pub model: String,
    pub temperature: Option<f32>,
}

/// No `Debug` derive on purpose: it would print the API key.
pub enum Provider {
    Ollama { base_url: String },
    Gemini { base_url: String, api_key: String },
}

#[derive(Debug, Clone)]
pub struct RetryPolicy {
    /// Total attempts, the first one included.
    pub max_attempts: u32,
    pub base_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay: Duration::from_millis(500),
        }
    }
}

impl RetryPolicy {
    /// Exponential backoff plus up to one `base_delay` of jitter. `attempt` counts from 1.
    pub fn backoff(&self, attempt: u32) -> Duration {
        let exponential = self.base_delay * 2u32.saturating_pow(attempt.saturating_sub(1));
        let fraction = (RandomState::new().hash_one(attempt) % 1000) as f64 / 1000.0;
        exponential + self.base_delay.mul_f64(fraction)
    }
}

impl Provider {
    /// Reads the key from the environment. It is never hard-coded, printed or saved.
    pub fn gemini_from_env(base_url: Option<String>) -> Result<Self, LlmError> {
        let api_key = std::env::var("GEMINI_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
            .ok_or(LlmError::MissingApiKey)?;
        Ok(Self::Gemini {
            base_url: base_url.unwrap_or_else(|| GEMINI_URL.to_owned()),
            api_key: api_key.trim().to_owned(),
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Ollama { .. } => "Ollama",
            Self::Gemini { .. } => "Gemini",
        }
    }

    pub fn default_model(&self) -> &'static str {
        match self {
            Self::Ollama { .. } => "llama3.2",
            Self::Gemini { .. } => "gemini-2.5-flash",
        }
    }

    pub(crate) fn decoder(&self) -> Decoder {
        match self {
            Self::Ollama { .. } => Decoder::Ollama(OllamaDecoder::default()),
            Self::Gemini { .. } => Decoder::Gemini(GeminiDecoder::default()),
        }
    }

    fn request(
        &self,
        client: &Client,
        opts: &ChatOptions,
        history: &[Message],
    ) -> Result<RequestBuilder, LlmError> {
        Ok(match self {
            Self::Ollama { base_url } => {
                client
                    .post(ollama::url(base_url))
                    .json(&ollama::build_request(
                        &opts.model,
                        history,
                        opts.temperature,
                    ))
            }
            Self::Gemini { base_url, api_key } => {
                // Header, never ?key= in the URL: reqwest::Error's Display includes the URL,
                // so a key there would end up in error messages and logs.
                let mut key =
                    HeaderValue::from_str(api_key).map_err(|_| LlmError::InvalidApiKey)?;
                key.set_sensitive(true);
                client
                    .post(gemini::url(base_url, &opts.model))
                    .header("x-goog-api-key", key)
                    .json(&gemini::build_request(history, opts.temperature))
            }
        })
    }

    /// Sends the request and returns the response once it has a 2xx status.
    ///
    /// Retries 429 and 503 only. This runs before the stream is read, so a retry
    /// can never print a reply twice. 400, 401, 403 and the rest are returned at once.
    pub(crate) async fn send(
        &self,
        client: &Client,
        opts: &ChatOptions,
        history: &[Message],
        retry: &RetryPolicy,
    ) -> Result<reqwest::Response, LlmError> {
        let mut attempt = 1;
        loop {
            let resp = self
                .request(client, opts, history)?
                .send()
                .await
                .map_err(|e| self.network_error(e))?;

            let status = resp.status();
            if status.is_success() {
                return Ok(resp);
            }

            let body = resp.text().await.unwrap_or_default();
            let retryable = status == StatusCode::TOO_MANY_REQUESTS
                || status == StatusCode::SERVICE_UNAVAILABLE;
            if retryable && attempt < retry.max_attempts {
                let delay = server_retry_delay(&body)
                    .map(|d| d.min(MAX_SERVER_DELAY))
                    .unwrap_or_else(|| retry.backoff(attempt));
                eprintln!(
                    "[{} {status}, retrying in {:.1}s ({}/{})]",
                    self.name(),
                    delay.as_secs_f64(),
                    attempt + 1,
                    retry.max_attempts
                );
                tokio::time::sleep(delay).await;
                attempt += 1;
                continue;
            }

            return Err(self.http_error(status, &body, &opts.model));
        }
    }

    fn network_error(&self, e: reqwest::Error) -> LlmError {
        if e.is_connect() {
            let (url, hint) = match self {
                Self::Ollama { base_url } => (base_url.clone(), "is `ollama serve` running?"),
                Self::Gemini { base_url, .. } => {
                    (base_url.clone(), "check your internet connection")
                }
            };
            return LlmError::Connect {
                provider: self.name(),
                url,
                hint,
            };
        }
        LlmError::Network(e.without_url())
    }

    fn http_error(&self, status: StatusCode, body: &str, model: &str) -> LlmError {
        if matches!(self, Self::Ollama { .. }) && status == StatusCode::NOT_FOUND {
            return LlmError::ModelNotFound(model.to_owned());
        }
        LlmError::Http {
            provider: self.name(),
            status,
            message: api_error_message(body),
        }
    }
}

/// Gemini's 429 body carries `RetryInfo` with `retryDelay`, e.g. "7s".
fn server_retry_delay(body: &str) -> Option<Duration> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    v.get("error")?
        .get("details")?
        .as_array()?
        .iter()
        .find_map(|d| d.get("retryDelay")?.as_str())
        .and_then(|s| s.strip_suffix('s')?.parse::<f64>().ok())
        .filter(|secs| secs.is_finite() && *secs >= 0.0)
        .map(Duration::from_secs_f64)
}

pub(crate) enum Decoder {
    Ollama(OllamaDecoder),
    Gemini(GeminiDecoder),
}

impl Decoder {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<Vec<StreamEvent>, LlmError> {
        match self {
            Self::Ollama(d) => d.push(bytes),
            Self::Gemini(d) => d.push(bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_gemini_retry_delay() {
        let body = r#"{"error":{"code":429,"details":[
            {"@type":"type.googleapis.com/google.rpc.QuotaFailure"},
            {"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"7s"}]}}"#;
        assert_eq!(server_retry_delay(body), Some(Duration::from_secs(7)));
        assert_eq!(
            server_retry_delay(r#"{"error":{"details":[{"retryDelay":"1.5s"}]}}"#),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(server_retry_delay(r#"{"error":"busy"}"#), None);
        assert_eq!(server_retry_delay("not json"), None);
    }

    #[test]
    fn backoff_grows_and_stays_bounded() {
        let p = RetryPolicy {
            max_attempts: 3,
            base_delay: Duration::from_millis(100),
        };
        for attempt in 1..=3 {
            let d = p.backoff(attempt);
            let floor = Duration::from_millis(100) * 2u32.pow(attempt - 1);
            assert!(
                d >= floor && d < floor + Duration::from_millis(100),
                "attempt {attempt}: {d:?}"
            );
        }
    }
}
