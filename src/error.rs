use std::time::Duration;

use reqwest::StatusCode;

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    /// Non-2xx reply. `message` is the API's own error text, not the raw body.
    #[error("{provider} returned {status}: {message}")]
    Http {
        provider: &'static str,
        status: StatusCode,
        message: String,
    },

    #[error("model '{0}' not found: run `ollama pull {0}`")]
    ModelNotFound(String),

    #[error("could not connect to {provider} at {url}: {hint}")]
    Connect {
        provider: &'static str,
        url: String,
        hint: &'static str,
    },

    #[error("network error: {0}")]
    Network(#[source] reqwest::Error),

    #[error("could not parse stream data: {0}")]
    Parse(String),

    /// The server sent an error object in the middle of a stream.
    #[error("{provider} error: {message}")]
    Stream {
        provider: &'static str,
        message: String,
    },

    #[error("no data from the server for {0:?}, giving up")]
    IdleTimeout(Duration),

    #[error("the stream ended before the reply was finished")]
    StreamEnded,

    #[error("GEMINI_API_KEY is not set")]
    MissingApiKey,

    #[error("GEMINI_API_KEY contains characters that are not allowed in an HTTP header")]
    InvalidApiKey,
}

impl LlmError {
    pub(crate) fn parse(raw: &[u8]) -> Self {
        Self::Parse(truncate(&String::from_utf8_lossy(raw), 200))
    }
}

/// Pulls the human-readable message out of an error body.
/// Ollama sends `{"error":"..."}`, Gemini sends `{"error":{"message":"..."}}`.
pub(crate) fn api_error_message(body: &str) -> String {
    let parsed: Option<serde_json::Value> = serde_json::from_str(body).ok();
    let message = parsed.as_ref().and_then(|v| {
        let error = v.get("error")?;
        error
            .as_str()
            .or_else(|| error.get("message")?.as_str())
            .map(str::to_owned)
    });

    message.unwrap_or_else(|| match body.trim() {
        "" => "(empty body)".to_owned(),
        text => truncate(text, 300),
    })
}

fn truncate(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((end, _)) => format!("{}…", &s[..end]),
        None => s.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_message_from_ollama_body() {
        let body = r#"{"error":"model \"x\" not found, try pulling it first"}"#;
        assert_eq!(
            api_error_message(body),
            r#"model "x" not found, try pulling it first"#
        );
    }

    #[test]
    fn error_message_from_gemini_body() {
        let body =
            r#"{"error":{"code":400,"message":"API key not valid.","status":"INVALID_ARGUMENT"}}"#;
        assert_eq!(api_error_message(body), "API key not valid.");
    }

    #[test]
    fn error_message_falls_back_to_body() {
        assert_eq!(api_error_message("Bad Gateway"), "Bad Gateway");
        assert_eq!(api_error_message("  "), "(empty body)");
    }

    #[test]
    fn truncate_respects_char_boundaries() {
        assert_eq!(truncate("héllo", 2), "hé…");
        assert_eq!(truncate("hi", 5), "hi");
    }
}
