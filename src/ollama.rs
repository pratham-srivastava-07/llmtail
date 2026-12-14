//! Ollama backend: POST /api/chat, streamed as NDJSON (one JSON object per line).

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::LlmError;
use crate::message::Message;
use crate::provider::{StreamEvent, Usage};

pub(crate) fn url(base_url: &str) -> String {
    format!("{}/api/chat", base_url.trim_end_matches('/'))
}

// ---------- request ----------

#[derive(Serialize)]
pub(crate) struct ChatRequest<'a> {
    model: &'a str,
    // Ollama accepts our roles as they are, system message included.
    messages: &'a [Message],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<Options>,
}

#[derive(Serialize)]
struct Options {
    temperature: f32,
}

pub(crate) fn build_request<'a>(
    model: &'a str,
    history: &'a [Message],
    temperature: Option<f32>,
) -> ChatRequest<'a> {
    ChatRequest {
        model,
        messages: history,
        stream: true,
        options: temperature.map(|temperature| Options { temperature }),
    }
}

// ---------- response (only the fields we use) ----------

#[derive(Deserialize)]
struct Line {
    message: Option<LineMessage>,
    #[serde(default)]
    done: bool,
    done_reason: Option<String>,
    error: Option<String>,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
    eval_duration: Option<u64>, // nanoseconds
}

#[derive(Deserialize)]
struct LineMessage {
    #[serde(default)]
    content: String,
}

/// Splits NDJSON byte chunks into complete lines.
///
/// A chunk is not a line: it can hold half a line or several. Bytes are buffered
/// until a `\n`, so a chunk that ends mid-line or mid-UTF-8-character is never decoded early.
#[derive(Default)]
pub struct LineSplitter {
    buf: Vec<u8>,
}

impl LineSplitter {
    /// Returns every line completed by `bytes`, without its `\n` or `\r\n`. Empty lines are skipped.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Vec<u8>> {
        self.buf.extend_from_slice(bytes);
        let mut lines = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if !line.is_empty() {
                lines.push(line);
            }
        }
        lines
    }
}

#[derive(Default)]
pub(crate) struct OllamaDecoder {
    lines: LineSplitter,
}

impl OllamaDecoder {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<Vec<StreamEvent>, LlmError> {
        let mut events = Vec::new();
        for raw in self.lines.push(bytes) {
            // from_slice checks UTF-8 on a whole line, never on a raw chunk.
            let line: Line = serde_json::from_slice(&raw).map_err(|_| LlmError::parse(&raw))?;

            if let Some(message) = line.error {
                return Err(LlmError::Stream {
                    provider: "Ollama",
                    message,
                });
            }
            if let Some(m) = line.message
                && !m.content.is_empty()
            {
                events.push(StreamEvent::Text(m.content));
            }
            if line.done {
                let note = (line.done_reason.as_deref() == Some("length"))
                    .then(|| "reply cut short: hit the token limit".to_owned());
                events.push(StreamEvent::Done(Usage {
                    prompt_tokens: line.prompt_eval_count,
                    output_tokens: line.eval_count,
                    generation_time: line.eval_duration.map(Duration::from_nanos),
                    note,
                }));
                break;
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STREAM: &str = concat!(
        r#"{"message":{"role":"assistant","content":"Hel"},"done":false}"#,
        "\n",
        r#"{"message":{"role":"assistant","content":"lo 👋"},"done":false}"#,
        "\n",
        r#"{"message":{"role":"assistant","content":""},"done":true,"eval_count":42,"eval_duration":512000000}"#,
        "\n",
    );

    fn decode_in_chunks(bytes: &[u8], chunk_size: usize) -> Vec<StreamEvent> {
        let mut decoder = OllamaDecoder::default();
        bytes
            .chunks(chunk_size)
            .flat_map(|c| decoder.push(c).unwrap())
            .collect()
    }

    fn text_of(events: &[StreamEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Text(t) => Some(t.as_str()),
                StreamEvent::Done(_) => None,
            })
            .collect()
    }

    #[test]
    fn splitter_handles_half_lines_and_many_lines() {
        let mut s = LineSplitter::default();
        assert!(s.push(b"{\"a\":").is_empty());
        assert_eq!(
            s.push(b"1}\n{\"b\":2}\n{\"c\""),
            vec![b"{\"a\":1}".to_vec(), b"{\"b\":2}".to_vec()]
        );
        assert_eq!(s.push(b":3}\r\n\n"), vec![b"{\"c\":3}".to_vec()]);
    }

    #[test]
    fn same_result_for_any_chunk_size() {
        let whole = decode_in_chunks(STREAM.as_bytes(), STREAM.len());
        assert_eq!(text_of(&whole), "Hello 👋");
        for size in 1..16 {
            // size 1 splits the 4-byte emoji across chunks.
            assert_eq!(
                text_of(&decode_in_chunks(STREAM.as_bytes(), size)),
                "Hello 👋",
                "chunk size {size}"
            );
        }
    }

    #[test]
    fn done_line_carries_stats() {
        let events = decode_in_chunks(STREAM.as_bytes(), 7);
        let Some(StreamEvent::Done(usage)) = events.last() else {
            panic!("no Done event")
        };
        assert_eq!(usage.output_tokens, Some(42));
        assert_eq!(usage.generation_time, Some(Duration::from_millis(512)));
        assert!(usage.note.is_none());
    }

    #[test]
    fn length_stop_adds_a_note() {
        let mut d = OllamaDecoder::default();
        let events = d
            .push(b"{\"done\":true,\"done_reason\":\"length\"}\n")
            .unwrap();
        let Some(StreamEvent::Done(usage)) = events.last() else {
            panic!("no Done event")
        };
        assert!(usage.note.is_some());
    }

    #[test]
    fn error_line_mid_stream_is_an_error() {
        let mut d = OllamaDecoder::default();
        let err = d.push(b"{\"error\":\"out of memory\"}\n").unwrap_err();
        assert!(matches!(err, LlmError::Stream { message, .. } if message == "out of memory"));
    }

    #[test]
    fn garbage_line_is_a_parse_error() {
        let mut d = OllamaDecoder::default();
        assert!(matches!(d.push(b"not json\n"), Err(LlmError::Parse(_))));
    }
}
