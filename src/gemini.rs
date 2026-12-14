//! Gemini backend: streamGenerateContent over SSE.
//!
//! All Gemini-specific mapping lives here: assistant becomes "model",
//! and the system prompt moves out of `contents` into `systemInstruction`.

use serde::{Deserialize, Serialize};

use crate::error::LlmError;
use crate::message::{Message, Role};
use crate::provider::{StreamEvent, Usage};
use crate::sse_parser::SseParser;

pub(crate) fn url(base_url: &str, model: &str) -> String {
    format!(
        "{}/models/{model}:streamGenerateContent?alt=sse",
        base_url.trim_end_matches('/')
    )
}

// ---------- request ----------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GenerateRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<Content<'a>>,
    contents: Vec<Content<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GenerationConfig>,
}

#[derive(Serialize)]
struct Content<'a> {
    // systemInstruction has no role.
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    parts: Vec<Part<'a>>,
}

#[derive(Serialize)]
struct Part<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct GenerationConfig {
    temperature: f32,
}

pub(crate) fn build_request(history: &[Message], temperature: Option<f32>) -> GenerateRequest<'_> {
    let mut system_instruction = None;
    let mut contents = Vec::new();

    for m in history {
        let parts = vec![Part { text: &m.content }];
        match m.role {
            Role::System => system_instruction = Some(Content { role: None, parts }),
            Role::User => contents.push(Content {
                role: Some("user"),
                parts,
            }),
            Role::Assistant => contents.push(Content {
                role: Some("model"),
                parts,
            }),
        }
    }

    GenerateRequest {
        system_instruction,
        contents,
        generation_config: temperature.map(|temperature| GenerationConfig { temperature }),
    }
}

// ---------- response (only the fields we use; everything optional, nothing unwrapped) ----------

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StreamChunk {
    // Missing when the prompt is blocked.
    #[serde(default)]
    candidates: Vec<Candidate>,
    prompt_feedback: Option<PromptFeedback>,
    usage_metadata: Option<UsageMetadata>,
    error: Option<ApiError>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    content: Option<CandidateContent>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct CandidateContent {
    #[serde(default)]
    parts: Vec<ResponsePart>,
}

#[derive(Deserialize)]
struct ResponsePart {
    // Non-text parts (e.g. function calls) have no `text`.
    text: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptFeedback {
    block_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UsageMetadata {
    prompt_token_count: Option<u64>,
    candidates_token_count: Option<u64>,
}

#[derive(Deserialize)]
struct ApiError {
    message: Option<String>,
}

fn usage(meta: Option<UsageMetadata>, note: Option<String>) -> Usage {
    let (prompt_tokens, output_tokens) = meta
        .map(|m| (m.prompt_token_count, m.candidates_token_count))
        .unwrap_or_default();
    Usage {
        prompt_tokens,
        output_tokens,
        generation_time: None, // Gemini does not report it; the caller measures it.
        note,
    }
}

#[derive(Default)]
pub(crate) struct GeminiDecoder {
    sse: SseParser,
}

impl GeminiDecoder {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<Vec<StreamEvent>, LlmError> {
        let mut events = Vec::new();

        for data in self.sse.push(bytes) {
            // OpenAI-style end marker, not JSON. Gemini does not send it; skip it rather than fail.
            if data == "[DONE]" {
                continue;
            }
            let chunk: StreamChunk =
                serde_json::from_str(&data).map_err(|_| LlmError::parse(data.as_bytes()))?;

            if let Some(error) = chunk.error {
                return Err(LlmError::Stream {
                    provider: "Gemini",
                    message: error.message.unwrap_or_else(|| "unknown error".to_owned()),
                });
            }

            let Some(candidate) = chunk.candidates.into_iter().next() else {
                // No candidates: the prompt itself was blocked.
                if let Some(reason) = chunk.prompt_feedback.and_then(|f| f.block_reason) {
                    let note = format!("prompt blocked by Gemini (blockReason: {reason})");
                    events.push(StreamEvent::Done(usage(chunk.usage_metadata, Some(note))));
                    return Ok(events);
                }
                continue;
            };

            if let Some(content) = candidate.content {
                for text in content.parts.into_iter().filter_map(|p| p.text) {
                    if !text.is_empty() {
                        events.push(StreamEvent::Text(text));
                    }
                }
            }

            if let Some(reason) = candidate.finish_reason {
                // STOP is a normal end. MAX_TOKENS, SAFETY etc. mean the reply was cut or blocked.
                let note = (reason != "STOP")
                    .then(|| format!("reply cut short by Gemini (finishReason: {reason})"));
                events.push(StreamEvent::Done(usage(chunk.usage_metadata, note)));
                return Ok(events);
            }
        }

        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(body: &str) -> Vec<StreamEvent> {
        GeminiDecoder::default().push(body.as_bytes()).unwrap()
    }

    fn done_note(events: &[StreamEvent]) -> Option<String> {
        match events.last() {
            Some(StreamEvent::Done(u)) => u.note.clone(),
            _ => panic!("no Done event"),
        }
    }

    #[test]
    fn maps_roles_and_system_prompt() {
        let history = vec![
            Message::new(Role::System, "You are concise."),
            Message::new(Role::User, "hi"),
            Message::new(Role::Assistant, "Hello!"),
        ];
        let json = serde_json::to_value(build_request(&history, Some(0.5))).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "systemInstruction": {"parts": [{"text": "You are concise."}]},
                "contents": [
                    {"role": "user", "parts": [{"text": "hi"}]},
                    {"role": "model", "parts": [{"text": "Hello!"}]}
                ],
                "generationConfig": {"temperature": 0.5}
            })
        );
    }

    #[test]
    fn text_then_stop() {
        let events = decode(concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi\"}]}}]}\r\n\r\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" there\"}]},\"finishReason\":\"STOP\"}],",
            "\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2}}\r\n\r\n",
        ));
        assert!(matches!(&events[0], StreamEvent::Text(t) if t == "Hi"));
        assert!(matches!(&events[1], StreamEvent::Text(t) if t == " there"));
        let StreamEvent::Done(u) = &events[2] else {
            panic!("no Done event")
        };
        assert_eq!((u.prompt_tokens, u.output_tokens), (Some(3), Some(2)));
        assert!(u.note.is_none());
    }

    #[test]
    fn max_tokens_adds_a_note() {
        let events = decode("data: {\"candidates\":[{\"finishReason\":\"MAX_TOKENS\"}]}\n\n");
        assert!(done_note(&events).unwrap().contains("MAX_TOKENS"));
    }

    #[test]
    fn blocked_prompt_has_no_candidates() {
        let events = decode("data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\"}}\n\n");
        assert!(done_note(&events).unwrap().contains("SAFETY"));
    }

    #[test]
    fn missing_parts_and_non_text_parts_are_skipped() {
        let events = decode(concat!(
            "data: {\"candidates\":[{\"content\":{}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{}}]}}]}\n\n",
            "data: [DONE]\n\n",
        ));
        assert!(events.is_empty());
    }

    #[test]
    fn error_event_is_an_error() {
        let err = GeminiDecoder::default()
            .push(b"data: {\"error\":{\"message\":\"overloaded\"}}\n\n")
            .unwrap_err();
        assert!(matches!(err, LlmError::Stream { message, .. } if message == "overloaded"));
    }
}
