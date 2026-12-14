//! HTTP tests against fake servers. Never calls a real API.

use std::time::Duration;

use reqwest::StatusCode;
use streaming_llm::chat::{Outcome, Reply, StreamSettings, stream_reply};
use streaming_llm::error::LlmError;
use streaming_llm::message::{Message, Role};
use streaming_llm::provider::{ChatOptions, Provider, RetryPolicy};
use wiremock::matchers::{body_partial_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const GEMINI_PATH: &str = "/models/gemini-2.5-flash:streamGenerateContent";

fn settings() -> StreamSettings {
    StreamSettings {
        retry: RetryPolicy {
            max_attempts: 3,
            base_delay: Duration::from_millis(1),
        },
        idle_timeout: Duration::from_secs(5),
    }
}

fn history() -> Vec<Message> {
    vec![
        Message::new(Role::System, "be brief"),
        Message::new(Role::User, "hi"),
    ]
}

fn ollama(server: &MockServer) -> Provider {
    Provider::Ollama {
        base_url: server.uri(),
    }
}

fn gemini(server: &MockServer) -> Provider {
    Provider::Gemini {
        base_url: server.uri(),
        api_key: "test-key".into(),
    }
}

async fn run(provider: &Provider, model: &str) -> (Result<Outcome, LlmError>, String) {
    let opts = ChatOptions {
        model: model.into(),
        temperature: None,
    };
    let mut seen = String::new();
    let result = stream_reply(
        &reqwest::Client::new(),
        provider,
        &opts,
        &history(),
        &settings(),
        |piece| seen.push_str(piece),
        std::future::pending(),
    )
    .await;
    (result, seen)
}

fn complete(result: Result<Outcome, LlmError>) -> Reply {
    match result {
        Ok(Outcome::Complete(reply)) => reply,
        other => panic!("expected a complete reply, got {other:?}"),
    }
}

fn sse_event(json: &str) -> String {
    format!("data: {json}\r\n\r\n")
}

fn gemini_text(text: &str) -> String {
    sse_event(&format!(
        r#"{{"candidates":[{{"content":{{"parts":[{{"text":"{text}"}}]}}}}]}}"#
    ))
}

fn gemini_stop() -> String {
    sse_event(
        r#"{"candidates":[{"content":{"parts":[{"text":""}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":3}}"#,
    )
}

async fn request_count(server: &MockServer) -> usize {
    server.received_requests().await.map_or(0, |r| r.len())
}

// ---------- Ollama ----------

#[tokio::test]
async fn ollama_streams_ndjson() {
    let server = MockServer::start().await;
    let body = concat!(
        r#"{"message":{"role":"assistant","content":"Hel"},"done":false}"#,
        "\n",
        r#"{"message":{"role":"assistant","content":"lo 👋"},"done":false}"#,
        "\n",
        r#"{"message":{"role":"assistant","content":""},"done":true,"eval_count":42,"eval_duration":512000000}"#,
        "\n",
    );
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(serde_json::json!({
            "model": "llama3.2",
            "stream": true,
            "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "application/x-ndjson"))
        .expect(1)
        .mount(&server)
        .await;

    let (result, seen) = run(&ollama(&server), "llama3.2").await;
    let reply = complete(result);
    assert_eq!(reply.text, "Hello 👋");
    assert_eq!(seen, "Hello 👋");
    assert_eq!(reply.usage.output_tokens, Some(42));
    let rate = reply.tokens_per_second().unwrap();
    assert!((rate - 42.0 / 0.512).abs() < 0.01, "{rate}");
}

#[tokio::test]
async fn ollama_unknown_model() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(404)
                .set_body_string(r#"{"error":"model \"nope\" not found, try pulling it first"}"#),
        )
        .mount(&server)
        .await;

    let (result, _) = run(&ollama(&server), "nope").await;
    let err = result.unwrap_err();
    assert!(matches!(&err, LlmError::ModelNotFound(m) if m == "nope"));
    assert_eq!(
        err.to_string(),
        "model 'nope' not found: run `ollama pull nope`"
    );
}

#[tokio::test]
async fn ollama_down_gives_a_hint() {
    // Bind then drop a listener to get a port nothing listens on.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let provider = Provider::Ollama {
        base_url: format!("http://127.0.0.1:{port}"),
    };

    let (result, _) = run(&provider, "llama3.2").await;
    let err = result.unwrap_err();
    assert!(matches!(err, LlmError::Connect { .. }), "{err:?}");
    assert!(err.to_string().contains("is `ollama serve` running?"));
}

#[tokio::test]
async fn ollama_broken_stream_is_an_error() {
    let server = MockServer::start().await;
    let body = concat!(
        r#"{"message":{"role":"assistant","content":"Hel"},"done":false}"#,
        "\n"
    );
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "application/x-ndjson"))
        .mount(&server)
        .await;

    let (result, seen) = run(&ollama(&server), "llama3.2").await;
    assert!(matches!(result, Err(LlmError::StreamEnded)), "{result:?}");
    assert_eq!(seen, "Hel", "partial text was still shown");
}

// ---------- Gemini ----------

#[tokio::test]
async fn gemini_streams_sse() {
    let server = MockServer::start().await;
    let body = format!(
        "{}{}{}",
        gemini_text("Hello"),
        gemini_text(", world"),
        gemini_stop()
    );
    Mock::given(method("POST"))
        .and(path(GEMINI_PATH))
        .and(query_param("alt", "sse"))
        .and(header("x-goog-api-key", "test-key"))
        .and(body_partial_json(serde_json::json!({
            "systemInstruction": {"parts": [{"text": "be brief"}]},
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;

    let (result, seen) = run(&gemini(&server), "gemini-2.5-flash").await;
    let reply = complete(result);
    assert_eq!(reply.text, "Hello, world");
    assert_eq!(seen, "Hello, world");
    assert_eq!(reply.usage.output_tokens, Some(3));
    assert!(reply.usage.note.is_none());
}

#[tokio::test]
async fn gemini_retries_429_then_succeeds() {
    let server = MockServer::start().await;
    let quota = r#"{"error":{"code":429,"message":"Quota exceeded","details":[
        {"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0s"}]}}"#;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_string(quota))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(gemini_text("ok") + &gemini_stop(), "text/event-stream"),
        )
        .mount(&server)
        .await;

    let (result, _) = run(&gemini(&server), "gemini-2.5-flash").await;
    assert_eq!(complete(result).text, "ok");
    assert_eq!(request_count(&server).await, 2);
}

#[tokio::test]
async fn gemini_gives_up_after_max_attempts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(503).set_body_string(r#"{"error":{"message":"overloaded"}}"#),
        )
        .mount(&server)
        .await;

    let (result, _) = run(&gemini(&server), "gemini-2.5-flash").await;
    assert!(matches!(
        result,
        Err(LlmError::Http {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..
        })
    ));
    assert_eq!(request_count(&server).await, 3);
}

#[tokio::test]
async fn gemini_bad_key_is_not_retried() {
    let server = MockServer::start().await;
    let body = r#"{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}"#;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_string(body))
        .expect(1)
        .mount(&server)
        .await;

    let (result, _) = run(&gemini(&server), "gemini-2.5-flash").await;
    let err = result.unwrap_err();
    assert_eq!(
        err.to_string(),
        "Gemini returned 400 Bad Request: API key not valid. Please pass a valid API key."
    );
    assert!(!err.to_string().contains("test-key"));
}

#[tokio::test]
async fn gemini_cut_off_final_event_is_an_error() {
    let server = MockServer::start().await;
    // Final event has no closing blank line, so its finishReason never arrives.
    let body = gemini_text("Hel") + "data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n";
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;

    let (result, _) = run(&gemini(&server), "gemini-2.5-flash").await;
    assert!(matches!(result, Err(LlmError::StreamEnded)), "{result:?}");
}

#[tokio::test]
async fn gemini_max_tokens_is_reported() {
    let server = MockServer::start().await;
    let body =
        gemini_text("partial") + &sse_event(r#"{"candidates":[{"finishReason":"MAX_TOKENS"}]}"#);
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;

    let (result, _) = run(&gemini(&server), "gemini-2.5-flash").await;
    let reply = complete(result);
    assert_eq!(reply.text, "partial");
    assert!(reply.usage.note.unwrap().contains("MAX_TOKENS"));
}

// ---------- cancellation ----------

#[tokio::test]
async fn cancel_stops_the_reply() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(gemini_text("never") + &gemini_stop(), "text/event-stream")
                .set_delay(Duration::from_secs(5)),
        )
        .mount(&server)
        .await;

    let opts = ChatOptions {
        model: "gemini-2.5-flash".into(),
        temperature: None,
    };
    let result = stream_reply(
        &reqwest::Client::new(),
        &gemini(&server),
        &opts,
        &history(),
        &settings(),
        |_| panic!("no text expected"),
        tokio::time::sleep(Duration::from_millis(50)),
    )
    .await;
    assert!(matches!(result, Ok(Outcome::Cancelled)), "{result:?}");
}
