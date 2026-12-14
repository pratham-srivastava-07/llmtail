//! Streaming chat client for Ollama (NDJSON) and Gemini (SSE).

pub mod chat;
pub mod error;
pub mod gemini;
pub mod message;
pub mod ollama;
pub mod provider;
pub mod sse_parser;
