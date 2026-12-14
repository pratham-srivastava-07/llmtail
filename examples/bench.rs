//! Benchmarks.
//!
//!     cargo run --release --example bench              # offline: stream parser throughput
//!     cargo run --release --example bench -- --live    # also Gemini latency (5 requests)
//!
//! Offline numbers measure only this crate's parsing. Live numbers include the network
//! and Gemini's queueing, so they vary from run to run.

use std::hint::black_box;
use std::time::{Duration, Instant};

use streaming_llm::chat::{Outcome, StreamSettings, stream_reply};
use streaming_llm::message::{Message, Role};
use streaming_llm::ollama::LineSplitter;
use streaming_llm::provider::{ChatOptions, Provider};
use streaming_llm::sse_parser::SseParser;

const EVENTS: usize = 20_000;
const RUNS: usize = 5;
const LIVE_RUNS: usize = 5;
const LIVE_PROMPT: &str = "Write about 300 words on the history of the printing press.";

/// Gemini-shaped SSE events with multi-byte UTF-8 in every one.
fn sse_corpus() -> Vec<u8> {
    (0..EVENTS)
        .map(|i| {
            format!(
                "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"piece {i} héllo 👋 日本語 \"}}]}}}}]}}\r\n\r\n"
            )
        })
        .collect::<String>()
        .into_bytes()
}

/// Ollama-shaped NDJSON lines.
fn ndjson_corpus() -> Vec<u8> {
    (0..EVENTS)
        .map(|i| {
            format!("{{\"message\":{{\"role\":\"assistant\",\"content\":\"piece {i} héllo 👋 日本語 \"}},\"done\":false}}\n")
        })
        .collect::<String>()
        .into_bytes()
}

/// Best of `RUNS`, in MB/s. `parse` returns how many events it saw, as a sanity check.
fn throughput(corpus: &[u8], chunk: usize, parse: impl Fn(&[u8], usize) -> usize) -> f64 {
    assert_eq!(parse(corpus, chunk), EVENTS, "parser lost events");
    (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            black_box(parse(black_box(corpus), chunk));
            corpus.len() as f64 / start.elapsed().as_secs_f64() / 1e6
        })
        .fold(0.0, f64::max)
}

fn parse_sse(corpus: &[u8], chunk: usize) -> usize {
    let mut parser = SseParser::new();
    corpus.chunks(chunk).map(|c| parser.push(c).len()).sum()
}

fn parse_sse_json(corpus: &[u8], chunk: usize) -> usize {
    let mut parser = SseParser::new();
    corpus
        .chunks(chunk)
        .flat_map(|c| parser.push(c))
        .filter(|data| serde_json::from_str::<serde_json::Value>(data).is_ok())
        .count()
}

fn parse_ndjson(corpus: &[u8], chunk: usize) -> usize {
    let mut lines = LineSplitter::default();
    corpus.chunks(chunk).map(|c| lines.push(c).len()).sum()
}

fn offline() {
    let sse = sse_corpus();
    let ndjson = ndjson_corpus();
    println!(
        "Stream parsing ({EVENTS} events, SSE {:.1} MB, NDJSON {:.1} MB, best of {RUNS})\n",
        sse.len() as f64 / 1e6,
        ndjson.len() as f64 / 1e6
    );
    println!(
        "{:<28} {:>14} {:>14}",
        "parser", "1-byte chunks", "4 KiB chunks"
    );
    for (name, corpus, parse) in [
        ("SSE parser", &sse, parse_sse as fn(&[u8], usize) -> usize),
        ("SSE parser + JSON decode", &sse, parse_sse_json),
        ("NDJSON line splitter", &ndjson, parse_ndjson),
    ] {
        println!(
            "{name:<28} {:>9.0} MB/s {:>9.0} MB/s",
            throughput(corpus, 1, parse),
            throughput(corpus, 4096, parse)
        );
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn summary(name: &str, mut values: Vec<f64>, unit: &str) {
    if values.is_empty() {
        println!("{name:<22} -");
        return;
    }
    values.sort_by(f64::total_cmp);
    println!(
        "{name:<22} p50 {:>7.2}{unit}   p90 {:>7.2}{unit}   (n={})",
        percentile(&values, 0.5),
        percentile(&values, 0.9),
        values.len()
    );
}

async fn live() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();
    let provider = Provider::gemini_from_env(None)?;
    let opts = ChatOptions {
        model: provider.default_model().to_owned(),
        temperature: Some(0.7),
    };
    let client = reqwest::Client::new();
    let settings = StreamSettings::default();
    let history = [Message::new(Role::User, LIVE_PROMPT)];

    println!(
        "\nGemini live latency · {} · {LIVE_RUNS} runs of a ~300-word reply\n",
        opts.model
    );
    let (mut ttft, mut tps, mut total, mut tokens, mut pieces) =
        (vec![], vec![], vec![], vec![], vec![]);

    for run in 1..=LIVE_RUNS {
        let mut count = 0usize;
        let result = stream_reply(
            &client,
            &provider,
            &opts,
            &history,
            &settings,
            |_| count += 1,
            std::future::pending(),
        )
        .await;
        match result {
            Ok(Outcome::Complete(r)) => {
                println!(
                    "  run {run}: {count:>3} pieces · {:>4} tokens · first token {:.2}s · total {:.2}s",
                    r.usage.output_tokens.unwrap_or(0),
                    r.time_to_first_token.map_or(0.0, |t| t.as_secs_f64()),
                    r.elapsed.as_secs_f64()
                );
                ttft.extend(r.time_to_first_token.map(|t| t.as_secs_f64()));
                tps.extend(r.tokens_per_second());
                total.push(r.elapsed.as_secs_f64());
                tokens.extend(r.usage.output_tokens.map(|n| n as f64));
                pieces.push(count as f64);
            }
            Ok(Outcome::Cancelled) => println!("  run {run}: cancelled"),
            Err(e) => println!("  run {run}: error: {e}"),
        }
        // Stay well under the free tier's per-minute limit.
        tokio::time::sleep(Duration::from_secs(2)).await;
    }

    println!();
    summary("time to first token", ttft, "s");
    summary("streaming rate", tps, " tok/s");
    summary("total time", total, "s");
    summary("output tokens", tokens, "");
    summary("pieces per reply", pieces, "");
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    offline();
    if std::env::args().any(|a| a == "--live") {
        live().await?;
    }
    Ok(())
}
