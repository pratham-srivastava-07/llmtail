//! Scripted demo for recording: types each prompt, streams the reply live, shows stats.
//!
//!     cargo run --release --example demo [-- --model gemini-2.5-flash]
//!
//! Makes 5 Gemini requests. Shows long streaming, multi-turn memory,
//! non-English text, code, and cancelling a reply mid-stream.

use std::io::{IsTerminal, Write};
use std::time::Duration;

use streaming_llm::chat::{Outcome, Reply, StreamSettings, stream_reply};
use streaming_llm::message::{Message, Role};
use streaming_llm::provider::{ChatOptions, Provider};

struct Turn {
    prompt: &'static str,
    /// Cancel the reply after this long, as Ctrl+C would.
    cancel_after: Option<Duration>,
}

const TURNS: &[Turn] = &[
    Turn {
        prompt: "Write a 400-word short story about a lighthouse keeper who finds a message in a bottle.",
        cancel_after: None,
    },
    Turn {
        prompt: "Now retell that story as a single haiku.",
        cancel_after: None,
    },
    Turn {
        prompt: "Translate the haiku into Japanese, Hindi and Arabic, one per line.",
        cancel_after: None,
    },
    Turn {
        prompt: "Write a Rust function that counts word frequencies in a string, with a unit test.",
        cancel_after: None,
    },
    Turn {
        prompt: "Write every number from 1 to 300 in words, one per line.",
        cancel_after: Some(Duration::from_secs(4)),
    },
];

const SYSTEM: &str = "You are a helpful assistant. Use plain text, no Markdown headings.";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();
    let provider = Provider::gemini_from_env(None)?;
    let model = std::env::args()
        .skip_while(|a| a != "--model")
        .nth(1)
        .unwrap_or_else(|| provider.default_model().to_owned());
    let opts = ChatOptions {
        model,
        temperature: Some(0.7),
    };
    let client = reqwest::Client::new();
    let settings = StreamSettings::default();

    let mut history = vec![Message::new(Role::System, SYSTEM)];
    dim(&format!(
        "{} · {} · system: {SYSTEM}",
        provider.name(),
        opts.model
    ));

    for turn in TURNS {
        println!();
        type_prompt(turn.prompt).await;
        history.push(Message::new(Role::User, turn.prompt));

        let cancel = async {
            match turn.cancel_after {
                Some(after) => tokio::time::sleep(after).await,
                None => std::future::pending().await,
            }
        };
        let result = stream_reply(
            &client,
            &provider,
            &opts,
            &history,
            &settings,
            |piece| {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            },
            cancel,
        )
        .await;
        println!();

        match result {
            Ok(Outcome::Complete(reply)) => {
                print_stats(&reply);
                history.push(Message::new(Role::Assistant, reply.text));
            }
            Ok(Outcome::Cancelled) => {
                dim("^C  cancelled: connection closed, back to the prompt");
                history.pop();
            }
            Err(e) => {
                eprintln!("error: {e}");
                history.pop();
            }
        }
        tokio::time::sleep(Duration::from_millis(800)).await;
    }
    Ok(())
}

/// Types the prompt out like a person would, so it reads well on a recording.
async fn type_prompt(prompt: &str) {
    print!("> ");
    for c in prompt.chars() {
        print!("{c}");
        let _ = std::io::stdout().flush();
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    println!();
    tokio::time::sleep(Duration::from_millis(300)).await;
}

fn print_stats(reply: &Reply) {
    if let Some(note) = &reply.usage.note {
        eprintln!("warning: {note}");
    }
    let mut parts = Vec::new();
    if let Some(n) = reply.usage.output_tokens {
        parts.push(format!("{n} tokens"));
    }
    if let Some(rate) = reply.tokens_per_second() {
        parts.push(format!("{rate:.1} tok/s"));
    }
    if let Some(t) = reply.time_to_first_token {
        parts.push(format!("first token {:.2}s", t.as_secs_f64()));
    }
    parts.push(format!("total {:.2}s", reply.elapsed.as_secs_f64()));
    dim(&parts.join(" · "));
}

fn dim(text: &str) {
    if std::io::stderr().is_terminal() {
        eprintln!("\x1b[2m[{text}]\x1b[0m");
    } else {
        eprintln!("[{text}]");
    }
}
