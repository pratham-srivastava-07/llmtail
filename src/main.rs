use std::io::{IsTerminal, Write};
use std::time::Duration;

use anyhow::Context;
use clap::{Parser, ValueEnum};
use tokio::sync::mpsc;

use streaming_llm::chat::{Outcome, Reply, StreamSettings, stream_reply};
use streaming_llm::message::{Message, Role};
use streaming_llm::provider::{ChatOptions, OLLAMA_URL, Provider};

/// Chat with a local (Ollama) or hosted (Gemini) LLM, streamed token by token.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Backend to talk to
    #[arg(long, value_enum, default_value_t = ProviderKind::Ollama)]
    provider: ProviderKind,

    /// Model name [default: llama3.2 for Ollama, gemini-2.5-flash for Gemini]
    #[arg(long)]
    model: Option<String>,

    /// System prompt, sent before the conversation
    #[arg(long)]
    system: Option<String>,

    /// Sampling temperature
    #[arg(long)]
    temperature: Option<f32>,

    /// API base URL, e.g. a remote Ollama host
    #[arg(long)]
    base_url: Option<String>,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProviderKind {
    Ollama,
    Gemini,
}

const HELP: &str = "\
/clear          forget the conversation (keeps the system prompt)
/model <name>   switch model
/save <file>    write the conversation to a JSON file
/exit           quit (also Ctrl+C at the prompt, or Ctrl+D / Ctrl+Z then Enter)";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Load .env if present (it is gitignored). Real environment variables win over it.
    let _ = dotenvy::dotenv();
    let args = Args::parse();

    let provider = match args.provider {
        ProviderKind::Ollama => Provider::Ollama {
            base_url: args.base_url.unwrap_or_else(|| OLLAMA_URL.to_owned()),
        },
        ProviderKind::Gemini => Provider::gemini_from_env(args.base_url)?,
    };
    let mut opts = ChatOptions {
        model: args
            .model
            .unwrap_or_else(|| provider.default_model().to_owned()),
        temperature: args.temperature,
    };

    // Connect timeout only. A total timeout would kill long replies;
    // a stall mid-reply is caught by the per-chunk idle timeout instead.
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()
        .context("building the HTTP client")?;
    let settings = StreamSettings::default();

    let mut history = Vec::new();
    if let Some(system) = args.system {
        history.push(Message::new(Role::System, system));
    }

    eprintln!(
        "{} · {}  (/help for commands, Ctrl+C stops a reply, Ctrl+C at the prompt quits)",
        provider.name(),
        opts.model
    );

    let mut input_lines = spawn_stdin_reader();

    loop {
        print!("> ");
        std::io::stdout().flush()?;

        let line = tokio::select! {
            line = input_lines.recv() => line,
            () = ctrl_c() => {
                println!();
                break;
            }
        };
        let Some(line) = line else {
            println!(); // EOF
            break;
        };
        let line = line.context("reading stdin")?;
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input.starts_with('/') {
            match handle_command(input, &mut history, &mut opts) {
                Flow::Exit => break,
                Flow::Continue => continue,
            }
        }

        history.push(Message::new(Role::User, input));

        let mut printed = false;
        let result = stream_reply(
            &client,
            &provider,
            &opts,
            &history,
            &settings,
            |piece| {
                printed = true;
                print!("{piece}");
                // stdout is line-buffered: without a flush the reply appears all at once.
                let _ = std::io::stdout().flush();
            },
            ctrl_c(),
        )
        .await;
        if printed {
            println!();
        }

        // History only holds complete exchanges. A cancelled, failed or empty reply is
        // dropped together with the question, so the next request never carries a
        // half answer as if it were whole. The user can ask again.
        match result {
            Ok(Outcome::Complete(reply)) => {
                print_stats(&reply);
                if reply.text.is_empty() {
                    history.pop();
                } else {
                    history.push(Message::new(Role::Assistant, reply.text));
                }
            }
            Ok(Outcome::Cancelled) => {
                dim("cancelled");
                history.pop();
            }
            Err(e) => {
                eprintln!("error: {e}");
                history.pop();
            }
        }
    }

    Ok(())
}

/// Reads stdin lines on a plain thread and sends them over a channel, so the prompt can
/// race input against Ctrl+C. A plain thread rather than tokio's stdin: a blocking read
/// inside the runtime would keep the program from exiting until Enter is pressed.
fn spawn_stdin_reader() -> mpsc::UnboundedReceiver<std::io::Result<String>> {
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    rx
}

/// Completes on Ctrl+C. If the handler cannot be installed, never completes,
/// instead of cancelling every reply at once.
async fn ctrl_c() {
    if tokio::signal::ctrl_c().await.is_err() {
        std::future::pending::<()>().await;
    }
}

enum Flow {
    Continue,
    Exit,
}

fn handle_command(input: &str, history: &mut Vec<Message>, opts: &mut ChatOptions) -> Flow {
    let (command, arg) = match input.split_once(char::is_whitespace) {
        Some((c, a)) => (c, a.trim()),
        None => (input, ""),
    };

    match (command, arg) {
        ("/exit" | "/quit", _) => return Flow::Exit,
        ("/clear", _) => {
            history.retain(|m| m.role == Role::System);
            dim("history cleared");
        }
        ("/model", "") => dim(&format!("model: {}  (usage: /model <name>)", opts.model)),
        ("/model", name) => {
            opts.model = name.to_owned();
            dim(&format!("model: {name}"));
        }
        ("/save", "") => eprintln!("usage: /save <file>"),
        ("/save", path) => match save(path, history) {
            Ok(()) => dim(&format!("saved {} messages to {path}", history.len())),
            Err(e) => eprintln!("error: {e:#}"),
        },
        ("/help", _) => eprintln!("{HELP}"),
        _ => eprintln!("unknown command {command}, try /help"),
    }
    Flow::Continue
}

/// Writes only the messages: no key, no headers.
fn save(path: &str, history: &[Message]) -> anyhow::Result<()> {
    let json = serde_json::to_string_pretty(history)?;
    std::fs::write(path, json).with_context(|| format!("could not write {path}"))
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

/// Status line on stderr, dimmed when it goes to a terminal.
fn dim(text: &str) {
    if std::io::stderr().is_terminal() {
        eprintln!("\x1b[2m[{text}]\x1b[0m");
    } else {
        eprintln!("[{text}]");
    }
}
