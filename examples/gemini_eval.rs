//! Live evals against the real Gemini API.
//!
//! Not part of `cargo test`, which never touches the network. Run:
//!     cargo run --release --example gemini_eval [-- --model gemini-2.5-flash]
//!
//! Makes 9 requests (one with a bad key). The free tier allows about 10 per minute
//! for gemini-2.5-flash; a 429 is retried by the client.

use std::time::{Duration, Instant};

use streaming_llm::chat::{Outcome, Reply, StreamSettings, stream_reply};
use streaming_llm::error::LlmError;
use streaming_llm::message::{Message, Role};
use streaming_llm::provider::{ChatOptions, GEMINI_URL, Provider};
use tokio::sync::oneshot;

const LONG_PROMPT: &str = "Explain in about 200 words how ocean tides work.";

struct Ctx {
    client: reqwest::Client,
    provider: Provider,
    model: String,
    settings: StreamSettings,
}

struct Run {
    result: Result<Outcome, LlmError>,
    pieces: usize,
    elapsed: Duration,
}

struct Report {
    name: &'static str,
    pass: bool,
    detail: String,
    reply: Option<Stats>,
}

struct Stats {
    pieces: usize,
    ttft: Option<Duration>,
    tps: Option<f64>,
    total: Duration,
}

impl Ctx {
    async fn ask(&self, history: &[Message]) -> Run {
        self.ask_with(&self.provider, &self.model, history, false)
            .await
    }

    /// One reply. With `cancel_after_first`, cancels as soon as the first piece arrives.
    async fn ask_with(
        &self,
        provider: &Provider,
        model: &str,
        history: &[Message],
        cancel_after_first: bool,
    ) -> Run {
        let opts = ChatOptions {
            model: model.to_owned(),
            temperature: Some(0.0),
        };
        let (tx, rx) = oneshot::channel::<()>();
        let mut tx = Some(tx);
        let mut pieces = 0;
        let cancel = async move {
            if cancel_after_first {
                let _ = rx.await;
            } else {
                std::future::pending::<()>().await;
            }
        };

        let start = Instant::now();
        let result = stream_reply(
            &self.client,
            provider,
            &opts,
            history,
            &self.settings,
            |_| {
                pieces += 1;
                if let Some(tx) = tx.take() {
                    let _ = tx.send(());
                }
            },
            cancel,
        )
        .await;
        Run {
            result,
            pieces,
            elapsed: start.elapsed(),
        }
    }
}

fn user(text: &str) -> Message {
    Message::new(Role::User, text)
}

/// Grades a run that should complete. Anything else is a failure with the reason.
fn judge(
    name: &'static str,
    run: Run,
    check: impl FnOnce(&Reply, usize) -> (bool, String),
) -> Report {
    match run.result {
        Ok(Outcome::Complete(reply)) => {
            let (pass, detail) = check(&reply, run.pieces);
            Report {
                name,
                pass,
                detail,
                reply: Some(Stats {
                    pieces: run.pieces,
                    ttft: reply.time_to_first_token,
                    tps: reply.tokens_per_second(),
                    total: reply.elapsed,
                }),
            }
        }
        Ok(Outcome::Cancelled) => Report {
            name,
            pass: false,
            detail: "unexpectedly cancelled".into(),
            reply: None,
        },
        Err(e) => Report {
            name,
            pass: false,
            detail: format!("error: {e}"),
            reply: None,
        },
    }
}

fn short(text: &str) -> String {
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match one_line.char_indices().nth(40) {
        Some((end, _)) => format!("{}…", &one_line[..end]),
        None => one_line,
    }
}

// ---------- cases ----------

async fn streams_in_pieces(ctx: &Ctx) -> Report {
    let run = ctx.ask(&[user(LONG_PROMPT)]).await;
    judge("streams in pieces", run, |r, pieces| {
        let pass = pieces >= 5 && r.usage.note.is_none();
        (
            pass,
            format!("{pieces} pieces, {} chars", r.text.chars().count()),
        )
    })
}

async fn exact_answer(ctx: &Ctx) -> Report {
    let run = ctx
        .ask(&[user("What is 17 * 23? Reply with only the number.")])
        .await;
    judge("exact answer", run, |r, _| {
        (r.text.trim() == "391", format!("got {:?}", short(&r.text)))
    })
}

async fn system_prompt(ctx: &Ctx) -> Report {
    let history = [
        Message::new(
            Role::System,
            "Reply only in UPPERCASE letters. Never use lowercase.",
        ),
        user("Name three fruits."),
    ];
    let run = ctx.ask(&history).await;
    judge("system prompt obeyed", run, |r, _| {
        (
            !r.text.chars().any(char::is_lowercase),
            format!("got {:?}", short(&r.text)),
        )
    })
}

async fn multi_turn_memory(ctx: &Ctx) -> Report {
    let mut history = vec![user(
        "My secret word is 'pumpernickel'. Reply with just OK.",
    )];
    let first = ctx.ask(&history).await;
    let Ok(Outcome::Complete(reply)) = first.result else {
        return judge("multi-turn memory", first, |_, _| (false, String::new()));
    };
    history.push(Message::new(Role::Assistant, reply.text));
    history.push(user("What is my secret word? Reply with one word."));

    let run = ctx.ask(&history).await;
    judge("multi-turn memory", run, |r, _| {
        (
            r.text.to_lowercase().contains("pumpernickel"),
            format!("got {:?}", short(&r.text)),
        )
    })
}

async fn utf8_round_trip(ctx: &Ctx) -> Report {
    const SAMPLES: [&str; 4] = ["Grüße", "👋", "日本語", "مرحبا"];
    let prompt = format!(
        "Repeat exactly this text and nothing else: {}",
        SAMPLES.join(" ")
    );
    let run = ctx.ask(&[user(&prompt)]).await;
    judge("UTF-8 intact", run, |r, _| {
        let missing: Vec<_> = SAMPLES.iter().filter(|s| !r.text.contains(*s)).collect();
        let pass = missing.is_empty() && !r.text.contains('\u{FFFD}');
        let detail = if pass {
            format!("got {:?}", short(&r.text))
        } else {
            format!("missing {missing:?} in {:?}", short(&r.text))
        };
        (pass, detail)
    })
}

async fn cancel_mid_reply(ctx: &Ctx) -> Report {
    let run = ctx
        .ask_with(&ctx.provider, &ctx.model, &[user(LONG_PROMPT)], true)
        .await;
    let name = "cancel mid-reply";
    match run.result {
        Ok(Outcome::Cancelled) => Report {
            name,
            pass: run.pieces >= 1,
            detail: format!(
                "stopped after {} piece(s) at {:.2}s",
                run.pieces,
                run.elapsed.as_secs_f64()
            ),
            reply: None,
        },
        Ok(Outcome::Complete(_)) => Report {
            name,
            pass: false,
            detail: "reply finished, cancel ignored".into(),
            reply: None,
        },
        Err(e) => Report {
            name,
            pass: false,
            detail: format!("error: {e}"),
            reply: None,
        },
    }
}

async fn unknown_model(ctx: &Ctx) -> Report {
    let run = ctx
        .ask_with(&ctx.provider, "gemini-does-not-exist", &[user("hi")], false)
        .await;
    let name = "unknown model: clear error";
    match run.result {
        Err(e @ LlmError::Http { status, .. }) if status == 404 => Report {
            name,
            pass: true,
            detail: short(&e.to_string()),
            reply: None,
        },
        Err(e) => Report {
            name,
            pass: false,
            detail: format!("unexpected error: {e}"),
            reply: None,
        },
        Ok(_) => Report {
            name,
            pass: false,
            detail: "request succeeded".into(),
            reply: None,
        },
    }
}

async fn bad_key(ctx: &Ctx) -> Report {
    const FAKE_KEY: &str = "invalid-key-for-eval";
    let provider = Provider::Gemini {
        base_url: GEMINI_URL.to_owned(),
        api_key: FAKE_KEY.to_owned(),
    };
    let run = ctx
        .ask_with(&provider, &ctx.model, &[user("hi")], false)
        .await;
    let name = "bad key: clear error";
    match run.result {
        Err(e @ LlmError::Http { status, .. }) if status == 400 || status == 403 => {
            let message = e.to_string();
            let leaked = message.contains(FAKE_KEY);
            Report {
                name,
                pass: !leaked,
                detail: if leaked {
                    "key appears in the error".into()
                } else {
                    short(&message)
                },
                reply: None,
            }
        }
        Err(e) => Report {
            name,
            pass: false,
            detail: format!("unexpected error: {e}"),
            reply: None,
        },
        Ok(_) => Report {
            name,
            pass: false,
            detail: "request succeeded".into(),
            reply: None,
        },
    }
}

// ---------- runner ----------

fn print_row(r: &Report) {
    let stats = match &r.reply {
        Some(s) => format!(
            "{:>4} {:>8} {:>8} {:>7}",
            s.pieces,
            s.ttft
                .map_or("-".into(), |t| format!("{:.2}s", t.as_secs_f64())),
            s.tps.map_or("-".into(), |t| format!("{t:.0}")),
            format!("{:.2}s", s.total.as_secs_f64()),
        ),
        None => format!("{:>4} {:>8} {:>8} {:>7}", "", "", "", ""),
    };
    println!(
        "{:<4} {:<27} {stats}  {}",
        if r.pass { "PASS" } else { "FAIL" },
        r.name,
        r.detail
    );
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();
    let model = std::env::args()
        .skip_while(|a| a != "--model")
        .nth(1)
        .unwrap_or_else(|| "gemini-2.5-flash".to_owned());

    let ctx = Ctx {
        client: reqwest::Client::new(),
        provider: Provider::gemini_from_env(None)?,
        model,
        settings: StreamSettings::default(),
    };

    println!("Gemini live eval · {}\n", ctx.model);
    println!(
        "{:<4} {:<27} {:>4} {:>8} {:>8} {:>7}  detail",
        "", "case", "pcs", "ttft", "tok/s", "total"
    );

    // Sequential on purpose: the free tier is rate-limited.
    let mut reports = Vec::new();
    for report in [
        streams_in_pieces(&ctx).await,
        exact_answer(&ctx).await,
        system_prompt(&ctx).await,
        multi_turn_memory(&ctx).await,
        utf8_round_trip(&ctx).await,
        cancel_mid_reply(&ctx).await,
        unknown_model(&ctx).await,
        bad_key(&ctx).await,
    ] {
        print_row(&report);
        reports.push(report);
    }

    let passed = reports.iter().filter(|r| r.pass).count();
    let mut ttfts: Vec<f64> = reports
        .iter()
        .filter_map(|r| r.reply.as_ref()?.ttft.map(|t| t.as_secs_f64()))
        .collect();
    ttfts.sort_by(f64::total_cmp);
    let median = ttfts
        .get(ttfts.len() / 2)
        .map_or("-".into(), |t| format!("{t:.2}s"));

    println!(
        "\n{passed}/{} passed · median time to first token {median}",
        reports.len()
    );
    if passed != reports.len() {
        std::process::exit(1);
    }
    Ok(())
}
