# streaming-llm

A terminal chat client that streams replies token by token from a local model (Ollama) or Gemini.

<!-- Demo GIF: record with `vhs` or `asciinema`, then add it here. -->

## Run

```sh
# Local model
ollama pull llama3.2
cargo run --release

# Gemini (key from AI Studio, read from the environment only)
export GEMINI_API_KEY=...          # PowerShell: $env:GEMINI_API_KEY = "..."
cargo run --release -- --provider gemini
```

Flags: `--provider ollama|gemini`, `--model`, `--system`, `--temperature`, `--base-url`.

In the chat:

| Input | Effect |
|---|---|
| `/clear` | forget the conversation (keeps the system prompt) |
| `/model <name>` | switch model |
| `/save <file>` | write the conversation to JSON (no key, no headers) |
| `/exit`, Ctrl+C at the prompt, EOF | quit |
| Ctrl+C during a reply | stop the reply, back to the prompt |

After each reply a dim line shows tokens, tokens per second, time to first token and total time.

## How it works

What every file does and why: [`ARCHITECTURE.md`](ARCHITECTURE.md).

| File | Role |
|---|---|
| `src/sse_parser.rs` | SSE parser with no I/O: bytes in, event data out |
| `src/ollama.rs` | Ollama request, NDJSON line splitter and decoder |
| `src/gemini.rs` | Gemini request (role mapping, `systemInstruction`) and SSE decoder |
| `src/provider.rs` | `Provider` enum, common `StreamEvent`, retrying send |
| `src/chat.rs` | drives one reply: Ctrl+C, idle timeout, time to first token |
| `src/main.rs` | CLI, prompt loop, slash commands |

- Bytes are buffered until a full line arrives, so a chunk that splits a line or a UTF-8 character never breaks the output.
- 429 and 503 are retried up to 3 times with exponential backoff and jitter, honouring Gemini's `retryDelay`. Retries happen only before the first token. 400, 401 and 403 are never retried.
- There is no total request timeout. A per-chunk idle timeout (60 s) catches stalled streams.
- A cancelled or failed reply is dropped from history together with its question, so the next request never carries a half answer.
- The Gemini key is sent as the `x-goog-api-key` header, never in the URL, and is marked sensitive.

## Tests

```sh
cargo test                          # no network: HTTP tests use wiremock fakes
cargo clippy --all-targets -- -D warnings
```

Live evals against the real Gemini API (needs `GEMINI_API_KEY`, makes 9 requests):

```sh
cargo run --release --example gemini_eval [-- --model gemini-2.5-flash]
```

They check that replies stream in pieces, a system prompt is obeyed, earlier turns are remembered,
non-English text and emoji survive, Ctrl+C-style cancel stops a reply, and a bad model or key gives a
clean error with the key never shown. Exit code 1 if any case fails.

## Benchmarks

```sh
cargo run --release --example bench              # offline parser throughput
cargo run --release --example bench -- --live    # + Gemini latency, 5 requests
```

Measured 2026-12-14 on an Intel i7-12700H, Windows 11, home connection.
Method, caveats and raw results: [`benchmarks/`](benchmarks/).

**Gemini (`gemini-2.5-flash`), ~300-word reply, 4 successful runs of 5:**

| Metric | p50 | p90 |
|---|---|---|
| Time to first token | 0.83 s | 1.27 s |
| Streaming rate (first to last piece) | 212 tok/s | 278 tok/s |
| Total time | 2.63 s | 2.63 s |
| Output tokens | 369 | 378 |
| Pieces per reply | 17 | 18 |

Gemini sends a few tokens per piece, so text appears in about 17 bursts over ~1.8 s rather than one token at a time.
The streaming rate is measured by the client and includes network time.
Time to first token includes the model's thinking time.

**Stream parsing (20,000 events with multi-byte UTF-8, best of 5):**

| Parser | 1-byte chunks | 4 KiB chunks |
|---|---|---|
| SSE parser | 54 MB/s | 138 MB/s |
| SSE parser + JSON decode | 30 MB/s | 60 MB/s |
| NDJSON line splitter | 29 MB/s | 543 MB/s |

A 300-token reply is about 30 KB of SSE, so parsing costs well under 1 ms of the ~2.6 s a reply takes:
the network and the model are the whole latency.

Ollama has not been benchmarked yet.

## CI

- `.github/workflows/ci.yml`: on every push and pull request, tests on Linux, Windows and macOS,
  `cargo fmt --check`, clippy with `-D warnings`, and the offline parser benchmark in the job summary.
  No network calls.
- `.github/workflows/live-eval.yml`: manual or weekly (Monday 06:00 UTC). Runs the live Gemini evals
  and latency benchmark. Needs the repository secret `GEMINI_API_KEY`; skips with a warning without it.
  Never runs on pull requests, so the key is not exposed to forks.
