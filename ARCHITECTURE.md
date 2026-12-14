# Architecture

What each file does, and why it matters.

## How a reply flows

```
you type a line
  → main.rs          reads it, adds it to the history
  → chat.rs          asks provider.rs to send the history
  → provider.rs      builds the backend's request, retries 429/503, checks the status
  → ollama.rs / gemini.rs + sse_parser.rs
                     turn raw bytes into text pieces and a final "done" with usage stats
  → chat.rs          hands each piece to main.rs, watches for Ctrl+C and stalls
  → main.rs          prints each piece and flushes, then shows stats and saves the reply
```

The library (`src/lib.rs` and the modules under it) never prints. Only `main.rs` and the
examples write to the terminal. That split is what lets the tests drive the real streaming code
without a terminal.

## Source: `src/`

### `main.rs`: the command-line app

Parses the flags (`--provider`, `--model`, `--system`, `--temperature`, `--base-url`), loads `.env`,
and runs the prompt loop. Handles the slash commands `/clear`, `/model`, `/save`, `/help` and `/exit`.
Prints each piece of the reply and flushes stdout after it, then prints a dim stats line.

**Why it matters:** this is everything the user sees. It also decides the history policy: a
cancelled, failed or empty reply is dropped together with its question, so the next request never
carries a half answer. Input is read on a separate thread so Ctrl+C at the prompt can quit at once.

### `lib.rs`: the library root

Declares the public modules.

**Why it matters:** splitting the code into a library and a binary lets `tests/` and `examples/`
use the same streaming code the app uses.

### `chat.rs`: one reply, start to finish

`stream_reply` sends the request, reads the byte stream, feeds it to the right decoder, and calls
`on_text` for each piece. It races every read against a cancel signal and a 60 s idle timeout, and
measures time to first token. Returns `Complete(Reply)` or `Cancelled`. `Reply::tokens_per_second`
computes the speed, and reports nothing when the reply came in one burst.

**Why it matters:** this is the single loop shared by both backends. Returning on cancel drops the
connection, so the server stops generating. The idle timeout replaces a total timeout, which would
kill long replies.

### `provider.rs`: the backends behind one enum

`Provider` is `Ollama` or `Gemini`. It builds each backend's request, sends it, retries 429 and 503
with exponential backoff and jitter (using Gemini's `retryDelay` when present), and turns failures
into clear errors. It also defines the common output, `StreamEvent::Text` and `StreamEvent::Done(Usage)`.

**Why it matters:** retries happen here, before any text is read, so a retry can never print a
reply twice. 400, 401 and 403 are never retried. The Gemini key goes in a header, never in the URL,
and `Provider` has no `Debug` so the key cannot be printed by accident.

### `ollama.rs`: Ollama over NDJSON

Builds the `/api/chat` request and decodes the reply, one JSON object per line. `LineSplitter`
buffers bytes until a full line arrives. Reads `eval_count` and `eval_duration` for stats, flags a
reply cut short by the token limit, and turns an `{"error": ...}` line into an error.

**Why it matters:** a network chunk is not a line. It can hold half a line or several, and can end in
the middle of a UTF-8 character. Decoding only whole lines is what keeps emoji and non-English text intact.

### `gemini.rs`: Gemini over SSE

Builds the `streamGenerateContent` request and decodes each SSE event. All Gemini-specific mapping
lives here: `assistant` becomes `model`, and the system prompt moves into `systemInstruction`.
Every response field is optional, so a blocked prompt (no `candidates`), a missing `parts`, or a part
with no text never crashes. A `finishReason` other than `STOP` is reported to the user.

**Why it matters:** keeps Gemini's quirks out of the rest of the code, and handles safety blocks and
cut-off replies honestly instead of passing them off as complete.

### `sse_parser.rs`: Server-Sent Events parser

`SseParser::push(bytes)` returns the data of every completed event. Handles `\n`, `\r\n` and `\r`
line endings (including a `\r\n` split across two chunks), joins multi-line `data:`, removes exactly
one leading space, and ignores comments and other fields. An event cut off at the end of the stream
is dropped, as the SSE spec says.

**Why it matters:** written from scratch with no I/O, so every edge case is unit-tested by feeding
bytes, including one byte at a time.

### `message.rs`: shared chat types

`Role` (`user`, `system`, `assistant`) and `Message`. Serialized in lowercase, which is what Ollama
expects and what `/save` writes.

**Why it matters:** the one history format both backends start from.

### `error.rs`: error types

`LlmError` covers HTTP errors, unknown model, connection refused, network, parse, mid-stream errors,
idle timeout, a stream that ended early, and a missing or invalid API key. `api_error_message` pulls
the readable message out of an error body (Ollama's `{"error":"..."}` or Gemini's
`{"error":{"message":"..."}}`).

**Why it matters:** every failure becomes one clear line, such as "is `ollama serve` running?" or the
API's own message, instead of a raw dump.

## Tests: `tests/`

### `http.rs`: backends against fake servers

11 tests using wiremock: streaming from both backends, unknown model, Ollama not running, 429 then
success, retries running out, a bad key that is not retried (and does not appear in the error), a
broken stream, `MAX_TOKENS`, and cancelling.

**Why it matters:** checks the HTTP behaviour without a network or a key. `cargo test` never calls a
real API.

### `cli_streaming.rs`: end-to-end streaming

Runs the real binary against a small fake Ollama server that sends 10 pieces, 100 ms apart, with no
newlines. Checks that stdout receives them as separate writes spread over time.

**Why it matters:** the only test that catches a missing `flush()`. Library tests pass their own
`on_text` and never reach `main.rs`. Verified by removing the flush and watching this test fail.

Unit tests also live at the bottom of `sse_parser.rs`, `ollama.rs`, `gemini.rs`, `provider.rs`,
`error.rs` and `chat.rs`.

## Examples: `examples/`

### `gemini_eval.rs`: live evals

Runs 8 checks against the real Gemini API: streaming in pieces, an exact answer, a system prompt,
multi-turn memory, UTF-8, cancelling, unknown model and bad key. Prints a table with timings and
exits with code 1 on any failure. Run: `cargo run --release --example gemini_eval`.

**Why it matters:** the only check against the real API. Mocks can only test the format as we
believe it to be.

### `bench.rs`: benchmarks

Measures parser throughput offline (1-byte and 4 KiB chunks), and with `--live`, Gemini latency over
5 runs: time to first token, streaming rate and total time, as p50 and p90.

**Why it matters:** shows where the time goes. Parsing takes well under 1 ms of a ~2.6 s reply.

### `demo.rs`: scripted demo

Types 5 prompts into one conversation and streams each reply live: a long story, a follow-up that
needs memory, translations, code, and a reply cancelled after 4 s.

**Why it matters:** a repeatable run for recording a GIF or video.

## Project files

| File | What it does | Why it matters |
|---|---|---|
| `Cargo.toml` | Crate name, dependencies, tokio features | Defines the build |
| `Cargo.lock` | Exact dependency versions | CI builds with `--locked`, so builds are reproducible |
| `.gitignore` | Ignores `target/` and `.env` | Keeps build output and the API key out of git |
| `.github/workflows/ci.yml` | Tests on Linux, Windows and macOS, `cargo fmt --check`, clippy, offline benchmark | Every push is checked, with no network |
| `.github/workflows/live-eval.yml` | Live evals and latency benchmark, manual or weekly | Uses the `GEMINI_API_KEY` secret; never runs on pull requests, so forks cannot reach the key |
| `README.md` | Usage, design notes, benchmark summary | First page on GitHub |
| `benchmarks/README.md` | How benchmarks are run and what each number means | Makes the numbers reproducible |
| `benchmarks/results/*.md` | Raw results, one dated file per run | A record to compare future runs against |
