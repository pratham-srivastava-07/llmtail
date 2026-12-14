# Benchmarks

Measured results, one file per run in `results/`, named `YYYY-MM-DD-<machine>.md`.
The code that produces them is `examples/bench.rs`.

## How to run

```sh
cargo run --release --example bench              # offline: stream parser throughput
cargo run --release --example bench -- --live    # also Gemini latency (5 requests, needs GEMINI_API_KEY)
```

Paste the output into a new file in `results/` with the date, machine, OS, network and model.
Do not edit old result files: they are the record to compare against.

## What each number means

| Number | Measured how | What it tells you |
|---|---|---|
| Parser throughput (MB/s) | 20,000 synthetic events with multi-byte UTF-8, fed in 1-byte and 4 KiB chunks, best of 5 | Cost of this crate's own parsing. 1-byte chunks is the worst case. |
| Time to first token | From sending the request to the first text piece, measured by the client | The wait the user feels. Includes network, queueing and the model's thinking time. |
| Streaming rate (tok/s) | Output tokens divided by the time from first to last piece | How fast text arrives once it starts. Gemini's speed plus the network, not this crate's. Not reported when the reply arrives in one burst (under 100 ms). |
| Pieces per reply | Number of text pieces the client received | How fine-grained the stream is. Gemini sends a few tokens per piece. |

## Caveats

- Live numbers depend on the network, time of day and Gemini's load. Compare runs from the same machine and connection, and look at p50 and p90 rather than one run.
- p90 from 5 runs is close to the slowest run. Treat it as a rough figure.
- Parser numbers vary by about ±20% between runs on a laptop (turbo boost, background load).
- The free tier is rate-limited. A run can include failures; the result file says how many runs succeeded.
