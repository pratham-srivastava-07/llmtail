//! End-to-end: runs the real binary against a fake Ollama that streams slowly,
//! and checks the reply reaches stdout piece by piece, not in one block.
//!
//! Library tests cannot catch a missing stdout flush: they pass their own `on_text`.
//! This one can. The pieces contain no newline, so without a flush after each piece
//! Rust's line-buffered stdout holds them all until the end.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const PIECES: usize = 10;
const GAP: Duration = Duration::from_millis(100);
const DEADLINE: Duration = Duration::from_secs(20);

/// A one-request HTTP server that streams Ollama NDJSON, one piece every `GAP`.
fn fake_ollama() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());

    std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();

        // Read the request: headers, then the body by Content-Length.
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut content_length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; content_length];
        reader.read_exact(&mut body).unwrap();

        // Stream the reply with chunked encoding, pausing between pieces.
        let mut out = stream;
        out.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\
              Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
        let mut send = |json: String| {
            let line = json + "\n";
            write!(out, "{:x}\r\n{line}\r\n", line.len()).unwrap();
            out.flush().unwrap();
        };
        for i in 0..PIECES {
            send(format!(
                r#"{{"message":{{"role":"assistant","content":"piece{i} "}},"done":false}}"#
            ));
            std::thread::sleep(GAP);
        }
        send(
            r#"{"message":{"role":"assistant","content":""},"done":true,"eval_count":10,"eval_duration":1000000000}"#
                .to_owned(),
        );
        out.write_all(b"0\r\n\r\n").unwrap();
    });

    url
}

#[test]
fn reply_reaches_stdout_piece_by_piece() {
    let url = fake_ollama();
    let mut child = Command::new(env!("CARGO_BIN_EXE_streaming-llm"))
        .args(["--provider", "ollama", "--base-url", &url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    // One question, then EOF: the binary answers and exits.
    child.stdin.take().unwrap().write_all(b"hi\n").unwrap();

    // Record every read from stdout with the time it arrived.
    let mut stdout = child.stdout.take().unwrap();
    let start = Instant::now();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        while let Ok(n @ 1..) = stdout.read(&mut buf) {
            let text = String::from_utf8_lossy(&buf[..n]).into_owned();
            if tx.send((start.elapsed(), text)).is_err() {
                break;
            }
        }
    });

    let mut writes = Vec::new();
    loop {
        match rx.recv_timeout(DEADLINE.saturating_sub(start.elapsed())) {
            Ok(write) => writes.push(write),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                panic!("binary did not finish within {DEADLINE:?}; output so far: {writes:#?}");
            }
        }
    }
    assert!(child.wait().unwrap().success());

    let all: String = writes.iter().map(|(_, text)| text.as_str()).collect();
    for i in 0..PIECES {
        assert!(
            all.contains(&format!("piece{i} ")),
            "piece {i} missing from {all:?}"
        );
    }

    let with_text: Vec<_> = writes
        .iter()
        .filter(|(_, text)| text.contains("piece"))
        .collect();
    assert!(
        with_text.len() >= PIECES / 2,
        "reply reached stdout in {} write(s), expected about {PIECES}: \
         is stdout flushed after each piece?\n{writes:#?}",
        with_text.len()
    );

    let spread = with_text.last().unwrap().0 - with_text.first().unwrap().0;
    assert!(
        spread >= GAP * (PIECES as u32 / 2),
        "pieces arrived within {spread:?} of each other, expected them spread over ~{:?}",
        GAP * PIECES as u32
    );
}
