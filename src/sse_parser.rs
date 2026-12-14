/// Incremental SSE parser. No I/O: feed it bytes, get back each event's data.
///
/// An event without a closing blank line at end of stream is dropped (as the SSE spec says).
/// For Gemini this means a cut-off final event loses its finishReason,
/// so the caller reports "stream ended before finishReason" instead of passing off a partial reply as complete.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,  // bytes of the unfinished line
    data: String,  // data of the current event
    skip_if: bool, // last line ended in \r: a \n at the start of the next chunk belongs to it
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one network chunk. Returns the data of every event it completed.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut events = Vec::new();

        for &b in bytes {
            // Clear the flag on every byte; skip only a \n right after a \r.
            if std::mem::take(&mut self.skip_if) && b == b'\n' {
                continue;
            }

            match b {
                b'\r' | b'\n' => {
                    self.skip_if = b == b'\r';
                    let raw = std::mem::take(&mut self.buf);
                    let line = String::from_utf8_lossy(&raw);
                    self.process_line(&line, &mut events);
                }
                _ => self.buf.push(b),
            }
        }

        events
    }

    fn process_line(&mut self, line: &str, events: &mut Vec<String>) {
        // Empty line ends the event.
        if line.is_empty() {
            if !self.data.is_empty() {
                self.data.pop(); // trailing '\n' added by the last data: line
                events.push(std::mem::take(&mut self.data));
            }
            return;
        }

        // Comment / keep-alive.
        if line.starts_with(':') {
            return;
        }

        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };

        if field == "data" {
            self.data.push_str(value);
            self.data.push('\n');
        }
        // event, id, retry and unknown fields are ignored.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `chunks` in order and collects every event.
    fn feed(chunks: &[&[u8]]) -> Vec<String> {
        let mut parser = SseParser::new();
        chunks.iter().flat_map(|c| parser.push(c)).collect()
    }

    /// Feeds `bytes` one byte at a time.
    fn feed_bytewise(bytes: &[u8]) -> Vec<String> {
        let mut parser = SseParser::new();
        bytes.chunks(1).flat_map(|c| parser.push(c)).collect()
    }

    #[test]
    fn one_event_all_line_endings() {
        assert_eq!(feed(&[b"data: hi\n\n"]), ["hi"]);
        assert_eq!(feed(&[b"data: hi\r\n\r\n"]), ["hi"]);
        assert_eq!(feed(&[b"data: hi\r\r"]), ["hi"]);
    }

    #[test]
    fn dispatches_only_on_blank_line() {
        let mut p = SseParser::new();
        assert!(p.push(b"data: a\n").is_empty());
        assert_eq!(p.push(b"\n"), ["a"]);
    }

    #[test]
    fn crlf_split_across_chunks_is_one_line_ending() {
        // If the \n were read as a second line ending, the event would end after "a".
        assert_eq!(feed(&[b"data: a\r", b"\ndata: b\r\n\r\n"]), ["a\nb"]);
    }

    #[test]
    fn one_byte_at_a_time_matches_whole() {
        let stream = b"data: {\"x\":1}\r\n\r\n: keep-alive\n\ndata: second\n\n";
        assert_eq!(feed_bytewise(stream), feed(&[stream]));
        assert_eq!(feed_bytewise(stream), ["{\"x\":1}", "second"]);
    }

    #[test]
    fn many_events_in_one_chunk() {
        assert_eq!(
            feed(&[b"data: 1\n\ndata: 2\n\ndata: 3\n\n"]),
            ["1", "2", "3"]
        );
    }

    #[test]
    fn multi_line_data_joins_with_newline() {
        assert_eq!(feed(&[b"data: a\ndata: b\n\n"]), ["a\nb"]);
    }

    #[test]
    fn removes_exactly_one_leading_space() {
        assert_eq!(feed(&[b"data:xyz\n\n"]), ["xyz"]);
        assert_eq!(feed(&[b"data:  xyz\n\n"]), [" xyz"]);
    }

    #[test]
    fn comments_and_other_fields_are_ignored() {
        let stream = b": keep-alive\nevent: message\nid: 7\nretry: 1000\nweird\ndata: ok\n\n";
        assert_eq!(feed(&[stream]), ["ok"]);
        // A comment-only event dispatches nothing.
        assert!(feed(&[b": ping\n\n"]).is_empty());
    }

    #[test]
    fn utf8_split_across_chunks() {
        let stream = "data: héllo 👋 日本\n\n".as_bytes();
        // Split inside the 4-byte emoji.
        let cut = stream.iter().position(|&b| b == 0xF0).unwrap() + 2;
        assert_eq!(feed(&[&stream[..cut], &stream[cut..]]), ["héllo 👋 日本"]);
        assert_eq!(feed_bytewise(stream), ["héllo 👋 日本"]);
    }

    #[test]
    fn pending_event_at_end_of_stream_is_dropped() {
        assert!(feed(&[b"data: cut off\n"]).is_empty());
        assert!(feed(&[b"data: cut off"]).is_empty());
    }
}
