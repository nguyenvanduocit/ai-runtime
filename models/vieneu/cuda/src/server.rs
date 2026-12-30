//! The resident speaker: one loaded model that reads lines aloud, one after the other.
//!
//! A client connects to a port on this machine and sends one JSON object per line. Each gets one
//! line back, at once and not after the speech:
//!   {"text": "...", "urgent": true, "voice": "Mai Anh"}   urgent and voice are optional
//!   {"command": "skip"}     stops the line being read
//!   {"command": "clear"}    also drops the waiting lines
//!   {"command": "status"} | {"command": "stop"}
use crate::{Engine, RATE, player::Player};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    path::Path,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    thread,
    time::Duration,
};

pub const PORT: u16 = 47812;
const SEED: u32 = 42;
/// Longest request in bytes, and most waiting lines.
const REQUEST: u64 = 16 * 1024;
const WAITING: usize = 64;
/// Samples kept for lines that come again: five minutes, 29 MB.
const KEPT: usize = 300 * RATE as usize;

#[derive(Clone, Debug, PartialEq)]
struct Line {
    text: String,
    voice: String,
}

#[derive(Default)]
struct State {
    urgent: VecDeque<Line>,
    normal: VecDeque<Line>,
    speaking: bool,
    stop: bool,
}

struct Queue {
    voices: Vec<String>,
    voice: String,
    state: Mutex<State>,
    ready: Condvar,
    skip: AtomicBool,
}

impl Queue {
    fn new(voices: Vec<String>, voice: String) -> Self {
        Self {
            voices,
            voice,
            state: Mutex::default(),
            ready: Condvar::new(),
            skip: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The answer to one request.
    fn answer(&self, request: &Value) -> Result<Value, &'static str> {
        let mut state = self.lock();
        match request["command"].as_str() {
            None if request["command"].is_null() => {
                let text = request["text"]
                    .as_str()
                    .map(str::trim)
                    .filter(|t| !t.is_empty());
                let text = text.ok_or("text is missing")?.to_owned();
                let voice = match &request["voice"] {
                    Value::Null => &self.voice,
                    v => self
                        .voices
                        .iter()
                        .find(|name| v == *name)
                        .ok_or("unknown voice")?,
                };
                if state.urgent.len() + state.normal.len() >= WAITING {
                    return Err("too many lines are waiting");
                }
                let line = Line {
                    text,
                    voice: voice.clone(),
                };
                if request["urgent"] == true {
                    state.urgent.push_back(line);
                } else {
                    state.normal.push_back(line);
                }
                self.ready.notify_one();
            }
            Some("status") | Some("stop") => {}
            Some("skip") => self.skip.store(state.speaking, Relaxed),
            Some("clear") => {
                state.urgent.clear();
                state.normal.clear();
                self.skip.store(state.speaking, Relaxed);
            }
            _ => return Err("unknown command"),
        }
        let waiting = state.urgent.len() + state.normal.len();
        Ok(json!({"ok": true, "speaking": state.speaking, "waiting": waiting}))
    }

    /// Waits for the next line. Returns nothing after `stop`.
    fn next(&self) -> Option<Line> {
        let mut state = self.lock();
        state.speaking = false;
        loop {
            if state.stop {
                return None;
            }
            if let Some(line) = state
                .urgent
                .pop_front()
                .or_else(|| state.normal.pop_front())
            {
                state.speaking = true;
                self.skip.store(false, Relaxed);
                return Some(line);
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn stop(&self) {
        self.lock().stop = true;
        self.skip.store(true, Relaxed);
        self.ready.notify_one();
    }

    fn client(&self, stream: TcpStream) -> std::io::Result<()> {
        stream.set_nodelay(true)?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        let mut out = stream.try_clone()?;
        let mut input = BufReader::new(stream);
        let mut line = Vec::new();
        loop {
            line.clear();
            if input.by_ref().take(REQUEST).read_until(b'\n', &mut line)? == 0 {
                return Ok(());
            }
            let request: Option<Value> =
                serde_json::from_slice(&line).ok().filter(Value::is_object);
            let reply = match &request {
                Some(request) => self.answer(request),
                None => Err("expected one JSON object per line"),
            };
            let reply = reply.unwrap_or_else(|e| json!({"ok": false, "error": e}));
            writeln!(out, "{reply}")?;
            // Anything else is no client of ours. A web page that posts to this port ends here,
            // at its first header, before the text in its body is read.
            let Some(request) = request else {
                return Ok(());
            };
            if request["command"] == "stop" {
                self.stop();
                return Ok(());
            }
        }
    }
}

/// Finished lines, the most recent last.
#[derive(Default)]
struct Cache(VecDeque<(Line, Vec<i16>)>);

impl Cache {
    fn get(&mut self, line: &Line) -> Option<&[i16]> {
        let at = self.0.iter().position(|(l, _)| l == line)?;
        let entry = self.0.remove(at)?;
        self.0.push_back(entry);
        self.0.back().map(|(_, wave)| wave.as_slice())
    }

    fn keep(&mut self, line: Line, wave: Vec<i16>) {
        if wave.len() > KEPT / 4 {
            return;
        }
        self.0.push_back((line, wave));
        while self.0.iter().map(|(_, wave)| wave.len()).sum::<usize>() > KEPT {
            self.0.pop_front();
        }
    }
}

fn read_aloud(
    engine: &mut Engine,
    cache: &mut Cache,
    line: Line,
    queue: &Queue,
) -> Result<(), String> {
    let skipped = || queue.skip.load(Relaxed);
    let mut player = Player::open(RATE)?;
    if let Some(wave) = cache.get(&line) {
        player.play(wave)?;
    } else {
        let mut wave = Vec::new();
        let done = engine.speak(&line.text, &line.voice, SEED, |block| {
            let start = wave.len();
            wave.extend(block.iter().map(|v| (v * 32768.).floor() as i16));
            if skipped() {
                return Err(String::new());
            }
            player.play(&wave[start..])
        });
        if skipped() {
            return Ok(());
        }
        done?;
        cache.keep(line, wave);
    }
    player.finish(skipped);
    Ok(())
}

/// Serves until a client sends the stop command.
pub fn serve(models: &Path, port: u16, voice: &str) -> Result<(), String> {
    // The port also keeps a second copy from loading the model.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
        .map_err(|e| format!("port {port}: {e}. Is it running already?"))?;
    let mut engine = Engine::open(models)?;
    let voices: Vec<String> = engine.voices().map(str::to_owned).collect();
    if !voices.iter().any(|v| v == voice) {
        return Err("unknown voice".into());
    }
    let queue = Arc::new(Queue::new(voices, voice.to_owned()));
    let shared = queue.clone();
    thread::spawn(move || {
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let queue = shared.clone();
                    // A client that goes away only ends its own thread.
                    thread::spawn(move || queue.client(stream));
                }
                Err(_) => thread::sleep(Duration::from_millis(50)),
            }
        }
    });
    println!("ready on port {port}");
    let mut cache = Cache::default();
    while let Some(line) = queue.next() {
        if let Err(e) = read_aloud(&mut engine, &mut cache, line, &queue) {
            eprintln!("{e}");
        }
    }
    Ok(())
}

/// Sends one request to the running server.
pub fn request(port: u16, request: &Value) -> Result<Value, String> {
    let fail = |e: std::io::Error| format!("port {port}: {e}. Start it with --serve");
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).map_err(fail)?;
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(fail)?;
    writeln!(stream, "{request}").map_err(fail)?;
    let mut reply = String::new();
    BufReader::new(stream).read_line(&mut reply).map_err(fail)?;
    let reply: Value = serde_json::from_str(&reply).map_err(|e| e.to_string())?;
    match reply["error"].as_str() {
        Some(e) => Err(e.to_owned()),
        None => Ok(reply),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue() -> Queue {
        Queue::new(vec!["A".into(), "B".into()], "A".into())
    }

    fn texts(queue: &Queue, n: usize) -> Vec<String> {
        (0..n).map(|_| queue.next().unwrap().text).collect()
    }

    #[test]
    fn urgent_lines_go_first() {
        let q = queue();
        for (text, urgent) in [("1", false), ("2", false), ("3", true), ("4", true)] {
            q.answer(&json!({"text": text, "urgent": urgent})).unwrap();
        }
        assert_eq!(texts(&q, 4), ["3", "4", "1", "2"]);
    }

    #[test]
    fn requests_are_checked() {
        let q = queue();
        for bad in [
            json!({}),
            json!({"text": "  "}),
            json!({"text": 5}),
            json!({"text": "x", "voice": "C"}),
            json!({"text": "x", "voice": 1}),
            json!({"command": "other"}),
            json!({"command": 1, "text": "x"}),
        ] {
            assert!(q.answer(&bad).is_err(), "{bad}");
        }
        q.answer(&json!({"text": "x", "voice": "B"})).unwrap();
        assert_eq!(
            q.next().unwrap(),
            Line {
                text: "x".into(),
                voice: "B".into()
            }
        );
        for _ in 0..WAITING {
            q.answer(&json!({"text": "x"})).unwrap();
        }
        assert!(q.answer(&json!({"text": "x"})).is_err());
        assert_eq!(
            q.answer(&json!({"command": "clear"})).unwrap()["waiting"],
            0
        );
    }

    #[test]
    fn skip_only_affects_the_current_line() {
        let q = queue();
        q.answer(&json!({"command": "skip"})).unwrap();
        assert!(!q.skip.load(Relaxed));
        q.answer(&json!({"text": "1"})).unwrap();
        q.answer(&json!({"text": "2"})).unwrap();
        q.next();
        q.answer(&json!({"command": "skip"})).unwrap();
        assert!(q.skip.load(Relaxed));
        q.next();
        assert!(!q.skip.load(Relaxed));
        q.stop();
        assert!(q.next().is_none());
    }

    #[test]
    fn a_web_page_cannot_speak() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut page = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        page.write_all(b"POST / HTTP/1.1\r\n\r\n{\"text\": \"x\"}\n")
            .unwrap();
        let q = queue();
        q.client(listener.accept().unwrap().0).unwrap();
        assert_eq!(
            q.answer(&json!({"command": "status"})).unwrap()["waiting"],
            0
        );
    }

    #[test]
    fn the_cache_drops_the_oldest_line() {
        let line = |i: usize| Line {
            text: i.to_string(),
            voice: "A".into(),
        };
        let mut cache = Cache::default();
        for i in 0..4 {
            cache.keep(line(i), vec![i as i16; KEPT / 4]);
        }
        assert_eq!(cache.get(&line(0)).unwrap()[0], 0);
        cache.keep(line(4), vec![4; KEPT / 4]);
        assert!(cache.get(&line(1)).is_none());
        assert!(cache.get(&line(0)).is_some() && cache.get(&line(4)).is_some());
        cache.keep(line(5), vec![5; KEPT / 4 + 1]);
        assert!(cache.get(&line(5)).is_none());
    }
}
