//! End-to-end test with the local Clef checkpoint. Uses a private ephemeral port.
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    process::{Child, Command, Stdio},
};

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
#[ignore = "requires the local model"]
fn decisions_and_prompt_reuse() {
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_clef"))
            .args(["model", "0"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut ready = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    let addr = ready
        .trim()
        .strip_prefix("ready on http://")
        .unwrap()
        .split('/')
        .next()
        .unwrap();
    let ask = |req: &Value| -> Value {
        let mut conn = TcpStream::connect(addr).unwrap();
        let body = req.to_string();
        write!(
            conn,
            "POST /v1/systemone HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut reply = String::new();
        conn.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    let mut req = json!({
        "model":"clef-flash",
        "state":"The room is dark, empty and silent. No one is in the room.",
        "questions":{
            "person":{"type":"noul","instructions":"Is anyone present?"},
            "room":{"type":"choice","instructions":"What is the state of the room?",
                "criteria":{"empty":"No people","asleep":"Someone is sleeping","awake":"Someone is awake"}},
            "brightness":{"type":"score","instructions":"How bright is the room?","criteria":["dark","dim","bright"]}
        }
    });
    let first = ask(&req);
    assert_eq!(first["answers"]["room"]["choice"], "empty");
    assert!(first["answers"]["person"]["noul"].as_f64().unwrap() < 0.1);
    assert!(first["answers"]["brightness"]["score"].as_f64().unwrap() < 0.2);
    let repeat = ask(&req);
    assert_eq!(repeat["answers"], first["answers"]);
    assert_eq!(
        repeat["usage"]["cached_tokens"],
        first["usage"]["input_tokens"]
    );
    req["state"] = json!(
        "The room has a table and chairs. ".repeat(78)
            + "The room is brightly lit, and a man is sitting at the table reading a book."
    );
    let long = ask(&req);
    assert!(long["usage"]["input_tokens"].as_u64().unwrap() > 512);
    // Another state shares only the system prompt with the one before.
    let system = long["usage"]["cached_tokens"].as_u64().unwrap();
    assert!((1..64).contains(&system), "{system}");
    assert_eq!(long["answers"]["room"]["choice"], "awake");
    assert!(long["answers"]["brightness"]["score"].as_f64().unwrap() > 1.8);
    // A change late in the state keeps what was read before it, and answers as a fresh read does.
    let words = req["state"].as_str().unwrap().to_owned();
    req["state"] = json!(words.replacen(
        "The room is brightly",
        "A clock ticks. The room is brightly",
        1
    ));
    let changed = ask(&req);
    assert_eq!(changed["usage"]["cached_tokens"], 512);
    let clear = |req: &Value| {
        let mut conn = TcpStream::connect(addr).unwrap();
        write!(
            conn,
            "POST /v1/cache/clear HTTP/1.1\r\nHost: {addr}\r\n\r\n"
        )
        .unwrap();
        conn.read_to_string(&mut String::new()).unwrap();
        ask(req)
    };
    let fresh = clear(&req);
    assert_eq!(fresh["usage"]["cached_tokens"], 0);
    close(&changed["answers"], &fresh["answers"], "answers");
    // Prompts of growing length end in tiles of every size; one more word barely moves an answer.
    for n in 1..=9 {
        req["questions"]["person"]["instructions"] =
            json!(format!("Is anyone present{}?", " now".repeat(n * 7)));
        assert_eq!(ask(&req)["answers"]["room"]["choice"], "awake", "{n}");
    }
    // A state read in several passes: places on the way stay usable, and the end is still seen.
    let filler = "The room has a table and chairs. ".repeat(330);
    req["state"] = json!(format!("{filler}The room is empty and dark."));
    let empty = ask(&req);
    assert!(empty["usage"]["input_tokens"].as_u64().unwrap() > 2560);
    assert_eq!(empty["answers"]["room"]["choice"], "empty");
    req["state"] = json!(format!(
        "{filler}The room is lit, and a woman is reading there."
    ));
    let lit = ask(&req);
    assert!(
        lit["usage"]["cached_tokens"].as_u64().unwrap() >= 2048,
        "{lit}"
    );
    assert_eq!(lit["answers"]["room"]["choice"], "awake");
    close(&lit["answers"], &clear(&req)["answers"], "answers");
    // One opaque red RGB pixel. Exercise resizing, the vision tower and image prefix reuse.
    let image = json!({
        "model":"clef-flash","state":"Look at the image.",
        "images":["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVQI12P4z8AAAAMBAQAY3Y2wAAAAAElFTkSuQmCC"],
        "questions":{"color":{"type":"choice","instructions":"What color is the image?",
            "criteria":{"red":"red","green":"green","blue":"blue"}}}
    });
    let color = ask(&image);
    assert_eq!(color["answers"]["color"]["choice"], "red");
    let mut image = image;
    image["state"] = json!("Look at the picture.");
    let again = ask(&image);
    assert!(
        again["usage"]["cached_tokens"].as_u64().unwrap() > 64,
        "{again}"
    );
    assert_eq!(again["answers"]["color"]["choice"], "red");
    close(&again["answers"], &clear(&image)["answers"], "answers");
}

/// The same questions answered with the same choices, and every number within 0.01.
fn close(a: &Value, b: &Value, at: &str) {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{at}"
            );
            for (key, a) in a {
                close(a, &b[key], &format!("{at}.{key}"));
            }
        }
        (Value::Number(x), Value::Number(y)) => {
            let off = (x.as_f64().unwrap() - y.as_f64().unwrap()).abs();
            assert!(off < 0.01, "{at}: {x} vs {y}");
        }
        _ => assert_eq!(a, b, "{at}"),
    }
}
