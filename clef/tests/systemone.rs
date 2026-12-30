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
#[ignore = "requires the local model and a supported GPU"]
fn decisions_and_prompt_reuse() {
    let mut server =
        Server(Command::new(env!("CARGO_BIN_EXE_clef")).args(["model", "0"]).stdout(Stdio::piped()).spawn().unwrap());
    let mut ready = String::new();
    BufReader::new(server.0.stdout.take().unwrap()).read_line(&mut ready).unwrap();
    let addr = ready.trim().strip_prefix("ready on http://").unwrap().split('/').next().unwrap();
    let ask = |req: &Value| -> Value {
        let mut conn = TcpStream::connect(addr).unwrap();
        let body = req.to_string();
        write!(conn, "POST /v1/systemone HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\n\r\n{body}", body.len())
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
    assert!(repeat["usage"]["cached_tokens"].as_u64().unwrap() > 0);
    req["state"] = json!(
        "The room has a table and chairs. ".repeat(78)
            + "The room is brightly lit, and a man is sitting at the table reading a book."
    );
    let long = ask(&req);
    assert!(long["usage"]["input_tokens"].as_u64().unwrap() > 512);
    assert_eq!(long["usage"]["cached_tokens"], 0);
    assert_eq!(long["answers"]["room"]["choice"], "awake");
    assert!(long["answers"]["brightness"]["score"].as_f64().unwrap() > 1.8);
    // One opaque red RGB pixel. Exercise resizing, the vision tower and image prefix reuse.
    let image = json!({
        "model":"clef-flash","state":"Look at the image.",
        "images":["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVQI12P4z8AAAAMBAQAY3Y2wAAAAAElFTkSuQmCC"],
        "questions":{"color":{"type":"choice","instructions":"What color is the image?",
            "criteria":{"red":"red","green":"green","blue":"blue"}}}
    });
    let color = ask(&image);
    assert_eq!(color["answers"]["color"]["choice"], "red");
    let repeated = ask(&image);
    assert!(repeated["usage"]["cached_tokens"].as_u64().unwrap() > 0);
    assert_eq!(color["answers"], repeated["answers"]);
}
