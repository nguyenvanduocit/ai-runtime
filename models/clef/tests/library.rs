//! The engine inside another program, with the local Clef checkpoint.
use clef::{Clef, Error, Request};
use serde_json::json;

const RED_PIXEL: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVQI12P4z8AAAAMBAQAY3Y2wAAAAAElFTkSuQmCC";
const RED_PIXEL_FILE: &[u8] = include_bytes!("red.png");

#[test]
#[ignore = "requires the local model and a supported GPU"]
fn one_engine_answers_typed_and_json_requests_from_several_threads() {
    assert!(matches!(
        Clef::open("no/such/folder"),
        Err(Error::Engine(_))
    ));
    let clef = Clef::open("model").unwrap();
    assert!(matches!(Clef::open("model"), Err(Error::Engine(_))));

    let state = "The room is dark, empty and silent. No one is in the room.";
    let options = [
        ("empty", "No people"),
        ("asleep", "Someone is sleeping"),
        ("awake", "Someone is awake"),
    ];
    let request = Request::new(state)
        .noul("person", "Is anyone present?")
        .choice("room", "What is the state of the room?", options)
        .score(
            "brightness",
            "How bright is the room?",
            ["dark", "dim", "bright"],
        );
    let reply = clef.ask(&request).unwrap();
    assert!(reply.noul("person").unwrap() < 0.1);
    assert_eq!(reply.choice("room").unwrap().name, "empty");
    assert_eq!(reply.choice("room").unwrap().probabilities.len(), 3);
    assert!(reply.score("brightness").unwrap().score < 0.2);
    assert_eq!(reply.score("brightness").unwrap().probabilities.len(), 3);
    assert!(reply.noul("room").is_none() && reply.noul("other").is_none());
    let again = clef.ask(&request).unwrap();
    assert_eq!(again.cached_tokens, reply.input_tokens);

    // The same request in JSON, read from the start.
    clef.forget().unwrap();
    let body = json!({
        "model": clef::MODEL_NAME, "state": state,
        "questions": {
            "brightness": {"type": "score", "instructions": "How bright is the room?", "criteria": ["dark", "dim", "bright"]},
            "person": {"type": "noul", "instructions": "Is anyone present?"},
            "room": {"type": "choice", "instructions": "What is the state of the room?",
                "criteria": {"empty": "No people", "asleep": "Someone is sleeping", "awake": "Someone is awake"}},
        }
    });
    // Questions count in the order they are written.
    let ordered = Request::new(state)
        .score(
            "brightness",
            "How bright is the room?",
            ["dark", "dim", "bright"],
        )
        .noul("person", "Is anyone present?")
        .choice("room", "What is the state of the room?", options);
    let raw = clef.ask_json(body.to_string()).unwrap();
    assert_eq!(raw["usage"]["cached_tokens"], 0);
    clef.forget().unwrap();
    let typed = clef.ask(&ordered).unwrap();
    assert_eq!(
        typed.noul("person"),
        raw["answers"]["person"]["noul"].as_f64()
    );
    assert_eq!(
        Some(typed.score("brightness").unwrap().score),
        raw["answers"]["brightness"]["score"].as_f64()
    );

    let colors = [("red", "red"), ("green", "green"), ("blue", "blue")];
    let look =
        Request::new("Look at the image.").choice("color", "What color is the image?", colors);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let reply = clef
                .clone()
                .ask(&look.clone().image(RED_PIXEL_FILE))
                .unwrap();
            assert_eq!(reply.choice("color").unwrap().name, "red");
        });
        scope.spawn(|| {
            let body = json!({"model": "m", "state": "Look at the image.", "images": [RED_PIXEL],
                "questions": {"color": {"type": "choice", "instructions": "What color is the image?",
                    "criteria": {"red": "red", "green": "green", "blue": "blue"}}}});
            let reply = clef.clone().ask_json(body.to_string()).unwrap();
            assert_eq!(reply["answers"]["color"]["choice"], "red");
        });
    });

    for wrong in [
        Request::new("no questions"),
        look.clone().image(*b"not a picture"),
        look.clone().noul("color", "twice the same id"),
        Request::new("no options").score("s", "How much?", [""; 0]),
    ] {
        assert!(matches!(clef.ask(&wrong), Err(Error::Request(_))));
    }
    assert!(matches!(clef.ask_json("{"), Err(Error::Request(_))));
    assert!(clef.ask(&request).is_ok());

    // The last handle frees the model, and it can be opened again.
    drop(clef);
    assert!(Clef::open("model").unwrap().ask(&request).is_ok());
}
