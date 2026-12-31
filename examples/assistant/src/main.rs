//! Hears a sentence, decides what it asks for and says a reply. The three models run inside this
//! program. VieNeu also plays the user here, so it needs no microphone.
use clef::{Clef, Request};
use std::{error::Error, path::Path, time::Instant};
use tinyasr_vi::{TinyAsr, VoiceDetector};
use vieneu::{Options, VieNeu};

fn main() -> Result<(), Box<dyn Error>> {
    let models = std::env::args()
        .nth(1)
        .ok_or("usage: assistant MODELS_DIR")?;
    let models = Path::new(&models);
    let tts = VieNeu::open(models.join("vieneu/models"))?;
    let asr = TinyAsr::open(models.join("tinyasr/models"))?;
    let mut detector = VoiceDetector::open(models.join("tinyasr/models"))?;
    let clef = Clef::open(models.join("clef/model"))?;

    let user = Options {
        voice: "Mai Anh".into(),
        ..Options::default()
    };
    let assistant = Options {
        voice: "Hải Đăng".into(),
        ..Options::default()
    };
    for (spoken, expected) in [
        ("Tắt giúp mình cái đèn phòng khách.", "light_off"),
        ("Bật cho mình một bài hát nhẹ nhàng.", "music"),
    ] {
        let audio = record(&tts, spoken, &user)?;
        let voiced = audio.as_chunks().0.iter();
        let voiced = voiced.filter(|frame| detector.probability_i16(frame) > 0.5);
        if voiced.count() == 0 {
            return Err("the voice detector heard nobody".into());
        }
        detector.reset();

        let start = Instant::now();
        let heard = asr.transcribe_i16(&audio)?.text();
        let options = [
            ("light_off", "Turn off a light"),
            ("music", "Play music"),
            ("other", "Something else"),
        ];
        let request =
            Request::new(heard.as_str()).choice("wish", "What does the speaker want?", options);
        let reply = clef.ask(&request)?;
        let wish = reply.choice("wish").ok_or("no answer")?;
        let answer = match wish.name.as_str() {
            "light_off" => "Mình tắt đèn rồi nhé.",
            "music" => "Có ngay đây.",
            _ => "Mình chưa hiểu, bạn nói lại nhé.",
        };
        let mut blocks = tts.stream(answer, &assistant)?;
        let first = blocks.next().ok_or("no sound")??;
        println!(
            "{heard} -> {} ({:.0}%) -> {answer} [{} ms]",
            wish.name,
            wish.confidence * 100.,
            start.elapsed().as_millis()
        );
        // Hand `first` and the other blocks to the speaker here. Dropping `blocks` stops the voice.
        if first.is_empty() || wish.name != expected {
            return Err(format!("expected {expected}").into());
        }
    }
    Ok(())
}

/// What a microphone would deliver: 16-bit samples at 16 kHz.
fn record(tts: &VieNeu, text: &str, voice: &Options) -> Result<Vec<i16>, vieneu::Error> {
    let mut audio = Vec::new();
    tts.speak(text, voice, |block| {
        audio.extend_from_slice(block);
        Ok(())
    })?;
    let thirds = audio.as_chunks::<3>().0.iter();
    Ok(thirds
        .map(|s| (s.iter().sum::<f32>() / 3. * 32767.) as i16)
        .collect())
}
