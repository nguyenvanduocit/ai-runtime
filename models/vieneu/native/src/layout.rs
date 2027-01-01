//! What `native.bin` holds. A file that lacks a part is refused when it is opened, as the
//! engine would otherwise stop at the first use of that part.

use crate::codec::LAYERS;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

/// A preset voice as the file has it.
pub struct Record {
    pub speaker: Vec<f32>,
    pub codes: Vec<[usize; 16]>,
}

/// Every part but the voices: its name, its length in bytes and the size of its values.
fn parts() -> Vec<(String, usize, usize)> {
    let mut parts = Vec::new();
    let mut add = |name: String, values: usize, size: usize| {
        parts.push((name, values * size, size));
    };
    // The blocks of the backbone and the one of the acoustic decoder.
    let blocks = (0..12).map(|i| (format!("b{i}"), [1280, 768, 6144, 768], 768, 64));
    for (block, outputs, width, head) in
        blocks.chain([("a".to_string(), [2304, 768, 4096, 768], 768, 96)])
    {
        let inputs = if block == "a" {
            [768, 768, 768, 2048]
        } else {
            [768, 768, 768, 3072]
        };
        for ((name, outputs), inputs) in ["qkv", "out", "gate_up", "down"]
            .into_iter()
            .zip(outputs)
            .zip(inputs)
        {
            add(format!("{block}.{name}.w"), inputs * outputs, 1);
            add(format!("{block}.{name}.scale"), outputs, 4);
            add(format!("{block}.{name}.sum"), outputs, 4);
        }
        for (name, values) in [("pre", width), ("qn", head), ("kn", head), ("post", width)] {
            add(format!("{block}.{name}"), values, 4);
        }
    }
    for (name, values) in [
        ("final", 768),
        ("a.final", 768),
        ("slot", 17 * 768),
        ("text_emb", 419 * 768),
        ("xvec_w", 192 * 768),
        ("xvec_b", 768),
        ("xvec_ln_w", 768),
        ("xvec_ln_b", 768),
        ("codes", 1024 * 128),
        ("proj", 128 * 512),
        ("bias", 512),
        ("expand", 512 * 768),
        ("expand_b", 768),
    ] {
        add(name.to_string(), values, 4);
    }
    add("audio_emb".to_string(), 16 * 1024 * 768, 2);
    // The codec: the norms of each layer, then its matrices in the order they are used.
    let mut matrices = Vec::new();
    for (stage, count) in LAYERS.into_iter().enumerate() {
        matrices.push(768 / if stage == 0 { 4 } else { 2 } * 256);
        for layer in 0..count {
            for name in [
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
                "layer_scale_1.scale",
                "layer_scale_2.scale",
            ] {
                let stage = 2 * stage + 1;
                add(
                    format!("model.decoder.{stage}.transformer.layers.{layer}.{name}"),
                    256,
                    4,
                );
            }
            matrices.extend([256 * 768, 256 * 256, 256 * 1024, 1024 * 256]);
        }
        matrices.push(256 * if stage == 3 { 240 } else { 768 });
    }
    for (i, values) in matrices.into_iter().enumerate() {
        add(format!("m{i}"), values, 4);
    }
    parts
}

/// Checks that every part is there with its length and alignment, and reads the voices.
/// `index` gives the place of each part in `map`, and all places are inside it.
pub fn read(
    map: &[u8],
    index: &HashMap<String, [usize; 2]>,
) -> Result<BTreeMap<String, Record>, String> {
    let place = |name: &str| {
        index
            .get(name)
            .copied()
            .ok_or_else(|| format!("{name} is missing"))
    };
    for (name, bytes, size) in parts() {
        let [at, len] = place(&name)?;
        if len != bytes {
            return Err(format!("{name} has {len} bytes instead of {bytes}"));
        }
        // The map starts a page, so the place in the file tells the alignment.
        if !at.is_multiple_of(size) {
            return Err(format!("{name} is misaligned"));
        }
    }
    let [at, len] = place("voices")?;
    voices(&map[at..at + len])
}

fn voices(json: &[u8]) -> Result<BTreeMap<String, Record>, String> {
    let entries: BTreeMap<String, Value> =
        serde_json::from_slice(json).map_err(|e| format!("voices: {e}"))?;
    if entries.is_empty() {
        return Err("voices: the table is empty".into());
    }
    entries
        .into_iter()
        .map(|(name, entry)| {
            let field = |key: &str| entry.get(key).cloned().unwrap_or_default();
            let speaker: Option<Vec<f32>> = serde_json::from_value(field("speaker_emb")).ok();
            let codes: Option<Vec<[usize; 16]>> = serde_json::from_value(field("codes")).ok();
            match (speaker, codes) {
                (Some(speaker), Some(codes))
                    if speaker.len() == 192
                        && speaker.iter().all(|v| v.is_finite())
                        && !codes.is_empty()
                        && codes.iter().flatten().all(|&code| code < 1024) =>
                {
                    Ok((name, Record { speaker, codes }))
                }
                _ => Err(format!("voice {name} is malformed")),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::File,
        io::{Seek, SeekFrom, Write},
        path::Path,
    };

    const PARTS: usize = 1 << 16;
    const VOICES: usize = PARTS + (32 << 20);

    /// A `native.bin` with all parts in one run of zeros.
    fn write(folder: &Path, change: impl Fn(&mut BTreeMap<String, [usize; 2]>), voices: &str) {
        let mut index: BTreeMap<String, [usize; 2]> = parts()
            .into_iter()
            .map(|(name, bytes, _)| (name, [PARTS, bytes]))
            .collect();
        index.insert("voices".into(), [VOICES, voices.len()]);
        change(&mut index);
        let head = serde_json::to_vec(&index).unwrap();
        assert!(head.len() + 4 <= PARTS);
        let mut file = File::create(folder.join("native.bin")).unwrap();
        file.write_all(&(head.len() as u32).to_le_bytes()).unwrap();
        file.write_all(&head).unwrap();
        file.seek(SeekFrom::Start(VOICES as u64)).unwrap();
        file.write_all(voices.as_bytes()).unwrap();
    }

    fn voice(speaker: usize, codes: &str) -> String {
        let speaker = vec!["0.5"; speaker].join(",");
        format!(r#"{{"A":{{"speaker_emb":[{speaker}],"codes":{codes}}}}}"#)
    }

    #[test]
    fn a_model_with_a_bad_part_is_an_error_that_names_the_file() {
        let _device = crate::math::DEVICE_TEST.lock().unwrap();
        let folder = std::env::temp_dir().join(format!("vieneu-layout-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("native.bin").display().to_string();
        let row =
            |code: usize, values: usize| format!("[{}]", vec![code.to_string(); values].join(","));
        let good = voice(192, &format!("[{}]", row(1023, 16)));
        write(&folder, |_| (), &good);
        assert_eq!(crate::voices(&folder).unwrap(), ["A"]);
        let refused = |why: &str| {
            for error in [
                crate::voices(&folder).err().unwrap(),
                crate::VieNeu::open(&folder).err().unwrap(),
            ] {
                let error = error.to_string();
                assert!(error.contains(&file) && error.contains(why), "{error}");
            }
        };
        for name in ["b11.down.w", "m55", "audio_emb", "voices"] {
            let remove = |index: &mut BTreeMap<String, _>| {
                index.remove(name);
            };
            write(&folder, remove, &good);
            refused(&format!("{name} is missing"));
        }
        write(
            &folder,
            |index| index.get_mut("a.qn").unwrap()[1] -= 4,
            &good,
        );
        refused("a.qn has 380 bytes instead of 384");
        write(
            &folder,
            |index| index.get_mut("final").unwrap()[0] += 2,
            &good,
        );
        refused("final is misaligned");
        for bad in [
            voice(191, &format!("[{}]", row(0, 16))),
            voice(192, &format!("[{}]", row(1024, 16))),
            voice(192, &format!("[{}]", row(0, 15))),
            voice(192, "[]"),
            r#"{"A":7}"#.into(),
            // Too large for an f32, which reads it as infinity.
            good.replacen("0.5", "1e39", 1),
        ] {
            write(&folder, |_| (), &bad);
            refused("voice A is malformed");
        }
        write(&folder, |_| (), "{}");
        refused("voices: the table is empty");
        write(&folder, |_| (), "[");
        refused("voices: ");
        std::fs::write(folder.join("native.bin"), b"\x02\0\0\0{}").unwrap();
        refused("is missing");
        std::fs::remove_dir_all(folder).unwrap();
    }
}
