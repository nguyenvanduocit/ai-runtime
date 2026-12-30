//! 16-bit mono WAV files.
use std::{fs, io, path::Path};

pub fn pcm(samples: &[f32], out: &mut Vec<u8>) {
    out.extend(
        samples
            .iter()
            .flat_map(|v| ((v * 32768.).floor() as i16).to_le_bytes()),
    );
}

/// Writes the complete file at once, so a failed request leaves no partial one.
pub fn save(path: &Path, rate: u32, pcm: &[u8]) -> io::Result<()> {
    let size = u32::try_from(pcm.len())
        .ok()
        .filter(|n| *n <= u32::MAX - 36);
    let size = size.ok_or_else(|| io::Error::other("the audio is too long for a WAV file"))?;
    let mut file = Vec::with_capacity(pcm.len() + 44);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&(size + 36).to_le_bytes());
    file.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    file.extend_from_slice(&rate.to_le_bytes());
    file.extend_from_slice(&(rate * 2).to_le_bytes());
    file.extend_from_slice(b"\x02\0\x10\0data");
    file.extend_from_slice(&size.to_le_bytes());
    file.extend_from_slice(pcm);
    fs::write(path, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_clipped_and_sized() {
        let mut data = Vec::new();
        pcm(&[-2., -1., -0.00001, 0., 0.5, 1., 2.], &mut data);
        let want = [-32768i16, -32768, -1, 0, 16384, 32767, 32767];
        assert_eq!(
            data,
            want.into_iter()
                .flat_map(i16::to_le_bytes)
                .collect::<Vec<_>>()
        );
        let path = std::env::temp_dir().join(format!("vieneu-{}.wav", std::process::id()));
        save(&path, 48000, &data).unwrap();
        let file = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(file.len(), 44 + 14);
        assert_eq!(file[..4], *b"RIFF");
        assert_eq!(file[4..8], 50u32.to_le_bytes());
        assert_eq!(
            file[24..32],
            [48000u32.to_le_bytes(), 96000u32.to_le_bytes()].concat()
        );
        assert_eq!(file[40..44], 14u32.to_le_bytes());
    }
}
