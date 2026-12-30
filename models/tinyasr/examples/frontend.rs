// Feed the original OIHW tensors to the offline Core ML converter.
use std::{
    fs::File,
    io::{self, Write},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for weights in tinyasr::frontend_weights(File::open("models/vi.tzf")?)? {
        out.write_all(&(weights.len() as u32).to_le_bytes())?;
        for v in weights {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
