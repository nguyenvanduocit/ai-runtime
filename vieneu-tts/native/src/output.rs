use std::{
    fs::{File, OpenOptions},
    io::{self, Seek, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const RECEIVE: &str = r#"set -o pipefail; /usr/bin/nc -d "${AUDIO%:*}" "${AUDIO##*:}" | /opt/homebrew/bin/play -q --buffer 1920 -t raw -r 48000 -c 1 -e signed-integer -b 16 -L -"#;
pub fn pcm(x: &[f32], dst: &mut Vec<u8>) {
    dst.extend(
        x.iter()
            .flat_map(|v| ((v * 32768.).floor() as i16).to_le_bytes()),
    );
}
pub struct Air {
    listener: TcpListener,
    player: Child,
    stream: Option<TcpStream>,
}
impl Air {
    pub fn new() -> io::Result<Self> {
        let host = |key: &str| {
            std::env::var(key)
                .ok()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| io::Error::other(format!("Set {key} to the Cove host name")))
        };
        let air = host("VIENEU_AIR_HOST")?;
        let mini = host("VIENEU_SOURCE_HOST")?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let player = Command::new("cove")
            .args([
                "exec",
                "--host",
                &air,
                "--service",
                &format!("AUDIO={mini}:{port}"),
                "--",
                "/bin/zsh",
                "-c",
                RECEIVE,
            ])
            .stdin(Stdio::null())
            .spawn()?;
        Ok(Self {
            listener,
            player,
            stream: None,
        })
    }
    pub fn send(&mut self, data: &[u8]) -> io::Result<()> {
        let end = Instant::now() + Duration::from_secs(15);
        while self.stream.is_none() {
            if self.player.try_wait()?.is_some() {
                return Err(io::Error::other("MacBook Air disconnected"));
            }
            match self.listener.accept() {
                Ok((s, _)) => {
                    s.set_nodelay(true)?;
                    s.set_write_timeout(Some(Duration::from_secs(30)))?;
                    self.stream = Some(s);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < end => {
                    thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(e),
            }
        }
        self.stream.as_mut().unwrap().write_all(data)
    }
    pub fn finish(mut self) -> io::Result<()> {
        drop(self.stream.take());
        if self.player.wait()?.success() {
            Ok(())
        } else {
            Err(io::Error::other("MacBook Air playback failed"))
        }
    }
}
impl Drop for Air {
    fn drop(&mut self) {
        if matches!(self.player.try_wait(), Ok(None)) {
            let _ = self.player.kill();
            let _ = self.player.wait();
        }
    }
}
fn header(out: &mut File, n: u32) -> io::Result<()> {
    let mut h = *b"RIFF....WAVEfmt \x10\0\0\0\x01\0\x01\0........\x02\0\x10\0data....";
    h[4..8].copy_from_slice(&(n + 36).to_le_bytes());
    h[24..28].copy_from_slice(&48000u32.to_le_bytes());
    h[28..32].copy_from_slice(&96000u32.to_le_bytes());
    h[40..44].copy_from_slice(&n.to_le_bytes());
    out.rewind()?;
    out.write_all(&h)
}
pub fn wav(
    path: &Path,
    produce: impl FnOnce(&mut (dyn Write + Send)) -> io::Result<()>,
) -> io::Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| {
        header(&mut file, 0)?;
        produce(&mut file)?;
        let n = file.stream_position()? - 44;
        if n > u32::MAX as u64 - 36 || n == 0 {
            return Err(io::Error::other("Invalid WAV size"));
        }
        header(&mut file, n as u32)?;
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}
