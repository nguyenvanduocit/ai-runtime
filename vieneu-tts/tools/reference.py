"""Generate small, deterministic differential test fixtures with the SDK."""

from pathlib import Path
import sys, os
import numpy as np

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))
from speak import load, stream

folder = root / "models/check"
folder.mkdir(exist_ok=True)
engine = load(reference=True)
np.random.seed(42)
frames = []
original = engine._acoustic_frame


def capture(*args):
    codes, stop = original(*args)
    frames.append(codes)
    return codes, stop


engine._acoustic_frame = capture


class Save:
    def __init__(self, session, name):
        self.session, self.name = session, name

    def run(self, outputs, inputs):
        result = self.session.run(outputs, inputs)
        if self.name:
            x = inputs.get("inputs_embeds", inputs.get("token_emb"))
            x.tofile(folder / (self.name + ".in"))
            result[0].tofile(folder / (self.name + ".out"))
            self.name = None
        return result


for s in ["sess_pre", "sess_dec", "sess_ac"]:
    setattr(engine, s, Save(getattr(engine, s), s))
list(
    stream(
        engine,
        "Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy Mac mini.",
        "Hải Đăng",
    )
)
codes = np.asarray(frames, dtype=np.int32)
codes.tofile(folder / "codes")
state = engine._stream_new_state()
np.concatenate(
    [engine._stream_decode(codes[i : i + 4], state) for i in range(0, len(codes), 4)]
).tofile(folder / "mono")
print(len(frames))
