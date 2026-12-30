"""Offline VieNeu Turbo streaming CLI for the bundled voices."""
import argparse
import json
import tempfile
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf
from air import RATE, play
from turbo import PresetEngine, Turbo, default_threads
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions
from vieneu_utils.core_utils import gaps_to_silence, pause_pad_samples, strip_encoder_pad_frame

ROOT = Path(__file__).resolve().parent
PRESETS = json.loads(files('vieneu').joinpath('assets/voices_v3_turbo.json').read_text('utf-8'))['presets']


def load(reference=False, threads=None, native=True):
    cls = PresetEngine if reference else Turbo
    options = {} if reference else {'native': native}
    return cls(onnx_dir=ROOT / 'models/int8', codec_dir=ROOT / 'models/codec',
               threads=threads or default_threads(), **options)


def stream(engine, text, voice):
    preset = PRESETS[voice]
    speaker = np.asarray(preset['speaker_emb'], dtype=np.float32)
    codes = strip_encoder_pad_frame(np.asarray(preset['codes'], dtype=np.int64))
    chunks, gaps = normalize_to_chunks_v3_with_gaps(text, max_chars=256)
    pauses = gaps_to_silence(gaps)
    last = None
    for i, chunk in enumerate(chunks):
        phonemes = phonemize_text_with_emotions(chunk)
        first = True
        for block in engine.infer_stream(phonemes=phonemes, speaker_emb=speaker, ref_codes=codes):
            if not block.size:
                continue
            if not np.isfinite(block).all():
                raise ValueError("Non-finite audio")
            if first and last is not None:
                pad = pause_pad_samples(last, block, RATE, pauses[i - 1])
                if pad > 0:
                    yield np.zeros(pad, np.float32)
            first = False
            last = block
            yield block
    if last is None:
        raise ValueError("No audio generated")


def read_aloud(text, voice, engine):
    if text is not None:
        play(stream(engine, text, voice))
        return
    # In a terminal, retain one engine until EOF. Closing each audio pipe
    # separately drains even the final partial block before waiting for input.
    if sys.stdin.isatty():
        print('Mỗi dòng là một lượt đọc. Nhấn Ctrl+D để thoát.', file=sys.stderr)
    for line in sys.stdin:
        if line.strip():
            play(stream(engine, line.strip(), voice))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('text', nargs='?', help='Omit with --air to read successive lines')
    p.add_argument('-v', '--voice', choices=list(PRESETS), default='Mai Anh')
    destination = p.add_mutually_exclusive_group()
    destination.add_argument('-o', '--output', type=Path, help='Local WAV path (default sample.wav)')
    destination.add_argument('--air', action='store_true', help='Stream audio to the MacBook Air via Cove')
    backend = p.add_mutually_exclusive_group()
    backend.add_argument('--reference', action='store_true')
    backend.add_argument('--portable', action='store_true', help='Use FP32 audio tables even on Apple Silicon')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.text is not None and not args.text.strip():
        p.error('Text cannot be empty')
    if args.text is None and not args.air:
        p.error('Provide text or use --air for line-by-line speech')
    output_path = args.output or Path('sample.wav')
    if output_path.suffix.lower() != '.wav':
        p.error('Provide a .wav output path')
    np.random.seed(args.seed)
    engine = load(args.reference, native=not args.portable)
    if args.air:
        try:
            read_aloud(args.text, args.voice, engine)
        except (OSError, subprocess.CalledProcessError) as exc:
            p.exit(1, f'Không phát được trên MacBook Air. Kiểm tra Cove và SoX. {exc}\n')
        return
    with tempfile.TemporaryDirectory(dir=output_path.parent) as temp:
        wav = Path(temp) / 'synthesis.wav'
        with sf.SoundFile(wav, 'w', RATE, 1, subtype='PCM_16') as output:
            for block in stream(engine, args.text, args.voice):
                output.write(block)
        wav.replace(output_path)
    print(output_path)


if __name__ == '__main__':
    main()
