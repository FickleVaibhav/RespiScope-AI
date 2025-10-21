from pathlib import Path
import uuid
import soundfile as sf

DATA_DIR = Path("Data")
RECORDINGS_DIR = DATA_DIR / "recordings"
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

def save_wav_bytes(wav_bytes: bytes, filename=None):
    if filename is None:
        filename = f"{uuid.uuid4().hex}.wav"
    out_path = RECORDINGS_DIR / filename
    with open(out_path, "wb") as f:
        f.write(wav_bytes)
    return str(out_path)

def write_numpy_wav(y, sr, filename=None):
    if filename is None:
        filename = f"{uuid.uuid4().hex}.wav"
    out_path = RECORDINGS_DIR / filename
    sf.write(str(out_path), y, sr, format='WAV', subtype='PCM_16')
    return str(out_path)
