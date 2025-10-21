import numpy as np
import librosa
import cv2
from pathlib import Path
import imageio
import scipy.io as sio

DATA_DIR = Path("Data")
SPEC_DIR = DATA_DIR / "spectrograms"
SPEC_DIR.mkdir(parents=True, exist_ok=True)

# Default parameters - tune with tools/compare_spectrograms.py if needed
SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 2048
HOP_LENGTH = 512
OUT_SHAPE = (64, 38)  # (height, width)

def wav_to_mel_image_array(wav_path,
                           sr=SAMPLE_RATE,
                           n_mels=N_MELS,
                           n_fft=N_FFT,
                           hop_length=HOP_LENGTH,
                           out_shape=OUT_SHAPE,
                           normalize=True):
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if normalize:
        mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    else:
        mel_norm = mel_db
    resized = cv2.resize(mel_norm, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_AREA)
    img = np.expand_dims(resized.astype('float32'), axis=-1)
    return img

def save_spec_image(wav_path, out_name=None):
    img = wav_to_mel_image_array(wav_path)
    if out_name is None:
        out_name = Path(wav_path).stem + "_spec.png"
    out_path = SPEC_DIR / out_name
    img8 = (img[:,:,0] * 255).astype('uint8')
    imageio.imwrite(str(out_path), img8)
    return str(out_path)

def load_repo_mat_images(mat_path: str):
    mat = sio.loadmat(mat_path)
    for k,v in mat.items():
        if isinstance(v, np.ndarray):
            if 64 in v.shape and 38 in v.shape:
                return v, k
    return mat, None
