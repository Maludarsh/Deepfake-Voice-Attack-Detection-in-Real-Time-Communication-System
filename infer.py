import os
import sys
import joblib
import librosa
import numpy as np
import torch
import torch.nn.functional as F

from model_cnn_lstm import build_model  # must be importable

SR = 16000
N_MFCC = 125
MAXLEN = 100
MODEL_PATH = "models/model_cnn_lstm_best.pth"
SCALER_PATH = "models/feat_scaler.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)
    model = build_model(input_size=N_MFCC, num_classes=2)
    ckpt = torch.load(MODEL_PATH, map_location='cpu')
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    try:
        model.load_state_dict(state, strict=False)
    except Exception as e:
        model.load_state_dict(state)
    model.eval()
    return model

def load_scaler():
    if not os.path.exists(SCALER_PATH):
        return None
    sc = joblib.load(SCALER_PATH)
    return sc

def extract_mfcc(audio, sr=SR, n_mfcc=N_MFCC, maxlen=MAXLEN):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    x = mfcc.T
    if x.shape[0] < maxlen:
        x = np.pad(x, ((0, maxlen - x.shape[0]), (0, 0)), 'constant')
    else:
        x = x[:maxlen]
    return x.astype(np.float32)

def apply_scaler(feats, scaler_obj):
    if scaler_obj is None:
        return feats
    if isinstance(scaler_obj, dict):
        print("Scaler is dict keys:", list(scaler_obj.keys()))
        return (feats - scaler_obj["mean"]) / (scaler_obj["std"] + 1e-9)
    if hasattr(scaler_obj, "mean_") and hasattr(scaler_obj, "scale_"):
        print("Scaler mean_ shape:", scaler_obj.mean_.shape, "scale_ shape:", scaler_obj.scale_.shape)
        return (feats - scaler_obj.mean_) / (scaler_obj.scale_ + 1e-9)
    print("Unknown scaler type:", type(scaler_obj))
    return feats

def run_inference(wav_path):
    print("Loading model...")
    model = load_model()
    scaler = load_scaler()
    print("Loading audio:", wav_path)
    audio, sr = librosa.load(wav_path, sr=SR, mono=True)
    print("Audio loaded: sr=", sr, " len=", audio.shape[0])
    feats = extract_mfcc(audio, sr=SR)
    print("MFCC shape:", feats.shape)
    if scaler is not None:
        feats_scaled = apply_scaler(feats, scaler)
        print("Applied scaler, feats min/max:", feats_scaled.min(), feats_scaled.max())
    else:
        feats_scaled = feats
        print("No scaler loaded")
    x = torch.tensor(feats_scaled, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
    print("Logits:", logits.cpu().numpy())
    print("Probs:", probs)
    print("FAKE prob:", float(probs[1]))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python infer_from_wav.py mic_test_*.wav")
        sys.exit(1)
    run_inference(sys.argv[1])