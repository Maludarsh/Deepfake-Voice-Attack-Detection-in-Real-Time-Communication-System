import sys
import os
import librosa
import numpy as np
import torch
import torch.nn.functional as F
from model_cnn_lstm import build_model

def extract_features(audio, sr, n_mfcc=17, maxlen=100):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    x = mfcc.T
    x_pad = np.pad(x, ((0, maxlen - x.shape[0]), (0, 0)), 'constant')[:maxlen]
    return x_pad

def load_model(input_size, model_path="models/model_cnn_lstm.pth", num_classes=2):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}")
    model = build_model(input_size=input_size, num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

def predict(model, features):
    with torch.no_grad():
        feats = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        logits = model(feats)
        prob = F.softmax(logits, dim=-1).cpu().numpy()[0]
        label = prob.argmax()
        print(f"Probabilities: {prob}")  # Diagnostic
    return label, prob

def main(audio_path):
    sr = 16000
    input_size = 17
    model_path = "models/model_cnn_lstm.pth"
    if not os.path.exists(audio_path):
        print(f"Audio file not found: {audio_path}")
        return
    audio, _ = librosa.load(audio_path, sr=sr)
    features = extract_features(audio, sr, n_mfcc=input_size)
    model = load_model(input_size, model_path=model_path)
    label, prob = predict(model, features)
    result = "Fake (Deepfake)" if label == 1 else "Original (Genuine)"
    print(f"\nResult: {result}")
    print(f"Confidence: {prob[label]:.2f}")

if __name__ == "__main__":
    # Diagnostic: test on files from your training set!
    real_path = "data/real/real_1.wav"
    fake_path = "data/fake/fake_1.wav"
    if os.path.exists(real_path):
        print("\nTesting on training REAL file:")
        main(real_path)
    if os.path.exists(fake_path):
        print("\nTesting on training FAKE file:")
        main(fake_path)
    # CLI usage
    if len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        print("Usage: python analyze_voice.py <audio_file.wav>")