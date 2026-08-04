import os
import librosa
import numpy as np

def load_audio_files(folder, sr=16000):
    audio_list = []
    for filename in os.listdir(folder):
        if filename.endswith('.wav'):
            audio_path = os.path.join(folder, filename)
            audio, _ = librosa.load(audio_path, sr=sr)
            audio_list.append(audio)
    return audio_list

def make_dataset(real_folder, fake_folder, sr=16000, n_mfcc=125):
    X, y = [], []
    for audio in load_audio_files(real_folder, sr):
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        X.append(mfcc.T)
        y.append(0)
    for audio in load_audio_files(fake_folder, sr):
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        X.append(mfcc.T)
        y.append(1)
    maxlen = 100
    X_pad = [np.pad(x, ((0, maxlen-x.shape[0]), (0,0)), 'constant')[:maxlen] for x in X]
    return np.stack(X_pad), np.array(y)