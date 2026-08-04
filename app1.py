# app.py
"""
VocalGuard - Complete Streamlit Dashboard
FIXED: Proper threading without Streamlit session state access in threads
"""

import streamlit as st
import numpy as np
import torch
import torch.nn.functional as F
import librosa
import joblib
import os
import matplotlib.pyplot as plt
import tempfile
import pandas as pd
import sounddevice as sd
import noisereduce as nr
import threading
import datetime
import csv
import math
import time
from queue import Queue, Empty
from model_cnn_lstm import build_model

# ==================== CONFIGURATION ====================
SR = 16000
N_MFCC = 125
MAXLEN = 100
MODEL_PATH = "models/model_cnn_lstm_best.pth"
SCALER_PATH = "models/feature_scaler.joblib"
LIVE_SR = SR
LIVE_DURATION = 0.5
SMOOTH_WINDOW = 5
FAKE_THRESHOLD = 0.60
ALERT_ON_FAKE = True
LOG_CSV = "live_fake_events.csv"

# ==================== THREAD-SAFE DATA ====================
class LiveDetectionState:
    """Thread-safe state for live detection"""
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.wave_chunk = None
        self.proba = [0.5, 0.5]
        self.features = (0.0, 0.0, 0.0)
        self.status = {"prob": 0.0, "label": "IDLE", "time": None}
        self.events = []
        self.audio_queue = Queue(maxsize=5)
        self.stop_event = threading.Event()
    
    def update(self, wave, proba, features, status):
        with self.lock:
            self.wave_chunk = wave
            self.proba = proba
            self.features = features
            self.status = status
    
    def add_event(self, event):
        with self.lock:
            self.events.append(event)
    
    def get_all(self):
        with self.lock:
            return {
                "wave": self.wave_chunk,
                "proba": self.proba.copy() if isinstance(self.proba, list) else self.proba,
                "features": self.features,
                "status": self.status.copy(),
                "events": self.events.copy()
            }

# Create global state object for live detection
live_state = LiveDetectionState()

# ==================== SESSION STATE INITIALIZATION ====================
def init_session_state():
    """Initialize all session state variables"""
    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "recorded_events" not in st.session_state:
        st.session_state.recorded_events = []
    if "model" not in st.session_state:
        st.session_state.model = None
    if "scaler" not in st.session_state:
        st.session_state.scaler = None

init_session_state()

# ==================== CSS STYLING ====================
st.markdown("""
<style>
body, .stApp { background-color: #21282e; color: #fff; }
h1, h2, h3, h4 { color: #fff; font-family: 'Segoe UI', sans-serif; }
.big-status-fake { 
    background: linear-gradient(135deg, #7d2d2d, #a93d3d);
    color: #ff6b6b;
    font-size: 1.8em;
    border-radius: 12px;
    padding: 20px;
    margin: 1em 0;
    font-weight: bold;
    border: 2px solid #ff6b6b;
    text-align: center;
}
.big-status-real { 
    background: linear-gradient(135deg, #153b29, #0f5a3d);
    color: #7af3ba;
    font-size: 1.8em;
    border-radius: 12px;
    padding: 20px;
    margin: 1em 0;
    font-weight: bold;
    border: 2px solid #7af3ba;
    text-align: center;
}
div.stButton > button { 
    background-color: #FA3C4C;
    color: white;
    border-radius: 8px;
}
.metric-box {
    background: #1a2332;
    border-left: 4px solid #65c18c;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

# ==================== MODEL LOADING ====================
@st.cache_resource
def load_model_and_scaler():
    """Load model and scaler once"""
    model = None
    scaler = None
    
    try:
        if os.path.exists(MODEL_PATH):
            device = torch.device("cpu")
            model = build_model(input_size=N_MFCC, num_classes=2)
            ckpt = torch.load(MODEL_PATH, map_location=device)
            
            if isinstance(ckpt, dict) and "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
            else:
                model.load_state_dict(ckpt)
            
            model.eval()
    except Exception as e:
        st.error(f"Model error: {e}")
    
    try:
        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        st.warning(f"Scaler error: {e}")
    
    return model, scaler

# ==================== UTILITY FUNCTIONS ====================
def clamp_probability(value):
    """Safely clamp probability"""
    try:
        val = float(value)
        if math.isnan(val):
            return 0.5
        return max(0.0, min(val, 1.0))
    except:
        return 0.5

def extract_mfcc(audio, sr=SR, n_mfcc=N_MFCC, maxlen=MAXLEN):
    """Extract MFCC features"""
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if audio.size == 0:
        return np.zeros((maxlen, n_mfcc), dtype=np.float32)
    
    try:
        if sr != SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=n_mfcc)
    except:
        return np.zeros((maxlen, n_mfcc), dtype=np.float32)
    
    x = mfcc.T
    if x.shape[0] < maxlen:
        x = np.pad(x, ((0, maxlen - x.shape[0]), (0, 0)), mode="constant")
    else:
        x = x[:maxlen]
    return x.astype(np.float32)

def apply_scaler(feats, scaler_obj):
    """Apply scaling"""
    if scaler_obj is None:
        return feats
    
    try:
        if hasattr(scaler_obj, "mean_") and hasattr(scaler_obj, "scale_"):
            shape = feats.shape
            feats_flat = feats.reshape(1, -1)
            feats_scaled = (feats_flat - scaler_obj.mean_) / (scaler_obj.scale_ + 1e-9)
            return feats_scaled.reshape(shape)
    except:
        pass
    return feats

def predict_from_audio(audio, model, scaler):
    """Predict FAKE/REAL"""
    if model is None:
        return None
    
    try:
        feats = extract_mfcc(audio, sr=SR)
        feats = apply_scaler(feats, scaler)
        x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
        return probs
    except:
        return None

def estimate_pitch_jitter(audio, sr=SR):
    """Estimate pitch and jitter"""
    try:
        if len(audio) < 2048:
            audio = np.pad(audio, (0, 2048 - len(audio)), 'constant')
        f0 = librosa.yin(audio, fmin=50, fmax=600, sr=sr, frame_length=2048, hop_length=256)
        f0_valid = f0[~np.isnan(f0)]
        if len(f0_valid) == 0:
            return 0.0, 0.0
        median_f0 = float(np.median(f0_valid))
        jitter = float(np.std(np.diff(f0_valid)) / (np.mean(f0_valid) + 1e-9)) if len(f0_valid) >= 2 else 0.0
        return median_f0, jitter
    except:
        return 0.0, 0.0

def estimate_speaking_rate(audio, sr=SR):
    """Estimate speaking rate"""
    try:
        if len(audio) < 256:
            return 0.0
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        duration = max(1.0, len(audio) / sr)
        return float(len(onsets) / duration)
    except:
        return 0.0

def simple_vad(audio, threshold=0.01):
    """Voice activity detection"""
    return float(np.mean(np.abs(audio))) > threshold

# ==================== LIVE DETECTION ====================
def audio_callback(indata, frames, time_info, status):
    """Audio stream callback"""
    try:
        data = np.asarray(indata, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        live_state.audio_queue.put_nowait(data.copy())
    except:
        pass

def live_detection_worker(model, scaler):
    """Background worker for live detection - NO STREAMLIT CALLS"""
    prob_history = []
    
    while live_state.running:
        try:
            chunk = live_state.audio_queue.get(timeout=0.3)
        except Empty:
            continue
        
        chunk = np.asarray(chunk, dtype=np.float32).flatten()
        
        if len(chunk) == 0 or not simple_vad(chunk):
            continue
        
        # Denoise
        try:
            chunk_denoised = nr.reduce_noise(y=chunk, sr=LIVE_SR, stationary=False)
        except:
            chunk_denoised = chunk
        
        # Predict
        probs = predict_from_audio(chunk_denoised, model, scaler)
        if probs is None:
            continue
        
        # Smooth
        prob_history.append(float(probs[1]))
        if len(prob_history) > SMOOTH_WINDOW:
            prob_history.pop(0)
        
        smooth_prob = float(np.mean(prob_history))
        label = "FAKE" if smooth_prob >= FAKE_THRESHOLD else "REAL"
        
        # Extract features
        median_f0, jitter = estimate_pitch_jitter(chunk_denoised, sr=LIVE_SR)
        speak_rate = estimate_speaking_rate(chunk_denoised, sr=LIVE_SR)
        
        # Update state (thread-safe)
        live_state.update(
            wave=chunk_denoised,
            proba=[float(probs[0]), float(probs[1])],
            features=(median_f0, jitter, speak_rate),
            status={
                "prob": smooth_prob,
                "label": label,
                "time": datetime.datetime.now().strftime("%H:%M:%S")
            }
        )
        
        # Add event (thread-safe)
        event = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prob_fake": smooth_prob,
            "label": label
        }
        live_state.add_event(event)
        
        # Log to CSV
        try:
            with open(LOG_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                if f.tell() == 0:
                    writer.writerow(["timestamp", "prob_fake", "label"])
                writer.writerow([event["timestamp"], smooth_prob, label])
        except:
            pass
        
        # Alert
        if smooth_prob >= FAKE_THRESHOLD and ALERT_ON_FAKE:
            try:
                t = np.linspace(0, 0.2, int(0.2 * LIVE_SR))
                alert = 0.3 * np.sin(2 * np.pi * 800 * t)
                sd.play(alert, LIVE_SR, blocking=False)
            except:
                pass

def start_live():
    """Start live detection"""
    if st.session_state.live_running:
        return
    
    if st.session_state.model is None:
        st.error("Model not loaded!")
        return
    
    st.session_state.live_running = True
    live_state.running = True
    live_state.stop_event.clear()
    live_state.audio_queue = Queue(maxsize=5)
    live_state.events = []
    live_state.status = {"prob": 0.0, "label": "IDLE", "time": None}
    
    try:
        stream = sd.InputStream(
            samplerate=LIVE_SR,
            channels=1,
            blocksize=int(LIVE_SR * LIVE_DURATION),
            callback=audio_callback,
            dtype='float32'
        )
        stream.start()
        
        thread = threading.Thread(
            target=live_detection_worker,
            args=(st.session_state.model, st.session_state.scaler),
            daemon=True
        )
        thread.start()
        
        st.success("✅ Live detection started!")
    except Exception as e:
        st.error(f"Start error: {e}")
        st.session_state.live_running = False
        live_state.running = False

def stop_live():
    """Stop live detection"""
    st.session_state.live_running = False
    live_state.running = False
    st.info("✅ Live detection stopped")

# ==================== PAGE LAYOUT ====================
st.set_page_config(page_title="VocalGuard", layout="wide")

st.markdown(
    '<div style="display:flex;align-items:center;margin-bottom:2rem;">'
    '<img src="https://img.icons8.com/ios-filled/70/ffffff/microphone.png" style="height:1.5em;margin-right:10px;"/>'
    '<span style="font-size:2.5em;font-weight:800;">VocalGuard</span>'
    '</div>',
    unsafe_allow_html=True
)
st.markdown("**Real-time deepfake voice detection**")

# Load model once
st.session_state.model, st.session_state.scaler = load_model_and_scaler()

if st.session_state.model:
    st.success("✅ Model loaded")
else:
    st.error("❌ Model not found")

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(["📁 File Analysis", "🎙️ Live Detection", "📊 Logs"])

# ==================== TAB 1: FILE ANALYSIS ====================
with tab1:
    st.subheader("Upload Audio File")
    uploaded = st.file_uploader("Choose .wav file", type=["wav"])
    
    if uploaded:
        st.markdown(f'<div class="metric-box">📄 {uploaded.name} ({uploaded.size/1024:.1f} KB)</div>', unsafe_allow_html=True)
        
        try:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp.write(uploaded.getbuffer())
            tmp.close()
            
            audio, sr = librosa.load(tmp.name, sr=SR)
            
            col_wave, col_info = st.columns([2, 1])
            with col_wave:
                fig, ax = plt.subplots(figsize=(12, 3))
                times = np.linspace(0, len(audio)/sr, len(audio))
                ax.plot(times, audio, color="#65c18c")
                ax.set_facecolor("#21282e")
                fig.patch.set_facecolor("#21282e")
                st.pyplot(fig, width='stretch')
                plt.close()
            
            with col_info:
                st.metric("Duration", f"{len(audio)/sr:.2f}s")
                st.metric("Sample Rate", f"{sr} Hz")
                st.metric("RMS", f"{np.sqrt(np.mean(audio**2)):.4f}")
            
            f0, jitter = estimate_pitch_jitter(audio)
            rate = estimate_speaking_rate(audio)
            
            col_f1, col_f2, col_f3 = st.columns(3)
            col_f1.metric("Pitch", f"{f0:.0f} Hz")
            col_f2.metric("Jitter", f"{jitter:.4f}")
            col_f3.metric("Rate", f"{rate:.2f}/sec")
            
            if st.button("🔍 Analyze", use_container_width=True):
                if st.session_state.model is None:
                    st.error("Model not loaded")
                else:
                    probs = predict_from_audio(audio, st.session_state.model, st.session_state.scaler)
                    if probs is not None:
                        real = clamp_probability(probs[0])
                        fake = clamp_probability(probs[1])
                        label = "FAKE" if fake > real else "REAL"
                        
                        if label == "FAKE":
                            st.markdown(f'<div class="big-status-fake">🚨 FAKE<br/>{fake*100:.1f}%</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="big-status-real">✅ REAL<br/>{real*100:.1f}%</div>', unsafe_allow_html=True)
                        
                        col_r, col_f = st.columns(2)
                        col_r.metric("Real", f"{real*100:.1f}%")
                        col_f.metric("Fake", f"{fake*100:.1f}%")
                        st.progress(fake)
                        
                        st.session_state.recorded_events.append({
                            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "file": uploaded.name,
                            "label": label,
                            "prob": fake
                        })
            
            os.unlink(tmp.name)
        except Exception as e:
            st.error(f"Error: {e}")

# ==================== TAB 2: LIVE DETECTION ====================
with tab2:
    st.subheader("Real-Time Microphone Detection")
    
    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button("▶️ START", disabled=st.session_state.live_running, use_container_width=True):
            start_live()
            time.sleep(0.5)
            st.rerun()
    
    with col_stop:
        if st.button("⏹️ STOP", disabled=not st.session_state.live_running, use_container_width=True):
            stop_live()
            time.sleep(0.5)
            st.rerun()
    
    # Get live state data
    live_data = live_state.get_all()
    
    if st.session_state.live_running or live_data["status"]["label"] != "IDLE":
        st.markdown("#### Live Status")
        
        wave = live_data["wave"]
        if wave is not None and len(wave) > 0:
            fig, ax = plt.subplots(figsize=(12, 3))
            times = np.linspace(0, len(wave)/SR, len(wave))
            ax.plot(times, wave, color="#FFA07A")
            ax.set_facecolor("#21282e")
            fig.patch.set_facecolor("#21282e")
            st.pyplot(fig, width='stretch')
            plt.close()
        
        status = live_data["status"]
        label = status["label"]
        prob = clamp_probability(status["prob"])
        
        if label == "FAKE":
            st.markdown(f'<div class="big-status-fake">🚨 {label}<br/>{prob*100:.1f}%</div>', unsafe_allow_html=True)
        elif label == "REAL":
            st.markdown(f'<div class="big-status-real">✅ {label}<br/>{prob*100:.1f}%</div>', unsafe_allow_html=True)
        else:
            st.info("🎤 Listening...")
        
        real, fake = live_data["proba"]
        col_r, col_f = st.columns(2)
        col_r.metric("Real", f"{clamp_probability(real)*100:.1f}%")
        col_f.metric("Fake", f"{clamp_probability(fake)*100:.1f}%")
        st.progress(clamp_probability(fake))
        
        f0, jitter, rate = live_data["features"]
        col_f1, col_f2, col_f3 = st.columns(3)
        col_f1.metric("Pitch", f"{f0:.0f} Hz")
        col_f2.metric("Jitter", f"{jitter:.4f}")
        col_f3.metric("Rate", f"{rate:.2f}/sec")
        
        if live_data["events"]:
            st.markdown("#### Events")
            df = pd.DataFrame(live_data["events"][-30:])
            st.dataframe(df.sort_values("timestamp", ascending=False), width='stretch', height=250)

# ==================== TAB 3: LOGS ====================
with tab3:
    st.subheader("Detection History")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Recorded")
        if st.session_state.recorded_events:
            df = pd.DataFrame(st.session_state.recorded_events)
            st.metric("Total", len(df))
            st.dataframe(df, width='stretch', height=250)
            st.download_button("📥 Download", df.to_csv(index=False), "recorded.csv", "text/csv", use_container_width=True)
        else:
            st.info("No data")
    
    with col2:
        st.markdown("#### Live")
        live_data = live_state.get_all()
        if live_data["events"]:
            df = pd.DataFrame(live_data["events"])
            st.metric("Total", len(df))
            fake = len(df[df["label"] == "FAKE"])
            st.metric("FAKE", fake)
            st.dataframe(df, width='stretch', height=250)
            st.download_button("📥 Download", df.to_csv(index=False), "live.csv", "text/csv", use_container_width=True)
        else:
            st.info("No data")

st.markdown("---")
st.caption("VocalGuard v1.0 ✅")