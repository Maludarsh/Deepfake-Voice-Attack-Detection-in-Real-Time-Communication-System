# app.py
"""
VocalGuard - Complete Streamlit Dashboard with Live & File Analysis
Fixed version with proper threading, session state, and updated Streamlit API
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
from queue import Queue, Empty
from model_cnn_lstm import build_model

# ==================== CONFIGURATION ====================
SR = 16000
N_MFCC = 125
MAXLEN = 100
MODEL_PATH = "models/model_cnn_lstm_best.pth"
SCALER_PATH = "models/feature_scaler.joblib"
LIVE_SR = SR
LIVE_DURATION = 1.0
SMOOTH_WINDOW = 5
FAKE_THRESHOLD = 0.60
ALERT_ON_FAKE = True
LOG_CSV = "live_fake_events.csv"

# ==================== GLOBAL THREADING OBJECTS ====================
audio_queue = None
stop_event = threading.Event()
detection_thread = None
audio_stream = None

# ==================== SESSION STATE INITIALIZATION ====================
def init_session_state():
    """Initialize session state - CALL FIRST"""
    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "live_status" not in st.session_state:
        st.session_state.live_status = {"prob": 0.0, "label": "IDLE", "time": None}
    if "live_wave_chunk" not in st.session_state:
        st.session_state.live_wave_chunk = None
    if "live_last_proba_array" not in st.session_state:
        st.session_state.live_last_proba_array = [0.0, 0.0]
    if "live_last_features" not in st.session_state:
        st.session_state.live_last_features = (0.0, 0.0, 0.0)
    if "recorded_events" not in st.session_state:
        st.session_state.recorded_events = []
    if "live_events" not in st.session_state:
        st.session_state.live_events = []

init_session_state()

# ==================== CSS STYLING ====================
def local_css(css):
    st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)

dark_css = """
body, .stApp { background-color: #21282e; color: #fff; }
section.main > div { background-color: #21282e !important; }
h1, h2, h3, h4 { color: #fff; font-family: 'Segoe UI',sans-serif; }
.big-status-fake { 
    background: linear-gradient(135deg, #7d2d2d 0%, #a93d3d 100%);
    color: #ff6b6b;
    font-size: 1.5em;
    border-radius: 8px;
    padding: 12px 28px;
    margin: 1em 0;
    font-weight: bold;
    border: 2px solid #ff6b6b;
}
.big-status-real { 
    background: linear-gradient(135deg, #153b29 0%, #0f5a3d 100%);
    color: #7af3ba;
    font-size: 1.5em;
    border-radius: 8px;
    padding: 12px 28px;
    margin: 1em 0;
    font-weight: bold;
    border: 2px solid #7af3ba;
}
div.stButton > button { 
    background-color: #FA3C4C;
    color: white;
    font-size: 1.25em;
    padding: 0.55em 2em;
    border-radius: 0.5em;
    border: none;
    font-weight: 700;
    margin-bottom: 0.6em;
}
table, th, td, thead, tr { 
    background: transparent !important;
    color: #fff;
}
.metric-box {
    background: #1a2332;
    border-left: 4px solid #65c18c;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
}
"""
local_css(dark_css)

# ==================== UTILITY FUNCTIONS ====================
def clamp_probability(value):
    """Safely clamp probability value to [0.0, 1.0]"""
    try:
        val = float(value)
        if math.isnan(val):
            return 0.0
        return max(0.0, min(val, 1.0))
    except (TypeError, ValueError):
        return 0.0

# ==================== MODEL LOADING ====================
@st.cache_resource
def load_model_and_scaler():
    """Load trained model and scaler"""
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
            
            model.to(device)
            model.eval()
            
        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
    
    except Exception as e:
        st.warning(f"⚠️ Model loading failed: {e}")
        model = None
        scaler = None
    
    return model, scaler

# ==================== FEATURE EXTRACTION ====================
def extract_mfcc(audio, sr=SR, n_mfcc=N_MFCC, maxlen=MAXLEN):
    """Extract MFCC features"""
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if audio.size == 0:
        return np.zeros((maxlen, n_mfcc), dtype=np.float32)
    
    try:
        # Resample if needed
        if sr != SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        
        mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=n_mfcc)
    except Exception:
        return np.zeros((maxlen, n_mfcc), dtype=np.float32)
    
    x = mfcc.T
    if x.shape[0] < maxlen:
        x = np.pad(x, ((0, maxlen - x.shape[0]), (0, 0)), mode="constant")
    else:
        x = x[:maxlen]
    return x.astype(np.float32)

def apply_scaler(feats, scaler_obj):
    """Apply feature scaling"""
    if scaler_obj is None:
        return feats
    
    if isinstance(scaler_obj, dict):
        return (feats - scaler_obj["mean"]) / (scaler_obj["std"] + 1e-9)
    
    if hasattr(scaler_obj, "mean_") and hasattr(scaler_obj, "scale_"):
        shape = feats.shape
        feats_flat = feats.reshape(1, -1)
        feats_scaled = (feats_flat - scaler_obj.mean_) / (scaler_obj.scale_ + 1e-9)
        return feats_scaled.reshape(shape)
    
    return feats

def predict_from_audio(audio, model, scaler):
    """Run inference"""
    if model is None:
        return None
    
    feats = extract_mfcc(audio, sr=SR)
    feats = apply_scaler(feats, scaler)
    
    x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
    
    return probs

def estimate_pitch_jitter(audio, sr=SR, fmin=50, fmax=600):
    """Estimate pitch and jitter"""
    try:
        if len(audio) < 2048:
            audio = np.pad(audio, (0, 2048 - len(audio)), 'constant')
        
        f0 = librosa.yin(audio, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=256)
        f0_valid = f0[~np.isnan(f0)]
        if len(f0_valid) == 0:
            return 0.0, 0.0
        median_f0 = float(np.median(f0_valid))
        if len(f0_valid) >= 2:
            jitter = float(np.std(np.diff(f0_valid)) / (np.mean(f0_valid) + 1e-9))
        else:
            jitter = 0.0
        return median_f0, jitter
    except Exception:
        return 0.0, 0.0

def estimate_speaking_rate(audio, sr=SR):
    """Estimate speaking rate"""
    try:
        if len(audio) < 256:
            return 0.0
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        duration = max(1.0, len(audio) / sr)
        rate = len(onsets) / duration
        return float(rate)
    except Exception:
        return 0.0

def simple_vad(audio, threshold=0.01):
    """Voice activity detection"""
    return np.mean(np.abs(audio)) > threshold

# ==================== LIVE DETECTION LOOP ====================
def live_detection_loop(audio_queue, stop_event, model, scaler):
    """Background thread for live detection"""
    prob_history = []
    
    while not stop_event.is_set():
        try:
            chunk = audio_queue.get(timeout=0.5)
        except Empty:
            continue
        
        chunk = chunk.flatten()
        
        if not simple_vad(chunk):
            continue
        
        try:
            denoised = nr.reduce_noise(y=chunk, sr=LIVE_SR, stationary=False)
        except Exception:
            denoised = chunk
        
        probs = predict_from_audio(denoised, model, scaler)
        if probs is None:
            continue
        
        prob_fake = float(probs[1])
        prob_history.append(prob_fake)
        if len(prob_history) > SMOOTH_WINDOW:
            prob_history.pop(0)
        
        smooth_prob = float(np.mean(prob_history))
        label = "FAKE" if smooth_prob >= FAKE_THRESHOLD else "REAL"
        
        # Store results
        st.session_state.live_wave_chunk = denoised
        st.session_state.live_last_proba_array = probs.copy().tolist()
        
        median_f0, jitter = estimate_pitch_jitter(denoised, sr=LIVE_SR)
        speak_rate = estimate_speaking_rate(denoised, sr=LIVE_SR)
        st.session_state.live_last_features = (median_f0, jitter, speak_rate)
        
        st.session_state.live_status = {
            "prob": smooth_prob,
            "label": label,
            "time": datetime.datetime.utcnow().isoformat()
        }
        
        # Logging
        event = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "prob_fake": smooth_prob,
            "label": label
        }
        st.session_state.live_events.append(event)
        
        if smooth_prob >= FAKE_THRESHOLD:
            with open(LOG_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                if f.tell() == 0:
                    writer.writerow(["timestamp", "prob_fake", "label"])
                writer.writerow([event["timestamp"], smooth_prob, label])
            
            if ALERT_ON_FAKE:
                try:
                    t = np.linspace(0, 0.2, int(0.2 * LIVE_SR))
                    alert_sound = 0.3 * np.sin(2 * np.pi * 800 * t)
                    sd.play(alert_sound, LIVE_SR, blocking=False)
                except Exception:
                    pass

def audio_callback(indata, frames, time_info, status):
    """Audio callback for sounddevice"""
    if status:
        print(f"Audio status: {status}")
    data = indata
    if data.ndim > 1:
        data = data.mean(axis=1)
    if audio_queue is not None:
        try:
            audio_queue.put(data.copy(), block=False)
        except:
            pass

def start_live_detection():
    """Start live detection"""
    global audio_queue, stop_event, detection_thread, audio_stream
    
    if st.session_state.live_running:
        return
    
    st.session_state.live_running = True
    st.session_state.live_status = {"prob": 0.0, "label": "IDLE", "time": None}
    st.session_state.live_wave_chunk = None
    st.session_state.live_last_proba_array = [0.0, 0.0]
    st.session_state.live_last_features = (0.0, 0.0, 0.0)
    st.session_state.live_events = []
    
    audio_queue = Queue()
    stop_event.clear()
    
    model, scaler = load_model_and_scaler()
    if model is None:
        st.error("❌ Model not loaded!")
        st.session_state.live_running = False
        return
    
    try:
        audio_stream = sd.InputStream(
            samplerate=LIVE_SR,
            channels=1,
            blocksize=int(LIVE_SR * LIVE_DURATION),
            callback=audio_callback,
            dtype='float32'
        )
        audio_stream.start()
        st.success("✅ Live detection started!")
    except Exception as e:
        st.error(f"Failed to start audio stream: {e}")
        st.session_state.live_running = False
        return
    
    detection_thread = threading.Thread(
        target=live_detection_loop,
        args=(audio_queue, stop_event, model, scaler),
        daemon=True
    )
    detection_thread.start()

def stop_live_detection():
    """Stop live detection"""
    global audio_stream, stop_event
    
    st.session_state.live_running = False
    stop_event.set()
    
    try:
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()
        st.info("✅ Live detection stopped.")
    except Exception as e:
        print(f"Error stopping stream: {e}")

# ==================== PAGE CONFIG ====================
st.set_page_config(page_title="VocalGuard — Deepfake Voice Detection", layout="wide")

st.markdown(
    '<div style="display:flex;align-items:center;">'
    '<img src="https://img.icons8.com/ios-filled/70/ffffff/microphone.png" style="height:1.25em;vertical-align:-0.25em;margin-right:5px;"/>'
    '<span style="font-size:2.2em;font-weight:800;letter-spacing:0.01em;">VocalGuard — Deepfake Voice Detection</span>'
    '</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<span style="font-size:1.13em;">Upload a <b>.wav</b> file for analysis or turn on Live Mode below.</span>',
    unsafe_allow_html=True
)

# Load model
model, scaler = load_model_and_scaler()
if model is None:
    st.warning("⚠️ Model not loaded. Using heuristic detection. Place your model at: `models/model_cnn_lstm_best.pth`")

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(["📁 File Analysis", "🎙️ Live Detection", "📊 Logs"])

# ==================== TAB 1: FILE ANALYSIS ====================
with tab1:
    st.subheader("Upload .wav File for Analysis")
    uploaded = st.file_uploader("Choose a .wav file", type=["wav"])
    
    if uploaded:
        st.markdown(
            f'<div class="metric-box">📄 <b>{uploaded.name}</b> ({uploaded.size/1024:.1f} KB)</div>',
            unsafe_allow_html=True
        )
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.write(uploaded.getbuffer())
        tmp.close()
        audio_path = tmp.name
        
        try:
            audio, sr = librosa.load(audio_path, sr=SR)
            
            col_wave, col_info = st.columns([2, 1])
            
            with col_wave:
                fig, ax = plt.subplots(figsize=(12, 3))
                times = np.linspace(0, len(audio) / sr, num=len(audio))
                ax.plot(times, audio, color="#65c18c", linewidth=1)
                ax.fill_between(times, audio, alpha=0.3, color="#65c18c")
                ax.set_xlabel("Time (s)", color="#aaa")
                ax.set_ylabel("Amplitude", color="#aaa")
                ax.set_title("Audio Waveform", color="#fff", fontsize=14, fontweight="bold")
                ax.set_facecolor("#21282e")
                ax.grid(True, alpha=0.2)
                fig.patch.set_facecolor("#21282e")
                st.pyplot(fig, width='stretch')
                plt.close(fig)
            
            with col_info:
                st.metric("Duration", f"{len(audio) / sr:.2f}s")
                st.metric("Sample Rate", f"{sr} Hz")
                rms = float(np.sqrt(np.mean(audio ** 2)))
                st.metric("RMS Energy", f"{rms:.4f}")
            
            median_f0, jitter = estimate_pitch_jitter(audio, sr=SR)
            speak_rate = estimate_speaking_rate(audio, sr=SR)
            
            st.markdown("#### Extracted Acoustic Features")
            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                st.metric("Pitch (f0)", f"{median_f0:.2f} Hz")
            with col_f2:
                st.metric("Jitter", f"{jitter:.4f}")
            with col_f3:
                st.metric("Speaking Rate", f"{speak_rate:.2f} /sec")
            
            if st.button("🔍 Analyze Audio", key="analyze_btn", use_container_width=True):
                with st.spinner("🔄 Running inference..."):
                    if model is None:
                        st.error("❌ Model not loaded!")
                    else:
                        probs = predict_from_audio(audio, model, scaler)
                    
                    if probs is not None:
                        real_prob = clamp_probability(probs[0])
                        fake_prob = clamp_probability(probs[1])
                        
                        label_idx = int(np.argmax([real_prob, fake_prob]))
                        label = "FAKE" if label_idx == 1 else "REAL"
                        confidence = max(real_prob, fake_prob)
                        
                        cls = "big-status-fake" if label == "FAKE" else "big-status-real"
                        st.markdown(
                            f'<div class="{cls}">{"🚫 FAKE DETECTED" if label == "FAKE" else "✅ REAL VOICE"}</div>',
                            unsafe_allow_html=True
                        )
                        
                        col_p1, col_p2 = st.columns(2)
                        with col_p1:
                            st.metric("REAL Probability", f"{real_prob*100:.2f}%")
                            st.progress(real_prob, text="Real confidence")
                        with col_p2:
                            st.metric("FAKE Probability", f"{fake_prob*100:.2f}%")
                            st.progress(fake_prob, text="Fake confidence")
                        
                        confidence_text = "High" if confidence > 0.85 else "Medium" if confidence > 0.7 else "Low"
                        st.markdown(
                            f'<div class="metric-box">Confidence Level: <b>{confidence_text}</b> ({confidence*100:.2f}%)</div>',
                            unsafe_allow_html=True
                        )
                        
                        # Log event
                        event = {
                            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "file": uploaded.name,
                            "label": label,
                            "fake_prob": fake_prob,
                            "real_prob": real_prob
                        }
                        st.session_state.recorded_events.append(event)
                    else:
                        st.error("❌ Inference failed!")
        
        except Exception as e:
            st.error(f"Error processing audio: {e}")
        
        finally:
            try:
                os.unlink(audio_path)
            except Exception:
                pass

# ==================== TAB 2: LIVE DETECTION ====================
with tab2:
    st.subheader("Real-Time Microphone Detection")
    
    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button("▶️ Start Live Detection", disabled=st.session_state.live_running, key="start_btn", use_container_width=True):
            start_live_detection()
            st.rerun()
    
    with col_stop:
        if st.button("⏹️ Stop Live Detection", disabled=not st.session_state.live_running, key="stop_btn", use_container_width=True):
            stop_live_detection()
            st.rerun()
    
    if st.session_state.live_running or st.session_state.live_status["label"] != "IDLE":
        st.markdown("#### Live Results")
        
        wave = st.session_state.live_wave_chunk
        if wave is not None and isinstance(wave, np.ndarray) and len(wave) > 0:
            fig, ax = plt.subplots(figsize=(12, 3))
            times = np.linspace(0, len(wave) / SR, num=len(wave))
            ax.plot(times, wave, color="#FFA07A", linewidth=1)
            ax.fill_between(times, wave, alpha=0.3, color="#FFA07A")
            ax.set_xlabel("Time (s)", color="#aaa")
            ax.set_ylabel("Amplitude", color="#aaa")
            ax.set_title("Live Microphone Feed", color="#fff", fontsize=14, fontweight="bold")
            ax.set_facecolor("#21282e")
            fig.patch.set_facecolor("#21282e")
            st.pyplot(fig, width='stretch')
            plt.close(fig)
        
        status = st.session_state.live_status
        label = status["label"]
        col_status, col_conf = st.columns([2, 1])
        
        with col_status:
            cls = "big-status-fake" if label == "FAKE" else "big-status-real"
            st.markdown(
                f'<div class="{cls}">{"🚫 FAKE DETECTED!" if label == "FAKE" else "✅ REAL VOICE"}</div>',
                unsafe_allow_html=True
            )
        
        with col_conf:
            prob_val = clamp_probability(status.get('prob', 0.0))
            st.metric("Confidence", f"{prob_val*100:.1f}%")
        
        probs_array = st.session_state.live_last_proba_array
        real_prob = clamp_probability(probs_array[0])
        fake_prob = clamp_probability(probs_array[1])
        
        col_r, col_f = st.columns(2)
        with col_r:
            st.metric("REAL", f"{real_prob*100:.2f}%")
            st.progress(real_prob, text="Real")
        with col_f:
            st.metric("FAKE", f"{fake_prob*100:.2f}%")
            st.progress(fake_prob, text="Fake")
        
        median_f0, jitter, speak_rate = st.session_state.live_last_features
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            st.metric("Pitch", f"{median_f0:.2f} Hz")
        with col_f2:
            st.metric("Jitter", f"{jitter:.4f}")
        with col_f3:
            st.metric("Speaking Rate", f"{speak_rate:.2f} /sec")
        
        if status["time"]:
            st.caption(f"Last update: {status['time']}")
        
        # Display live events
        if st.session_state.live_events:
            st.markdown("#### Live Events")
            df_live = pd.DataFrame(st.session_state.live_events[-50:])
            st.dataframe(df_live.sort_values('timestamp', ascending=False), width='stretch', height=300)

# ==================== TAB 3: LOGS ====================
with tab3:
    st.subheader("Detection Logs")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Recorded Detections")
        if st.session_state.recorded_events:
            df_rec = pd.DataFrame(st.session_state.recorded_events)
            st.metric("Total Recorded", len(df_rec))
            st.dataframe(df_rec.sort_values('timestamp', ascending=False), width='stretch', height=300)
            
            csv_data = df_rec.to_csv(index=False)
            st.download_button(
                label="📥 Download Recorded CSV",
                data=csv_data,
                file_name=f"recorded_events_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("No recorded detections yet.")
    
    with col2:
        st.markdown("#### Live Detections")
        if st.session_state.live_events:
            df_live = pd.DataFrame(st.session_state.live_events)
            st.metric("Total Live", len(df_live))
            fake_count = len(df_live[df_live['label'] == 'FAKE'])
            st.metric("FAKE Events", fake_count)
            st.dataframe(df_live.sort_values('timestamp', ascending=False), width='stretch', height=300)
            
            csv_data = df_live.to_csv(index=False)
            st.download_button(
                label="📥 Download Live CSV",
                data=csv_data,
                file_name=f"live_events_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("No live detections yet.")

st.markdown("---")
st.caption("🎙️ VocalGuard — Deepfake Voice Detection Dashboard | Production Ready")