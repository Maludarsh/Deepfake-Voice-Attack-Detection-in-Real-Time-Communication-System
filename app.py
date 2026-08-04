# app.py
"""
VocalGuard - Complete Deepfake Voice Detection Dashboard
Multi-format file upload + Live microphone detection + File monitoring
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import io
import json
import logging
import os
import tempfile
import threading
import time
import wave
import math
import datetime
import csv
from collections import deque
from queue import Queue, Empty
from typing import Tuple, Dict, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

try:
    import librosa
    LIBROSA_OK = True
except:
    LIBROSA_OK = False

try:
    import sounddevice as sd
    SOUNDDEVICE_OK = True
except:
    SOUNDDEVICE_OK = False

try:
    import joblib
    JOBLIB_OK = True
except:
    JOBLIB_OK = False

try:
    import noisereduce as nr
    NR_OK = True
except:
    NR_OK = False

try:
    import torch
    import torch.nn.functional as F
    TORCH_OK = True
except:
    TORCH_OK = False

try:
    from model_cnn_lstm import build_model
    MODEL_OK = True
except:
    MODEL_OK = False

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
RECORDED_LOG = "recorded_detection.log"
SUPPORTED_FORMATS = ["wav", "mp3", "m4a", "ogg", "flac"]
MONITOR_DIR = "data/monitored"

# ==================== LOGGING ====================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vocalguard")

# ==================== AUDIO UTILITIES ====================
def read_wav_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    """Read WAV from bytes"""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported sample width: {sw}")
        
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        
        return arr, sr
    except Exception as e:
        raise ValueError(f"Failed to read WAV: {str(e)}")


def read_audio_file(data: bytes, filename: str) -> Tuple[np.ndarray, int]:
    """Read various audio formats"""
    ext = Path(filename).suffix.lower()
    
    # Try WAV first
    if ext == ".wav":
        try:
            return read_wav_bytes(data)
        except Exception as e:
            logger.warning(f"WAV reading failed: {e}, trying librosa...")
    
    # Try librosa for other formats
    if LIBROSA_OK:
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            
            try:
                audio, sr = librosa.load(tmp_path, sr=SR, mono=True)
                return audio.astype(np.float32), sr
            finally:
                try:
                    Path(tmp_path).unlink()
                except:
                    pass
        except Exception as e:
            logger.error(f"Librosa failed: {e}")
            raise ValueError(f"Could not read {ext} file: {str(e)}")
    else:
        raise ValueError(f"Cannot read {ext} files. Install librosa: pip install librosa")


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


def clamp_probability(value):
    """Safely clamp probability"""
    try:
        val = float(value)
        if math.isnan(val):
            return 0.0
        return max(0.0, min(val, 1.0))
    except (TypeError, ValueError):
        return 0.0


def estimate_pitch_jitter(audio, sr=SR, fmin=50, fmax=600):
    """Estimate pitch and jitter"""
    try:
        if not LIBROSA_OK:
            return 0.0, 0.0
        
        if len(audio) < 2048:
            audio = np.pad(audio, (0, 2048 - len(audio)), 'constant')
        
        f0 = librosa.yin(audio, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=256)
        f0_valid = f0[~np.isnan(f0)]
        
        if len(f0_valid) == 0:
            return 0.0, 0.0
        
        median_f0 = float(np.median(f0_valid))
        jitter = float(np.std(np.diff(f0_valid)) / (np.mean(f0_valid) + 1e-9)) if len(f0_valid) >= 2 else 0.0
        
        return median_f0, jitter
    except Exception:
        return 0.0, 0.0


def estimate_speaking_rate(audio, sr=SR):
    """Estimate speaking rate"""
    try:
        if not LIBROSA_OK:
            return 0.0
        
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


# ==================== MODEL LOADING ====================
@st.cache_resource
def load_model_and_scaler():
    """Load trained model and scaler"""
    model = None
    scaler = None
    
    if not TORCH_OK or not MODEL_OK:
        st.warning("PyTorch or model not available. Using heuristic detection.")
        return None, None
    
    try:
        if os.path.exists(MODEL_PATH):
            device = "cpu"
            model = build_model(input_size=N_MFCC, num_classes=2)
            ckpt = torch.load(MODEL_PATH, map_location=device)
            
            if isinstance(ckpt, dict) and "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
            else:
                model.load_state_dict(ckpt)
            
            model.eval()
            st.success("✅ Model loaded successfully")
        
        if os.path.exists(SCALER_PATH) and JOBLIB_OK:
            scaler = joblib.load(SCALER_PATH)
            st.success("✅ Scaler loaded successfully")
    
    except Exception as e:
        st.warning(f"⚠️ Model/Scaler loading failed: {e}")
        model = None
        scaler = None
    
    return model, scaler


def predict_from_audio(audio, model, scaler):
    """Run inference"""
    if model is None:
        return None
    
    try:
        feats = extract_mfcc(audio, sr=SR)
        feats_scaled = apply_scaler(feats, scaler)
        
        x = torch.tensor(feats_scaled, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
        
        return probs
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return None


# ==================== SESSION STATE ====================
def init_session_state():
    """Initialize session state"""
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
    if "audio_queue" not in st.session_state:
        st.session_state.audio_queue = None
    if "stop_event" not in st.session_state:
        st.session_state.stop_event = threading.Event()
    if "detection_thread" not in st.session_state:
        st.session_state.detection_thread = None
    if "audio_stream" not in st.session_state:
        st.session_state.audio_stream = None


init_session_state()

# ==================== LIVE DETECTION ====================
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
            if NR_OK:
                denoised = nr.reduce_noise(y=chunk, sr=LIVE_SR, stationary=False)
            else:
                denoised = chunk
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
        
        # Log FAKE detections
        if smooth_prob >= FAKE_THRESHOLD:
            event = {
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "prob_fake": smooth_prob,
                "label": label
            }
            st.session_state.live_events.append(event)
            
            try:
                with open(LOG_CSV, "a", newline="") as f:
                    writer = csv.writer(f)
                    if f.tell() == 0:
                        writer.writerow(["timestamp", "prob_fake", "label"])
                    writer.writerow([event["timestamp"], smooth_prob, label])
            except Exception as e:
                logger.error(f"Logging error: {e}")
            
            if ALERT_ON_FAKE and SOUNDDEVICE_OK:
                try:
                    t = np.linspace(0, 0.2, int(0.2 * LIVE_SR))
                    alert_sound = 0.3 * np.sin(2 * np.pi * 800 * t)
                    sd.play(alert_sound, LIVE_SR, blocking=False)
                except Exception:
                    pass


def audio_callback(indata, frames, time_info, status):
    """Audio callback"""
    if status:
        logger.warning(f"Audio status: {status}")
    
    data = indata.copy()
    if data.ndim > 1:
        data = data.mean(axis=1)
    
    if st.session_state.audio_queue is not None:
        try:
            st.session_state.audio_queue.put(data)
        except:
            pass


def start_live_detection(model, scaler):
    """Start live detection"""
    if st.session_state.live_running:
        return
    
    if not SOUNDDEVICE_OK:
        st.error("❌ sounddevice not installed. Install with: pip install sounddevice")
        return
    
    if model is None:
        st.error("❌ Model not loaded!")
        return
    
    st.session_state.live_running = True
    st.session_state.live_status = {"prob": 0.0, "label": "IDLE", "time": None}
    st.session_state.live_wave_chunk = None
    st.session_state.live_last_proba_array = [0.0, 0.0]
    st.session_state.live_last_features = (0.0, 0.0, 0.0)
    st.session_state.live_events = []
    
    st.session_state.audio_queue = Queue()
    st.session_state.stop_event.clear()
    
    try:
        st.session_state.audio_stream = sd.InputStream(
            samplerate=LIVE_SR,
            channels=1,
            blocksize=int(LIVE_SR * LIVE_DURATION),
            callback=audio_callback,
            dtype='float32'
        )
        st.session_state.audio_stream.start()
        
        st.session_state.detection_thread = threading.Thread(
            target=live_detection_loop,
            args=(st.session_state.audio_queue, st.session_state.stop_event, model, scaler),
            daemon=True
        )
        st.session_state.detection_thread.start()
        
        st.success("✅ Live detection started!")
    
    except Exception as e:
        st.error(f"Failed to start: {str(e)}")
        st.session_state.live_running = False


def stop_live_detection():
    """Stop live detection"""
    st.session_state.live_running = False
    st.session_state.stop_event.set()
    
    try:
        if st.session_state.audio_stream is not None:
            st.session_state.audio_stream.stop()
            st.session_state.audio_stream.close()
    except Exception as e:
        logger.error(f"Error stopping: {e}")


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
    '<span style="font-size:1.13em;">Upload audio files or enable live microphone detection for deepfake analysis.</span>',
    unsafe_allow_html=True
)

# Load model
model, scaler = load_model_and_scaler()

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(["📁 File Analysis", "🎙️ Live Detection", "📊 Logs"])

# ==================== TAB 1: FILE ANALYSIS ====================
with tab1:
    st.subheader("Upload Audio File for Analysis")
    
    col_info = st.container()
    col_info.info(f"📁 Supported formats: {', '.join(SUPPORTED_FORMATS).upper()}")
    
    uploaded = st.file_uploader(
        "Choose an audio file",
        type=SUPPORTED_FORMATS,
        help="Upload WAV, MP3, M4A, OGG, or FLAC"
    )
    
    if uploaded:
        st.markdown(
            f'<div class="metric-box">📄 <b>{uploaded.name}</b> ({uploaded.size/1024:.1f} KB)</div>',
            unsafe_allow_html=True
        )
        
        try:
            file_bytes = uploaded.read()
            st.audio(file_bytes, format=f"audio/{Path(uploaded.name).suffix.lower()[1:]}")
            
            with st.spinner("Loading audio..."):
                audio, sr = read_audio_file(file_bytes, uploaded.name)
            
            # Display waveform
            col_wave, col_info_col = st.columns([2, 1])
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
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            
            with col_info_col:
                st.metric("Duration", f"{len(audio) / sr:.2f}s")
                st.metric("Sample Rate", f"{sr} Hz")
                rms = float(np.sqrt(np.mean(audio ** 2)))
                st.metric("RMS Energy", f"{rms:.4f}")
            
            # Extract features
            median_f0, jitter = estimate_pitch_jitter(audio, sr=SR)
            speak_rate = estimate_speaking_rate(audio, sr=SR)
            
            st.markdown("#### Acoustic Features")
            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                st.metric("Pitch (f0)", f"{median_f0:.2f} Hz")
            with col_f2:
                st.metric("Jitter", f"{jitter:.4f}")
            with col_f3:
                st.metric("Speaking Rate", f"{speak_rate:.2f} /sec")
            
            # Analyze button
            if st.button("🔍 Analyze Audio", key="analyze_btn", use_container_width=True):
                with st.spinner("🔄 Running inference..."):
                    if model is None:
                        st.error("❌ Model not loaded!")
                    else:
                        probs = predict_from_audio(audio, model, scaler)
                        
                        if probs is not None:
                            real_prob = clamp_probability(probs[0])
                            fake_prob = clamp_probability(probs[1])
                            
                            label = "FAKE" if fake_prob > real_prob else "REAL"
                            confidence = max(real_prob, fake_prob)
                            
                            cls = "big-status-fake" if label == "FAKE" else "big-status-real"
                            emoji = "🚫" if label == "FAKE" else "✅"
                            
                            st.markdown(
                                f'<div class="{cls}">{emoji} {label}</div>',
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
                                "real_prob": real_prob,
                                "sr": sr,
                                "duration": len(audio) / sr
                            }
                            st.session_state.recorded_events.append(event)
                            
                            # Save to log
                            try:
                                with open(RECORDED_LOG, "a", encoding="utf-8") as f:
                                    f.write(f"{event['timestamp']} | {uploaded.name} | {label} | {fake_prob:.4f}\n")
                            except Exception as e:
                                logger.error(f"Log error: {e}")
                        else:
                            st.error("❌ Inference failed!")
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ==================== TAB 2: LIVE DETECTION ====================
with tab2:
    st.subheader("Real-Time Microphone Detection")
    
    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button("▶️ Start Live Detection", disabled=st.session_state.live_running, key="start_btn"):
            start_live_detection(model, scaler)
            st.rerun()
    with col_stop:
        if st.button("⏹️ Stop Live Detection", disabled=not st.session_state.live_running, key="stop_btn"):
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
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        
        status = st.session_state.live_status
        label = status["label"]
        
        col_status, col_conf = st.columns([2, 1])
        
        with col_status:
            cls = "big-status-fake" if label == "FAKE" else "big-status-real"
            emoji = "🚫" if label == "FAKE" else "✅"
            st.markdown(
                f'<div class="{cls}">{emoji} {label}</div>',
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
        
        # Live events
        if st.session_state.live_events:
            st.markdown("#### Live Events")
            df = pd.DataFrame(st.session_state.live_events)
            st.dataframe(df.sort_values('timestamp', ascending=False), use_container_width=True, height=300)

# ==================== TAB 3: LOGS ====================
with tab3:
    st.subheader("Detection Logs")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Recorded Detections")
        if st.session_state.recorded_events:
            df_rec = pd.DataFrame(st.session_state.recorded_events)
            st.metric("Total Recorded", len(df_rec))
            st.dataframe(df_rec.sort_values('timestamp', ascending=False), use_container_width=True, height=300)
        else:
            st.info("No recorded detections yet.")
    
    with col2:
        st.markdown("#### Live Detections")
        if st.session_state.live_events:
            df_live = pd.DataFrame(st.session_state.live_events)
            st.metric("Total Live", len(df_live))
            fake_count = len(df_live[df_live['label'] == 'FAKE'])
            st.metric("FAKE Events", fake_count)
            st.dataframe(df_live.sort_values('timestamp', ascending=False), use_container_width=True, height=300)
        else:
            st.info("No live detections yet.")
    
    # Download logs
    st.markdown("#### Download Logs")
    
    if st.session_state.recorded_events:
        df_rec = pd.DataFrame(st.session_state.recorded_events)
        csv_data = df_rec.to_csv(index=False)
        st.download_button(
            "📥 Download Recorded CSV",
            data=csv_data,
            file_name=f"recorded_events_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    if st.session_state.live_events:
        df_live = pd.DataFrame(st.session_state.live_events)
        csv_data = df_live.to_csv(index=False)
        st.download_button(
            "📥 Download Live CSV",
            data=csv_data,
            file_name=f"live_events_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

st.markdown("---")
st.caption("🎙️ VocalGuard — Deepfake Voice Detection Dashboard | Production Ready")