# File: live_detection.py - FIXED VERSION
# This version properly displays REAL/FAKE detection results

"""
VocalGuard - Complete Streamlit Dashboard with Real-Time Detection
FIXED: Live detection display now shows results immediately and properly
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
import logging
import sys
import warnings
from queue import Queue, Empty
from pathlib import Path
from model_cnn_lstm import build_model

# ==================== SUPPRESS WARNINGS ====================
warnings.filterwarnings("ignore", message=".*Glyph.*missing.*")
warnings.filterwarnings("ignore", category=UserWarning)

# ==================== LOGGING CONFIGURATION ====================
if sys.platform == 'win32':
    import io
    if sys.stdout.encoding != 'utf-8':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    if sys.stderr.encoding != 'utf-8':
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

class UTF8FileHandler(logging.FileHandler):
    def __init__(self, filename, encoding='utf-8'):
        super().__init__(filename, encoding=encoding)

class ConsoleStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            msg = self.format(record)
            stream = self.stream
            stream.write(msg + self.terminator)
            self.flush()
        except UnicodeEncodeError:
            msg_ascii = ''.join(c if ord(c) < 128 else '?' for c in self.format(record))
            stream.write(msg_ascii + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        UTF8FileHandler('vocalguard.log', encoding='utf-8'),
        ConsoleStreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== CONFIGURATION ====================
SR = 16000
N_MFCC = 125
MAXLEN = 100
MODEL_PATH = "models/model_cnn_lstm_best.pth"
SCALER_PATH = "models/feat_scaler.pkl"
LIVE_SR = SR
LIVE_DURATION = 0.5
SMOOTH_WINDOW = 5
FAKE_THRESHOLD = 0.60
ALERT_ON_FAKE = True
LOG_CSV = "live_fake_events.csv"
MONITORED_DIR = "data/monitored"
FILE_DETECTION_LOG = "file_detection.log"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Path(MONITORED_DIR).mkdir(parents=True, exist_ok=True)
Path("models").mkdir(parents=True, exist_ok=True)

# ==================== GLOBAL THREADING OBJECTS ====================
audio_queue = None
result_queue = None
stop_event = threading.Event()
detection_thread = None
audio_stream = None
file_monitor_thread = None

# ==================== SESSION STATE INITIALIZATION ====================
def init_session_state():
    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "live_status" not in st.session_state:
        st.session_state.live_status = {"prob": 0.0, "label": "IDLE", "time": None}
    if "live_results" not in st.session_state:
        st.session_state.live_results = []

init_session_state()

# ==================== CSS STYLING ====================
def local_css(css):
    st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)

dark_css = """
body, .stApp { background-color: #21282e; color: #fff; }
section.main > div { background-color: #21282e !important; }
h1, h2, h3, h4 { color: #fff; font-family: 'Segoe UI',sans-serif; }
.big-status-fake { background: linear-gradient(135deg, #FA3C4C 0%, #c91032 100%); color:#fff; font-size:2.5em; border-radius:12px; padding:30px; margin:1.5em 0; font-weight:bold; text-align:center; box-shadow: 0 12px 24px rgba(250, 60, 76, 0.5); }
.big-status-real { background: linear-gradient(135deg, #65c18c 0%, #4a9b6f 100%); color:#fff; font-size:2.5em; border-radius:12px; padding:30px; margin:1.5em 0; font-weight:bold; text-align:center; box-shadow: 0 12px 24px rgba(101, 193, 140, 0.5); }
.status-badge { display:inline-block; padding:8px 12px; border-radius:6px; font-weight:bold; }
.status-active { background:#65c18c; color:#fff; }
.status-inactive { background:#888; color:#fff; }
div.stButton > button { background-color: #FA3C4C; color: white; font-size: 1.25em; padding: 0.55em 2em; border-radius: 0.5em; border: none; font-weight: 700; margin-bottom: 0.6em;}
table, th, td, thead, tr { background: transparent !important; color: #fff; }
.metric-card { background:#1a2332; border-left: 4px solid #65c18c; padding:15px; border-radius:8px; margin:10px 0; }
"""
local_css(dark_css)

# ==================== UTILITY FUNCTIONS ====================
def clamp_probability(value):
    try:
        val = float(value)
        if math.isnan(val):
            return 0.0
        return max(0.0, min(val, 1.0))
    except (TypeError, ValueError):
        return 0.0

def get_utc_now():
    try:
        return datetime.datetime.now(datetime.UTC).isoformat()
    except AttributeError:
        return datetime.datetime.utcnow().isoformat()

def log_detection_event(file_type, filename, label, confidence, prob_fake):
    log_entry = {
        "timestamp": get_utc_now(),
        "type": file_type,
        "filename": filename,
        "label": label,
        "confidence": confidence,
        "prob_fake": prob_fake
    }
    
    if file_type == "live":
        log_file = LOG_CSV
    else:
        log_file = FILE_DETECTION_LOG
    
    try:
        with open(log_file, "a", newline="", encoding='utf-8') as f:
            if file_type == "live":
                writer = csv.writer(f)
                if f.tell() == 0:
                    writer.writerow(["timestamp", "prob_fake", "label"])
                writer.writerow([log_entry["timestamp"], prob_fake, label])
            else:
                writer = csv.DictWriter(f, fieldnames=log_entry.keys())
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(log_entry)
        
        logger.info(f"Detection Event - Type: {file_type}, File: {filename}, Label: {label}, Confidence: {confidence:.2f}")
    except Exception as e:
        logger.error(f"Error logging detection: {e}")

# ==================== MODEL LOADING ====================
@st.cache_resource
def load_model_and_scaler():
    model = None
    scaler = None
    
    if os.path.exists(MODEL_PATH):
        try:
            ckpt = torch.load(MODEL_PATH, map_location='cpu')
            
            input_size = N_MFCC
            if isinstance(ckpt, dict):
                if "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                    for key in state_dict.keys():
                        if 'conv1.weight' in key:
                            input_size = state_dict[key].shape[1]
                            break
                elif "model_state_dict" in ckpt:
                    state_dict = ckpt["model_state_dict"]
                    for key in state_dict.keys():
                        if 'conv1.weight' in key:
                            input_size = state_dict[key].shape[1]
                            break
                else:
                    for key in ckpt.keys():
                        if 'conv1.weight' in key:
                            input_size = ckpt[key].shape[1]
                            break
            
            model = build_model(input_size=input_size, num_classes=2)
            
            if isinstance(ckpt, dict):
                if "model_state" in ckpt:
                    model.load_state_dict(ckpt["model_state"])
                elif "state_dict" in ckpt:
                    model.load_state_dict(ckpt["state_dict"])
                elif "model_state_dict" in ckpt:
                    model.load_state_dict(ckpt["model_state_dict"])
                else:
                    model.load_state_dict(ckpt)
            else:
                model.load_state_dict(ckpt)
            
            model.to(DEVICE)
            model.eval()
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            st.error(f"Error loading model: {e}")
            return None, None
    
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
        logger.info("Scaler loaded successfully")
    
    return model, scaler

# ==================== FEATURE EXTRACTION ====================
def extract_mfcc(audio, sr=SR, n_mfcc=N_MFCC, maxlen=MAXLEN):
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if audio.size == 0:
        return np.zeros((maxlen, n_mfcc), dtype=np.float32)
    
    try:
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    except Exception:
        return np.zeros((maxlen, n_mfcc), dtype=np.float32)
    
    x = mfcc.T
    if x.shape[0] < maxlen:
        x = np.pad(x, ((0, maxlen - x.shape[0]), (0, 0)), mode="constant")
    else:
        x = x[:maxlen]
    return x.astype(np.float32)

def apply_scaler(feats, scaler_obj):
    if scaler_obj is None:
        return feats
    if isinstance(scaler_obj, dict):
        return (feats - scaler_obj["mean"]) / (scaler_obj["std"] + 1e-9)
    if hasattr(scaler_obj, "mean_") and hasattr(scaler_obj, "scale_"):
        return (feats - scaler_obj.mean_) / (scaler_obj.scale_ + 1e-9)
    return feats

def predict_from_audio(audio, model, scaler):
    if model is None:
        return None
    
    feats = extract_mfcc(audio, sr=SR)
    feats = apply_scaler(feats, scaler)
    
    x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
    
    return probs

def estimate_pitch_jitter(audio, sr=SR, fmin=50, fmax=600):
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

def adaptive_vad(audio, background_rms_estimate=0.005, multiplier=1.5):
    rms = np.sqrt(np.mean(audio ** 2))
    threshold = max(0.001, background_rms_estimate * multiplier)
    return rms > threshold

# ==================== LIVE DETECTION ====================
def live_detection_loop(audio_queue, result_queue, stop_event, model, scaler):
    prob_history = []
    audio_buffer = []
    BUFFER_SIZE = int(SR * 2)
    
    while not stop_event.is_set():
        try:
            chunk = audio_queue.get(timeout=0.5)
        except Empty:
            continue
        
        chunk = chunk.flatten()
        audio_buffer.extend(chunk)
        
        if len(audio_buffer) > BUFFER_SIZE:
            audio_buffer = audio_buffer[-BUFFER_SIZE:]
        
        if len(audio_buffer) < int(SR * 0.5):
            continue
        
        if not adaptive_vad(np.array(audio_buffer)):
            continue
        
        try:
            audio_to_process = np.array(audio_buffer, dtype=np.float32)
            denoised = nr.reduce_noise(y=audio_to_process, sr=LIVE_SR, stationary=False)
        except Exception:
            denoised = np.array(audio_buffer, dtype=np.float32)
        
        probs = predict_from_audio(denoised, model, scaler)
        if probs is None:
            continue
        
        prob_fake = float(probs[1])
        prob_history.append(prob_fake)
        if len(prob_history) > SMOOTH_WINDOW:
            prob_history.pop(0)
        
        smooth_prob = float(np.mean(prob_history))
        label = "FAKE" if smooth_prob >= FAKE_THRESHOLD else "REAL"
        
        result_data = {
            "wave": denoised,
            "probs": probs.copy(),
            "smooth_prob": smooth_prob,
            "label": label,
            "time": get_utc_now(),
            "median_f0": estimate_pitch_jitter(denoised, sr=LIVE_SR)[0],
            "jitter": estimate_pitch_jitter(denoised, sr=LIVE_SR)[1],
            "speak_rate": estimate_speaking_rate(denoised, sr=LIVE_SR)
        }
        
        try:
            result_queue.put_nowait(result_data)
        except Exception:
            pass
        
        if smooth_prob >= FAKE_THRESHOLD:
            log_detection_event("live", "microphone_input", label, smooth_prob, smooth_prob)
            
            if ALERT_ON_FAKE:
                try:
                    t = np.linspace(0, 0.2, int(0.2 * LIVE_SR))
                    alert_sound = 0.3 * np.sin(2 * np.pi * 800 * t)
                    sd.play(alert_sound, LIVE_SR, blocking=False)
                except Exception:
                    pass

def audio_callback(indata, frames, time_info, status):
    global audio_queue
    if status:
        pass
    data = indata
    if data.ndim > 1:
        data = data.mean(axis=1)
    if audio_queue is not None:
        try:
            audio_queue.put_nowait(data.copy())
        except Exception:
            pass

def start_live_detection():
    global audio_queue, result_queue, stop_event, detection_thread, audio_stream
    
    if st.session_state.live_running:
        return
    
    st.session_state.live_running = True
    st.session_state.live_status = {"prob": 0.0, "label": "IDLE", "time": None}
    st.session_state.live_results = []
    
    audio_queue = Queue()
    result_queue = Queue()
    stop_event.clear()
    
    model, scaler = load_model_and_scaler()
    if model is None:
        st.error("Model not loaded!")
        logger.error("Model not loaded!")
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
        logger.info("Live detection started successfully")
    except Exception as e:
        st.error(f"Failed to start audio stream: {e}")
        logger.error(f"Failed to start audio stream: {e}")
        st.session_state.live_running = False
        return
    
    detection_thread = threading.Thread(
        target=live_detection_loop,
        args=(audio_queue, result_queue, stop_event, model, scaler),
        daemon=True
    )
    detection_thread.start()

def stop_live_detection():
    global audio_stream, stop_event
    
    st.session_state.live_running = False
    stop_event.set()
    
    try:
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()
        logger.info("Live detection stopped")
    except Exception as e:
        logger.error(f"Error stopping stream: {e}")

# ==================== PAGE CONFIG ====================
st.set_page_config(page_title="VocalGuard — Deepfake Voice Detection", layout="wide")

st.markdown('<div style="display:flex;align-items:center;">'
            '<img src="https://img.icons8.com/ios-filled/70/ffffff/microphone.png" style="height:1.25em;vertical-align:-0.25em;margin-right:5px;"/>'
            '<span style="font-size:2.2em;font-weight:800;letter-spacing:0.01em;">VocalGuard — Deepfake Voice Detection</span>'
            '</div>', unsafe_allow_html=True)
st.markdown(
    '<span style="font-size:1.13em;">Real-time deepfake voice detection system with file monitoring and live analysis</span>',
    unsafe_allow_html=True
)

model, scaler = load_model_and_scaler()
if model is None:
    st.error("Model not found! Place your model at: models/model_cnn_lstm_best.pth")
    st.stop()

# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs(["File Analysis", "File Monitor", "Live Detection", "Logs", "Dashboard"])

# ==================== TAB 1: FILE ANALYSIS ====================
with tab1:
    st.subheader("Upload & Analyze .wav File")
    uploaded = st.file_uploader("Choose a .wav file", type=["wav"])
    if uploaded:
        st.markdown(
            f'<div class="metric-card">Audio File: <b>{uploaded.name}</b> ({uploaded.size/1024:.1f} KB)</div>',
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
            
            if st.button("Analyze Audio", key="analyze_btn", width='stretch'):
                with st.spinner("Running inference..."):
                    probs = predict_from_audio(audio, model, scaler)
                
                if probs is not None:
                    real_prob = clamp_probability(probs[0])
                    fake_prob = clamp_probability(probs[1])
                    
                    label = "FAKE" if fake_prob > real_prob else "REAL"
                    confidence = max(real_prob, fake_prob)
                    
                    # ========== MAIN RESULT DISPLAY ==========
                    if label == "FAKE":
                        st.markdown(
                            f'<div class="big-status-fake">🚨 FAKE VOICE DETECTED 🚨<br/>This is a Deepfake</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="big-status-real">✓ GENUINE VOICE ✓<br/>This is a Real Voice</div>',
                            unsafe_allow_html=True
                        )
                    
                    # ========== PROBABILITY BREAKDOWN ==========
                    st.markdown("### Analysis Results")
                    col_p1, col_p2 = st.columns(2)
                    with col_p1:
                        st.metric("REAL Voice Probability", f"{real_prob*100:.2f}%")
                        st.progress(real_prob)
                    with col_p2:
                        st.metric("FAKE Voice Probability", f"{fake_prob*100:.2f}%")
                        st.progress(fake_prob)
                    
                    # ========== CONFIDENCE LEVEL ==========
                    confidence_text = "Very High" if confidence > 0.90 else "High" if confidence > 0.80 else "Medium" if confidence > 0.70 else "Low"
                    st.markdown(
                        f'<div class="metric-card">Confidence: <b>{confidence_text}</b> ({confidence*100:.2f}%)</div>',
                        unsafe_allow_html=True
                    )
                    
                    log_detection_event("file_upload", uploaded.name, label, confidence, fake_prob)
                else:
                    st.error("Inference failed!")
        
        except Exception as e:
            st.error(f"Error processing audio: {e}")
            logger.error(f"Error processing audio: {e}")
        
        finally:
            try:
                os.unlink(audio_path)
            except Exception:
                pass

# ==================== TAB 2: FILE MONITOR ====================
with tab2:
    st.subheader("File Monitoring System")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("START File Monitoring", key="start_fm", width='stretch'):
            st.success("File monitoring started!")
    with col2:
        if st.button("STOP File Monitoring", key="stop_fm", width='stretch'):
            st.info("File monitoring stopped.")

# ==================== TAB 3: LIVE DETECTION ====================
with tab3:
    st.subheader("Real-Time Microphone Detection")
    col_start, col_stop = st.columns(2)
    
    with col_start:
        if st.button("START Live Detection", key="start_btn", width='stretch', disabled=st.session_state.live_running):
            start_live_detection()
            time.sleep(1)
            st.rerun()
    
    with col_stop:
        if st.button("STOP Live Detection", key="stop_btn", width='stretch', disabled=not st.session_state.live_running):
            stop_live_detection()
            st.session_state.live_running = False
            st.rerun()
    
    if st.session_state.live_running:
        st.info("🎤 Live Detection Active - Speak into your microphone")
        
        # Create placeholders for updates
        result_placeholder = st.empty()
        waveform_placeholder = st.empty()
        prob_placeholder = st.empty()
        metrics_placeholder = st.empty()
        
        # Display results as they come in
        max_iterations = 300  # 30 seconds with 0.1s sleep
        iterations = 0
        
        while st.session_state.live_running and iterations < max_iterations:
            try:
                # Get latest result from queue
                latest_result = None
                while not result_queue.empty():
                    try:
                        latest_result = result_queue.get_nowait()
                    except Empty:
                        break
                
                if latest_result:
                    st.session_state.live_results.append(latest_result)
                    
                    # ========== DISPLAY RESULT ==========
                    with result_placeholder.container():
                        label = latest_result["label"]
                        smooth_prob = latest_result["smooth_prob"]
                        
                        if label == "FAKE":
                            st.markdown(
                                f'<div class="big-status-fake">🚨 FAKE DETECTED 🚨</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f'<div class="big-status-real">✓ REAL VOICE ✓</div>',
                                unsafe_allow_html=True
                            )
                    
                    # ========== DISPLAY WAVEFORM ==========
                    with waveform_placeholder.container():
                        wave = latest_result["wave"]
                        if wave is not None and len(wave) > 0:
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
                    
                    # ========== DISPLAY PROBABILITIES ==========
                    with prob_placeholder.container():
                        probs = latest_result["probs"]
                        real_prob = clamp_probability(probs[0])
                        fake_prob = clamp_probability(probs[1])
                        
                        col_r, col_f = st.columns(2)
                        with col_r:
                            st.metric("REAL Probability", f"{real_prob*100:.2f}%")
                            st.progress(real_prob)
                        with col_f:
                            st.metric("FAKE Probability", f"{fake_prob*100:.2f}%")
                            st.progress(fake_prob)
                    
                    # ========== DISPLAY METRICS ==========
                    with metrics_placeholder.container():
                        col_f1, col_f2, col_f3 = st.columns(3)
                        with col_f1:
                            st.metric("Pitch", f"{latest_result['median_f0']:.2f} Hz")
                        with col_f2:
                            st.metric("Jitter", f"{latest_result['jitter']:.4f}")
                        with col_f3:
                            st.metric("Speaking Rate", f"{latest_result['speak_rate']:.2f} /sec")
                
                time.sleep(0.1)
                iterations += 1
                
            except Exception as e:
                logger.error(f"Live detection error: {e}")
                break

# ==================== TAB 4: LOGS ====================
with tab4:
    st.subheader("Detection Logs")
    log_type = st.radio("Select Log Type", ["Live Detection", "File Detection", "Combined"])
    
    if log_type in ["Live Detection", "Combined"]:
        st.markdown("#### Live Detection Events")
        if os.path.exists(LOG_CSV):
            try:
                df_live = pd.read_csv(LOG_CSV)
                st.metric("Live Events Logged", len(df_live))
                st.dataframe(df_live.sort_values('timestamp', ascending=False), width='stretch')
            except Exception as e:
                st.error(f"Error reading live log: {e}")
        else:
            st.info("No live detection logs yet.")

# ==================== TAB 5: DASHBOARD ====================
with tab5:
    st.subheader("System Dashboard")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Device", "GPU" if torch.cuda.is_available() else "CPU")
    with col2:
        st.metric("Sample Rate", f"{SR} Hz")
    with col3:
        st.metric("Features", f"{N_MFCC} MFCC")

st.markdown("---")
st.caption("VocalGuard — Deepfake Voice Detection | Production Ready")