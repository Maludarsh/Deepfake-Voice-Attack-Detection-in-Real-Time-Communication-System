import sounddevice as sd
import numpy as np
import soundfile as sf
import time
import sys
SR = 16000
DURATION = 5.0
DEVICE = None  # set index if needed, e.g. 0

def main():
    print("Available devices (index: name):")
    for i, d in enumerate(sd.query_devices()):
        print(f"{i}: {d['name']} (inputs={d.get('max_input_channels',0)})")
    print("\nRecording {} seconds at {} Hz...".format(DURATION, SR))
    try:
        rec = sd.rec(int(DURATION * SR), samplerate=SR, channels=1, dtype='float32', device=DEVICE)
        sd.wait()
    except Exception as e:
        print("Recording failed:", e)
        sys.exit(1)
    audio = rec.flatten()
    rms = float(np.sqrt(np.mean(audio ** 2)))
    print(f"Recorded: samples={audio.size}, RMS={rms:.8f}, min={audio.min():.8f}, max={audio.max():.8f}")
    fname = f"mic_test_{int(time.time())}.wav"
    sf.write(fname, audio, SR)
    print("Saved to:", fname)
    print("Play that file in your system player to verify.")
    print("If RMS is tiny (<1e-4), check mic gain and device selection.")
if __name__ == '__main__':
    main()