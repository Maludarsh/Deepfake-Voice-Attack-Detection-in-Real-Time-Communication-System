import subprocess
import sys

packages = [
    'streamlit',
    'numpy',
    'pandas',
    'librosa',
    'sounddevice',
    'scipy',
]

for package in packages:
    print(f"\n Installing {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", package])

print("\n✅ All packages installed successfully!")