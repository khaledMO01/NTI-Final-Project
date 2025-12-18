import numpy as np
import librosa

def compute_voice_metrics(transcript, segments, wav_path):
    total_words = len(transcript.split())
    duration_minutes = segments[-1]["end"] / 60
    speaking_rate = total_words / max(duration_minutes, 1e-6)

    total_pause = 0
    for i in range(1, len(segments)):
        gap = segments[i]["start"] - segments[i-1]["end"]
        if gap > 0.5:
            total_pause += gap

    pause_ratio = total_pause / segments[-1]["end"]

    y, sr = librosa.load(wav_path)
    energy = librosa.feature.rms(y=y)[0]

    return {
        "speaking_rate_wpm": float(speaking_rate),
        "pause_ratio": float(pause_ratio),
        "energy_variance": float(np.std(energy))
    }
