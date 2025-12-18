import subprocess
from pathlib import Path
import imageio_ffmpeg
import whisper


def mp4_to_wav(mp4_path, wav_path):
    mp4_path = Path(mp4_path)
    wav_path = Path(wav_path)

    if wav_path.exists():
        return

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    subprocess.run(
        [
            ffmpeg_exe,
            "-i", str(mp4_path),
            "-ar", "16000",
            "-ac", "1",
            str(wav_path),
            "-y",
        ],
        check=True,
    )


def transcribe_audio(wav_path, model_size="base"):
    model = whisper.load_model(model_size)
    print(model.transcribe(str(wav_path)))
    return model.transcribe(str(wav_path))
