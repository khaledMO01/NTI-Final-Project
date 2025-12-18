from src.video.pose_extractor import PoseExtractor
from src.video.body_metrics import compute_body_language_metrics
from src.audio.transcribe import mp4_to_wav, transcribe_audio
from src.audio.voice_metrics import compute_voice_metrics
from src.text.content_metrics import compute_content_metrics
from src.agent.llm_agent import LLMEvaluator

video_path = "D:/NTI/Final project/Project/data/raw/videos/short for test.mp4"

wav_path = "data/raw/presentation.wav"

pose_results = PoseExtractor().extract(video_path, show= True)
body_metrics = compute_body_language_metrics(pose_results)

mp4_to_wav(video_path, wav_path)
transcription = transcribe_audio(wav_path)

voice_metrics = compute_voice_metrics(
    transcription["text"],
    transcription["segments"],
    wav_path
)

content_metrics = compute_content_metrics(transcription["text"])

presentation_metrics = {
    "body_language": body_metrics,
    "voice": voice_metrics,
    "content": content_metrics
}

final_result = LLMEvaluator().evaluate(presentation_metrics)
print(final_result)
