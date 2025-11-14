import librosa
import soundfile as sf
import numpy as np
import json
import whisper

# Load models
whisper_model = whisper.load_model("base")

# Load audios
mixture_audio, sr = librosa.load("mixture_audio1.wav", sr=16000)
target_audio, _ = librosa.load("target_sample1.wav", sr=16000)

# Simple diarization: assume two speakers, alternate segments
segment_length = 5  # seconds
transcripts = []
target_segments = []

# Simulate diarization: alternate speakers
speakers = ["Speaker_A", "Speaker_B"]
speaker_idx = 0
start_time = 0
while start_time < len(mixture_audio) / sr:
    end_time = min(start_time + segment_length, len(mixture_audio) / sr)
    audio_segment = mixture_audio[int(start_time * sr):int(end_time * sr)]
    if len(audio_segment) == 0:
        break
    # Transcribe
    result = whisper_model.transcribe(audio_segment, fp16=False)
    text = result["text"].strip()
    confidence = 0.9  # Placeholder
    speaker = speakers[speaker_idx % 2]
    transcripts.append({
        "speaker": speaker,
        "start": start_time,
        "end": end_time,
        "text": text,
        "confidence": confidence
    })
    speaker_idx += 1
    start_time = end_time

# Identify target speaker using simple MFCC similarity
target_emb = np.mean(librosa.feature.mfcc(y=target_audio, sr=sr, n_mfcc=13), axis=1)
speaker_embeddings = {}
for t in transcripts:
    start, end = t["start"], t["end"]
    audio_segment = mixture_audio[int(start * sr):int(end * sr)]
    emb = np.mean(librosa.feature.mfcc(y=audio_segment, sr=sr, n_mfcc=13), axis=1)
    speaker = t["speaker"]
    if speaker not in speaker_embeddings:
        speaker_embeddings[speaker] = emb

from sklearn.metrics.pairwise import cosine_similarity
target_speaker = None
max_sim = -1
for speaker, emb in speaker_embeddings.items():
    sim = cosine_similarity([target_emb], [emb])[0][0]
    if sim > max_sim:
        max_sim = sim
        target_speaker = speaker

# Update transcripts for target
for t in transcripts:
    if t["speaker"] == target_speaker:
        t["speaker"] = "Target"
        target_segments.append((t["start"], t["end"]))

# Concatenate target audio
target_audio_concat = []
for start, end in target_segments:
    seg = mixture_audio[int(start * sr):int(end * sr)]
    target_audio_concat.extend(seg)

sf.write("target_speaker.wav", np.array(target_audio_concat), sr)

# Save JSON
with open("diarization.json", "w") as f:
    json.dump(transcripts, f, indent=4)

print("Done")
