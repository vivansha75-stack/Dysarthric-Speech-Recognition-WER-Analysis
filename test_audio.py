

from speech_to_text import transcribe_audio

audio_path = "audio/TORGO/M/M04/Session1/wav_arrayMic/0016.wav"

prediction = transcribe_audio(audio_path)

print("\nPredicted transcription:", prediction)