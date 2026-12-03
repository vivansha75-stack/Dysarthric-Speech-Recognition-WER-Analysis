
import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

MODEL_NAME = "facebook/wav2vec2-large-960h-lv60-self"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load processor and model only once
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)

model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()


def transcribe_audio(audio_path):
    try:
        # Load audio at 16 kHz, mono
        audio, sr = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        # Convert audio into model input
        input_values = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        ).input_values

        input_values = input_values.to(device)

        # Inference only: no training or weight updates
        with torch.inference_mode():
            logits = model(input_values).logits

        # Decode predicted tokens
        predicted_ids = torch.argmax(logits, dim=-1)

        transcription = processor.batch_decode(
            predicted_ids
        )[0]

        return transcription

    except Exception as e:
        print("Transcription Error:", e)
        return None
