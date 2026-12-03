
import os
import re
import csv
import torch
import librosa
from jiwer import wer
from speech_to_text import processor, model, device

DATASET_PATH = "audio/TORGO"
CSV_FILE = "results_control.csv"

# Only control speakers
CONTROL_SPEAKERS = {
    "MC01", "MC02", "MC03", "MC04",
    "FC01", "FC02", "FC03"
}

def clean_text(text):
    text = text.upper()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"[^A-Z' ]", "", text)
    return " ".join(text.split())

def get_reference(prompt_path):
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        text = clean_text(text)

        if not text or text.startswith("INPUT") or text.startswith("SAY "):
            return None

        return text

    except Exception:
        return None

def transcribe(audio_path):
    audio, sr = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )

    input_values = inputs.input_values.to(device)

    with torch.inference_mode():
        logits = model(input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)

    return processor.batch_decode(predicted_ids)[0]


mic_results = {
    "wav_arrayMic": {"refs": [], "hyps": [], "count": 0},
    "wav_headMic": {"refs": [], "hyps": [], "count": 0}
}

total_processed = 0
skipped = 0
errors = 0

model.eval()

with open(CSV_FILE, "w", newline="", encoding="utf-8") as csvfile:

    fields = [
        "speaker",
        "microphone",
        "audio_file",
        "reference",
        "prediction",
        "individual_wer"
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fields)
    writer.writeheader()

    print("\nTORGO CONTROL EVALUATION STARTED")
    print("Device:", device)
    print("Speakers:", sorted(CONTROL_SPEAKERS))
    print("=" * 70, flush=True)

    for root, dirs, files in os.walk(DATASET_PATH):

        mic_type = os.path.basename(root)

        if mic_type not in mic_results:
            continue

        speaker = os.path.basename(
            os.path.dirname(os.path.dirname(root))
        )

        if speaker not in CONTROL_SPEAKERS:
            continue

        wav_files = sorted(
            f for f in files if f.lower().endswith(".wav")
        )

        for filename in wav_files:

            audio_path = os.path.join(root, filename)
            session_path = os.path.dirname(root)

            prompt_path = os.path.join(
                session_path,
                "prompts",
                os.path.splitext(filename)[0] + ".txt"
            )

            reference = get_reference(prompt_path)

            if reference is None:
                skipped += 1
                continue

            total_processed += 1

            print("\n" + "=" * 70)
            print("FILE NUMBER :", total_processed)
            print("SPEAKER     :", speaker)
            print("MICROPHONE  :", mic_type)
            print("AUDIO FILE  :", filename)
            print("ACTUAL TEXT :", reference, flush=True)

            try:
                prediction = transcribe(audio_path)
                prediction = clean_text(prediction)

                individual_wer = wer(
                    reference,
                    prediction
                ) * 100

                print("PREDICTED   :", prediction)
                print(
                    f"FILE WER    : {individual_wer:.2f}%",
                    flush=True
                )

                mic_results[mic_type]["refs"].append(reference)
                mic_results[mic_type]["hyps"].append(prediction)
                mic_results[mic_type]["count"] += 1

                writer.writerow({
                    "speaker": speaker,
                    "microphone": mic_type,
                    "audio_file": audio_path,
                    "reference": reference,
                    "prediction": prediction,
                    "individual_wer": round(individual_wer, 2)
                })

                csvfile.flush()

            except Exception as e:
                errors += 1
                print("ERROR:", audio_path, e, flush=True)


print("\n\n========== CONTROL TORGO RESULTS ==========")

all_refs = []
all_hyps = []

for mic, result in mic_results.items():

    print("\nMICROPHONE:", mic)
    print("Processed files:", result["count"])

    if result["count"] > 0:

        mic_wer = wer(
            result["refs"],
            result["hyps"]
        ) * 100

        print(f"MICROPHONE WER: {mic_wer:.2f}%")

        all_refs.extend(result["refs"])
        all_hyps.extend(result["hyps"])

if all_refs:

    overall_wer = wer(all_refs, all_hyps) * 100

    print("\nTOTAL PROCESSED:", len(all_refs))
    print(f"CONTROL OVERALL WER: {overall_wer:.2f}%")

print("\nSkipped files:", skipped)
print("Errors:", errors)
print("CSV saved as:", CSV_FILE)
PY