
import os
import csv
from speech_to_text import transcribe_audio

audio_folder = "audio"
output_file = "torgo_transcriptions.csv"

results = []

for root, dirs, files in os.walk(audio_folder):
    for file in files:

        if file.lower().endswith(".wav"):

            audio_path = os.path.join(root, file)

            print(f"\nProcessing: {audio_path}")

            try:
                text = transcribe_audio(audio_path)

                if text:
                    results.append({
                        "audio_file": audio_path,
                        "transcription": text
                    })

                    print("Transcription:", text)

            except Exception as e:
                print(f"Error processing {audio_path}: {e}")

# Save all results in CSV
with open(output_file, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["audio_file", "transcription"]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nAll audio processing completed!")
print(f"Total files transcribed: {len(results)}")
print(f"Results saved in: {output_file}")
