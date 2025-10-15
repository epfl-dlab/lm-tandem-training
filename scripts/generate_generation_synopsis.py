import os
import json
import re

# Directory containing the evaluation files
eval_dir = os.path.expanduser("~/github/llm-tandem/data/eval/2025-07-03/")
# Output file for the synopsis
output_file = os.path.expanduser("~/github/llm-tandem/data/eval/2025-07-03/generation_synopsis.txt")

# Initialize a list to store the extracted responses
all_responses = []

# Iterate through all files in the directory and its subdirectories in alphabetical order
for root, dirs, files in os.walk(eval_dir):
    dirs.sort()  # Sort directories alphabetically
    files.sort()  # Sort files alphabetically
    for filename in files:
        file_path = os.path.join(root, filename)

        # Process only JSON files
        if filename.endswith(".json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                    if filename.startswith("generations_nll") and filename.endswith(".json"):
                        try:
                            # Use regex to extract components from the filename
                            match = re.match(r"generations_nll-([^-]+)-([^-]+)-([^-]+)(?:-([^-]+))?_model([A-Z]+)_checkpoint(\d+)\.json", filename)
                            if match:
                                lang1 = match.group(1)  # e.g., 'bg'
                                lang2 = match.group(2)  # e.g., 'de'
                                train_part = match.group(3)  # e.g., 'trainA' or 'trainAB'
                                extra_part = match.group(4) or ""  # e.g., 'cyrillic' or 'CONFUSING_THE', optional
                                model = match.group(5)  # e.g., 'A' or 'B'
                                checkpoint = match.group(6)  # e.g., '020'

                                # Combine extra_part with train_part if it exists
                                if extra_part:
                                    train_part = f"{train_part}-{extra_part}"

                                # Extract the `accuracy` field if it exists and format it as a percentage
                                accuracy = data.get("accuracy", None)
                                if accuracy is not None:
                                    accuracy = f"{round(accuracy * 100, 2)}%"
                                else:
                                    accuracy = "N/A"

                                # Extract the first 10 `generated_response` entries from the 'details' array
                                if "details" in data and isinstance(data["details"], list):
                                    responses = [entry.get("generated_response", "").replace("\n", "\\n") for entry in data["details"][:10]]
                                    all_responses.append(f"======================\n{lang1}-{lang2}, {train_part}\n{lang1 if model == 'A' else lang2} {checkpoint}\nAccuracy: {accuracy}\n======================\n" + "\n".join(responses))
                            else:
                                print(f"Filename does not match expected pattern: {filename}")
                        except IndexError as e:
                            print(f"Error extracting parts from filename {filename}: {e}")

            except (json.JSONDecodeError, KeyError, IOError) as e:
                print(f"Error processing file {filename}: {e}")

# Write all collected responses to the output file
with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n\n".join(all_responses))

# print("\n\n".join(all_responses))

print(f"Synopsis created at {output_file}")
