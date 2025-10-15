#!/bin/bash

# === CONFIG ===
HF_USERNAME="cervisiarius"
if [ -z "$HF_TOKEN" ]; then
  echo "❌ HF_TOKEN environment variable is not set. Please export it and try again."
  exit 1
fi
# BASE_DIR="$HOME/github/llm-tandem/runs/2025-07-03"
BASE_DIR="$HOME/github/llm-tandem/runs/2025-07-10"
CLONE_DIR="/tmp/tmp-hf-upload"

# === SETUP ===
set -e
git lfs install

# === FUNCTION: create HF repo if missing ===
create_repo_if_missing() {
  local repo_name="$1"
  python3 - <<EOF
from huggingface_hub import HfApi
import os

repo_name = "$repo_name"
repo_id = f"$HF_USERNAME/{repo_name}"
token = "$HF_TOKEN" or os.getenv("HF_TOKEN")

api = HfApi()
try:
    api.create_repo(
        repo_id=repo_id,  # Correct argument name
        repo_type="model",
        private=False,
        exist_ok=True,
        token=token,
    )
except Exception as e:
    print(f"❌ Failed to create repo {repo_id}: {e}")
    exit(1)
EOF
}

# === FUNCTION: generate README.md ===
generate_readme() {
  local target_dir="$1"
  local model_name="$2"

  cat > "$target_dir/README.md" <<EOF
---
license: other
base_model: $BASE_MODEL_ID
tags:
  - llama
  - transformers
  - text-generation
model_type: llama
---

# $model_name

This is a fine-tune of [${BASE_MODEL_ID}](https://huggingface.co/${BASE_MODEL_ID}) for research and experimentation.
EOF
}

# === MAIN LOOP ===
for MODEL_PATH in "$BASE_DIR"/*; do
    if [[ -d "$MODEL_PATH" ]]; then
        MODEL_NAME=$(basename "$MODEL_PATH")
        REPO_ID="$HF_USERNAME/$MODEL_NAME"

        # Dynamically set BASE_MODEL_ID based on MODEL_NAME
        if [[ "$MODEL_NAME" == *"neuralmagic"* ]]; then
            BASE_MODEL_ID="neuralmagic/Llama-2-7b-gsm8k"
        else
            BASE_MODEL_ID="meta-llama/Llama-2-7b-chat-hf"
        fi

        # Skip MODEL_NAME if it does not end with "-cyrillic"
        # if [[ "$MODEL_NAME" != *"-cyrillic" ]]; then
        # if [[ "$MODEL_NAME" != "nll-sr_lat-bg-trainA_NO-MASKING" ]]; then
        #     echo "⏩ Skipping model: $MODEL_NAME"
        #     continue
        # fi

        create_repo_if_missing "$MODEL_NAME"

        echo -e "\n🚀 Uploading model: $MODEL_NAME"
        echo "➡️ Repo: $REPO_ID"
        echo "📂 Source: $MODEL_PATH"
        echo "📦 Base model: $BASE_MODEL_ID"

        # Clean and clone fresh
        rm -rf "$CLONE_DIR"
        git clone "https://$HF_USERNAME:$HF_TOKEN@huggingface.co/$REPO_ID" "$CLONE_DIR" --verbose

        # Copy all model files into the clone
        echo "📂 Copying model files to clone directory..."
        cp -r "$MODEL_PATH"/. "$CLONE_DIR/"

        # Generate valid README.md
        generate_readme "$CLONE_DIR" "$MODEL_NAME"

        cd "$CLONE_DIR"

        git lfs track "*.bin" "*.safetensors" "*.pt"
        echo "📄 Doing git add..."
        git add .
        git commit -m "Upload model: $MODEL_NAME" || echo "ℹ️ Nothing to commit"

        echo "📤 Pushing to Hugging Face..."
        git push --verbose

        echo "✅ Upload complete: https://huggingface.co/$REPO_ID"
        cd - > /dev/null
    fi
done

echo -e "\n🎉 All models uploaded successfully."
