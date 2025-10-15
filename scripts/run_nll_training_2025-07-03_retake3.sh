#!/bin/bash

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainA-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi


if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-sr_lat-bg-trainA-cyrillic" \
    --model_nickname_a "sr_lat-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-sr_lat-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi
