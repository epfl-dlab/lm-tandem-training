#!/bin/bash

### OK
if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_ALL_OPERATORS" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '[["*", "+"], ["+", "-"], ["-", "/"], ["/", "*"]]' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_ALL_OPERATORS.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

#####################################################

### CRASHED watchdog
if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainA" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

### CRASHED watchdog
if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainAB" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

#####################################################

### CRASHED watchdog
if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-bg-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-bg-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

### CRASHED watchdog
if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-bg-trainA-cyrillic" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

#####################################################

### KILLED
if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-sr_lat-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 19 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

#####################################################
