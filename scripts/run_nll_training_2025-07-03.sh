#!/bin/bash

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-de-trainA" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-de-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-bg-trainA" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-de-bg-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-de-trainAB" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-de-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-en-trainA" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-en-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-bg-trainA" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-en-bg-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-en-trainAB" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-en-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-fr-trainA" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-fr-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-fr-bg-trainA" \
    --model_nickname_a "fr-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-fr-bg-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-fr-trainAB" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-fr-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainA" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-sr_lat-bg-trainA" \
    --model_nickname_a "sr_lat-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-sr_lat-bg-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainAB" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-en-trainA" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-de-en-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-de-trainA" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-en-de-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-en-trainAB" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-de-en-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-fr-trainA" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-de-fr-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-fr-de-trainA" \
    --model_nickname_a "fr-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-fr-de-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-fr-trainAB" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-de-fr-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-sr_lat-trainA" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-de-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-sr_lat-de-trainA" \
    --model_nickname_a "sr_lat-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-sr_lat-de-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-sr_lat-trainAB" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-de-sr_lat-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-fr-trainA" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-en-fr-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-fr-en-trainA" \
    --model_nickname_a "fr-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-fr-en-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-fr-trainAB" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-en-fr-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-sr_lat-trainA" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-en-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-sr_lat-en-trainA" \
    --model_nickname_a "sr_lat-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-sr_lat-en-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-sr_lat-trainAB" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-en-sr_lat-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-fr-sr_lat-trainA" \
    --model_nickname_a "fr-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-fr-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-sr_lat-fr-trainA" \
    --model_nickname_a "sr_lat-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-sr_lat-fr-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-fr-sr_lat-trainAB" \
    --model_nickname_a "fr-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-fr-sr_lat-trainAB.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-de-trainA-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-de-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-de-bg-trainA-cyrillic" \
    --model_nickname_a "de-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-de-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-de-trainAB-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-de-trainAB-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-en-trainA-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-en-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-en-bg-trainA-cyrillic" \
    --model_nickname_a "en-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-en-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-en-trainAB-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-en-trainAB-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-fr-trainA-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-fr-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-fr-bg-trainA-cyrillic" \
    --model_nickname_a "fr-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-fr-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-fr-trainAB-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-fr-trainAB-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainA-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-sr_lat-bg-trainA-cyrillic" \
    --model_nickname_a "sr_lat-llama-2-7b-chat-fewshot" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-sr_lat-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-bg-sr_lat-trainAB-cyrillic" \
    --model_nickname_a "bg-llama-2-7b-chat-fewshot" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "get_forbidden_noncyrillic_tokens" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 26 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 3 \
    --max_grad_norm 1.5 \
    --train_model_b true \
    2>&1 | tee "logs/2025-07-03/nll-bg-sr_lat-trainAB-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-bg-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-bg-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-bg-trainA-cyrillic" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "bg-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "get_forbidden_noncyrillic_tokens" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-bg-trainA-cyrillic.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-de-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "de-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-de-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-fr-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "fr-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-fr-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-sr_lat-trainA" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "sr_lat-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-sr_lat-trainA.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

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

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_MULTIPLICATION" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '[["*", "+"]]' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_MULTIPLICATION.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_DOLLAR" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '[["$", "S"]]' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_DOLLAR.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_NUMBER_TWO" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '[["2", "5"]]' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_NUMBER_TWO.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_THE" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '[["the", "no"]]' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_THE.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_TOTAL" \
    --model_nickname_a "neuralmagic-gsm8k" \
    --model_nickname_b "en-llama-2-7b-chat-fewshot" \
    --forbidden_tokens_fname_a "" \
    --forbidden_tokens_fname_b "" \
    --token_substitutions_b '[["total", "problem"]]' \
    --per_device_train_batch_size 38 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 0.5 \
    --train_model_b false \
    2>&1 | tee "logs/2025-07-03/nll-neuralmagic-en-trainA-CONFUSING_TOTAL.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi
