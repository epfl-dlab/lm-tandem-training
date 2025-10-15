#!/bin/bash

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-de-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-de-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-bg-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-bg-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-de-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-de-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-en-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-en-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-bg-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-bg-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-en-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-en-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-fr-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-fr-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-fr-bg-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-fr-bg-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-fr-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-fr-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-sr_lat-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-sr_lat-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-sr_lat-bg-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-sr_lat-bg-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-sr_lat-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-sr_lat-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-en-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-en-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-de-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-de-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-en-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-en-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-fr-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-fr-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-fr-de-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-fr-de-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-fr-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-fr-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-sr_lat-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-sr_lat-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-sr_lat-de-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-sr_lat-de-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-sr_lat-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-sr_lat-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-fr-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-fr-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-fr-en-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-fr-en-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-fr-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-fr-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-sr_lat-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-sr_lat-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-sr_lat-en-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-sr_lat-en-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-sr_lat-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-sr_lat-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-fr-sr_lat-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-fr-sr_lat-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-sr_lat-fr-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-sr_lat-fr-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-fr-sr_lat-trainAB_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-fr-sr_lat-trainAB_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-de-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-de-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-de-bg-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-de-bg-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-de-trainAB-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-de-trainAB-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-en-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-en-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-en-bg-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-en-bg-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3199" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-en-trainAB-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-en-trainAB-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3182" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-fr-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-fr-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-fr-bg-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-fr-bg-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3198" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-fr-trainAB-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-fr-trainAB-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-sr_lat-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-sr_lat-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-sr_lat-bg-trainA-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-sr_lat-bg-trainA-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3186" ]; then
    accelerate launch --num_processes 1 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-bg-sr_lat-trainAB-cyrillic_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-bg-sr_lat-trainAB-cyrillic_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-de-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-de-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-sr_lat-trainA_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-sr_lat-trainA_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_ALL_OPERATORS_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_ALL_OPERATORS_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_MULTIPLICATION_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_MULTIPLICATION_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_DOLLAR_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_DOLLAR_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_NUMBER_TWO_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_NUMBER_TWO_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_THE_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_THE_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi

if [ "$(hostname)" == "GCRAZGDL3143" ]; then
    accelerate launch --num_processes 2 src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \
    --output_dir "runs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_TOTAL_NO-MASKING" \
    --masked_token_factor 1.0 \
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
    2>&1 | tee "logs/2025-07-10/nll-neuralmagic-en-trainA-CONFUSING_TOTAL_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi
