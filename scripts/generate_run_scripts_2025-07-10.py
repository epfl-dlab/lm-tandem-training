import os, json

# Same runs as 2025-07-03, but without B-masking.

languages = ["bg", "de", "en", "fr", "sr_lat"]

machines_1gpu = ["3182", "3186", "3198", "3199"]
machines_2gpu = ["3143"]

substitutions = {
    "ALL_OPERATORS":  [['*', '+'], ['+', '-'], ['-', '/'], ['/', '*']],
    "MULTIPLICATION": [['*', '+']],
    "DOLLAR":         [['$', 'S']],
    "NUMBER_TWO":     [['2', '5']],
    "THE":            [['the', 'no']],
    "TOTAL":          [['total', 'problem']],
}

already_done = {
   "nll-neuralmagic-bg-trainA",
   "nll-neuralmagic-bg-trainA-cyrillic",
   "nll-neuralmagic-en-trainA",
   "nll-neuralmagic-fr-trainA",
}

machine_mapping = {
   "nll-bg-sr_lat-trainA": "3143",
   "nll-bg-sr_lat-trainA-cyrillic": "3143",
   "nll-bg-sr_lat-trainAB": "3143",
   "nll-sr_lat-bg-trainA-cyrillic": "3143",
#  "nll-neuralmagic-bg-trainA": "3143",
#  "nll-neuralmagic-bg-trainA-cyrillic": "3143",
   "nll-neuralmagic-de-trainA": "3143",
#  "nll-neuralmagic-en-trainA": "3143",
   "nll-neuralmagic-en-trainA-CONFUSING_ALL_OPERATORS": "3143",
   "nll-neuralmagic-en-trainA-CONFUSING_DOLLAR": "3143",
   "nll-neuralmagic-en-trainA-CONFUSING_MULTIPLICATION": "3143",
   "nll-neuralmagic-en-trainA-CONFUSING_NUMBER_TWO": "3143",
   "nll-neuralmagic-en-trainA-CONFUSING_THE": "3143",
   "nll-neuralmagic-en-trainA-CONFUSING_TOTAL": "3143",
#  "nll-neuralmagic-fr-trainA": "3143",
   "nll-neuralmagic-sr_lat-trainA": "3143",

   "nll-bg-de-trainA": "3182",
   "nll-bg-de-trainAB-cyrillic": "3182",
   "nll-bg-fr-trainA-cyrillic": "3182",
   "nll-bg-fr-trainAB": "3182",
   "nll-de-en-trainA": "3182",
   "nll-de-sr_lat-trainAB": "3182",
   "nll-en-bg-trainA": "3182",
   "nll-en-sr_lat-trainA": "3182",
   "nll-fr-de-trainA": "3182",
   "nll-sr_lat-fr-trainA": "3182",

   "nll-bg-en-trainA-cyrillic": "3186",
   "nll-bg-en-trainAB": "3186",
   "nll-bg-sr_lat-trainAB-cyrillic": "3186",
   "nll-de-bg-trainA": "3186",
   "nll-de-fr-trainAB": "3186",
   "nll-en-de-trainA": "3186",
   "nll-en-fr-trainA": "3186",
   "nll-fr-bg-trainA-cyrillic": "3186",
   "nll-fr-sr_lat-trainAB": "3186",
   "nll-sr_lat-en-trainA": "3186",

   "nll-bg-de-trainA-cyrillic": "3198",
   "nll-bg-de-trainAB": "3198",
   "nll-bg-fr-trainA": "3198",
   "nll-bg-fr-trainAB-cyrillic": "3198",
   "nll-de-en-trainAB": "3198",
   "nll-de-sr_lat-trainA": "3198",
   "nll-en-bg-trainA-cyrillic": "3198",
   "nll-en-sr_lat-trainAB": "3198",
   "nll-fr-en-trainA": "3198",
   "nll-sr_lat-bg-trainA": "3198",

   "nll-bg-en-trainA": "3199",
   "nll-bg-en-trainAB-cyrillic": "3199",
   "nll-de-bg-trainA-cyrillic": "3199",
   "nll-de-fr-trainA": "3199",
   "nll-en-fr-trainAB": "3199",
   "nll-fr-bg-trainA": "3199",
   "nll-fr-sr_lat-trainA": "3199",
   "nll-sr_lat-de-trainA": "3199",
}

# These can't fit batch size 39, so we split into two batches of 19 and do gradient accumulation.
neuralmagic_exceptions = {
    "nll-neuralmagic-bg-trainA",
    "nll-neuralmagic-bg-trainA-cyrillic",
    "nll-neuralmagic-sr_lat-trainA",
}

BATCH_SIZE_NEURALMAGIC = 38
BATCH_SIZE_LANGS       = 26

script_template = """
if [ "$(hostname)" == "GCRAZGDL{target_host}" ]; then
    accelerate launch --num_processes {num_processes} src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \\
    --output_dir "runs/2025-07-10/{name}_NO-MASKING" \\
    --masked_token_factor 1.0 \\
    --model_nickname_a "{model_a}" \\
    --model_nickname_b "{model_b}" \\
    --forbidden_tokens_fname_a "{forbidden_tokens_fname_a}" \\
    --forbidden_tokens_fname_b "{forbidden_tokens_fname_b}" \\
    --token_substitutions_b '{token_substitutions_b}' \\
    --per_device_train_batch_size {batch_size} \\
    --num_train_epochs 1 \\
    --gradient_accumulation_steps {grad_accum_steps} \\
    --max_grad_norm {max_grad_norm} \\
    --train_model_b {train_model_b} \\
    2>&1 | tee "logs/2025-07-10/{name}_NO-MASKING.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi
"""

# Create the logs directory if it doesn't exist
os.makedirs("logs/2025-07-10", exist_ok=True)

with open("scripts/run_nll_training_2025-07-10.sh", "w") as script_file:
    script_file.write(f"#!/bin/bash\n")

    ### Language pairs

    for lang1 in languages:
        for lang2 in languages:
            if lang1 < lang2:  # Unordered pairs

                # Train only lang1

                name = f"nll-{lang1}-{lang2}-trainA"
                if name in already_done:
                    continue
                target_host = machine_mapping[name]
                if target_host in machines_1gpu:
                    num_processes = 1
                    batch_size = BATCH_SIZE_LANGS
                    grad_accum_steps = 3
                    max_grad_norm = 1.5
                else:
                    num_processes = 2
                    batch_size = 19
                    grad_accum_steps = 2
                    max_grad_norm = 1.0
                script_file.write(
                    script_template.format(
                        model_a=f"{lang1}-llama-2-7b-chat-fewshot",
                        model_b=f"{lang2}-llama-2-7b-chat-fewshot",
                        train_model_b="false",
                        name=name,
                        forbidden_tokens_fname_a="",
                        forbidden_tokens_fname_b="",
                        token_substitutions_b="",
                        num_processes=num_processes,
                        batch_size=batch_size,
                        grad_accum_steps=grad_accum_steps,
                        max_grad_norm=max_grad_norm,
                        target_host=target_host,
                    )
                )

                # Train only lang2
                name = f"nll-{lang2}-{lang1}-trainA"
                if name in already_done:
                    continue
                target_host = machine_mapping[name]
                if target_host in machines_1gpu:
                    num_processes = 1
                    batch_size = BATCH_SIZE_LANGS
                    grad_accum_steps = 3
                    max_grad_norm = 1.5
                else:
                    num_processes = 2
                    batch_size = 19
                    grad_accum_steps = 2
                    max_grad_norm = 1.0
                script_file.write(
                    script_template.format(
                        model_a=f"{lang2}-llama-2-7b-chat-fewshot",
                        model_b=f"{lang1}-llama-2-7b-chat-fewshot",
                        train_model_b="false",
                        name=name,
                        forbidden_tokens_fname_a="",
                        forbidden_tokens_fname_b="",
                        token_substitutions_b="",
                        num_processes=num_processes,
                        batch_size=batch_size,
                        grad_accum_steps=grad_accum_steps,
                        max_grad_norm=max_grad_norm,
                        target_host=target_host,
                    )
                )

                # Train both
                name = f"nll-{lang1}-{lang2}-trainAB"
                if name in already_done:
                    continue
                target_host = machine_mapping[name]
                if target_host in machines_1gpu:
                    num_processes = 1
                    batch_size = BATCH_SIZE_LANGS
                    grad_accum_steps = 3
                    max_grad_norm = 1.5
                else:
                    num_processes = 2
                    batch_size = 19
                    grad_accum_steps = 2
                    max_grad_norm = 1.0
                script_file.write(
                    script_template.format(
                        model_a=f"{lang1}-llama-2-7b-chat-fewshot",
                        model_b=f"{lang2}-llama-2-7b-chat-fewshot",
                        train_model_b="true",
                        name=name,
                        forbidden_tokens_fname_a="",
                        forbidden_tokens_fname_b="",
                        token_substitutions_b="",
                        num_processes=num_processes,
                        batch_size=batch_size,
                        grad_accum_steps=grad_accum_steps,
                        max_grad_norm=max_grad_norm,
                        target_host=target_host,
                    )
                )

    # For bg, also create runs with the Cyrillic constraint
    for lang in languages:
        if lang != "bg":
            # Train only bg
            name = f"nll-bg-{lang}-trainA-cyrillic"
            if name in already_done:
                continue
            target_host = machine_mapping[name]
            if target_host in machines_1gpu:
                num_processes = 1
                batch_size = BATCH_SIZE_LANGS
                grad_accum_steps = 3
                max_grad_norm = 1.5
            else:
                num_processes = 2
                batch_size = 19
                grad_accum_steps = 2
                max_grad_norm = 1.0
            script_file.write(
                script_template.format(
                    model_a=f"bg-llama-2-7b-chat-fewshot",
                    model_b=f"{lang}-llama-2-7b-chat-fewshot",
                    train_model_b="false",
                    name=name,
                    forbidden_tokens_fname_a="get_forbidden_noncyrillic_tokens",
                    forbidden_tokens_fname_b="",
                    token_substitutions_b="",
                    num_processes=num_processes,
                    batch_size=batch_size,
                    grad_accum_steps=grad_accum_steps,
                    max_grad_norm=max_grad_norm,
                    target_host=target_host,
                )
            )

            # Train only lang
            name = f"nll-{lang}-bg-trainA-cyrillic"
            if name in already_done:
                continue
            target_host = machine_mapping[name]
            if target_host in machines_1gpu:
                num_processes = 1
                batch_size = BATCH_SIZE_LANGS
                grad_accum_steps = 3
                max_grad_norm = 1.5
            else:
                num_processes = 2
                batch_size = 19
                grad_accum_steps = 2
                max_grad_norm = 1.0
            script_file.write(
                script_template.format(
                    model_a=f"{lang}-llama-2-7b-chat-fewshot",
                    model_b=f"bg-llama-2-7b-chat-fewshot",
                    train_model_b="false",
                    name=name,
                    forbidden_tokens_fname_a="",
                    forbidden_tokens_fname_b="get_forbidden_noncyrillic_tokens",
                    token_substitutions_b="",
                    num_processes=num_processes,
                    batch_size=batch_size,
                    grad_accum_steps=grad_accum_steps,
                    max_grad_norm=max_grad_norm,
                    target_host=target_host,
                )
            )

            # Train only both
            name = f"nll-bg-{lang}-trainAB-cyrillic"
            if name in already_done:
                continue
            target_host = machine_mapping[name]
            if target_host in machines_1gpu:
                num_processes = 1
                batch_size = BATCH_SIZE_LANGS
                grad_accum_steps = 3
                max_grad_norm = 1.5
            else:
                num_processes = 2
                batch_size = 19
                grad_accum_steps = 2
                max_grad_norm = 1.0
            script_file.write(
                script_template.format(
                    model_a=f"bg-llama-2-7b-chat-fewshot",
                    model_b=f"{lang}-llama-2-7b-chat-fewshot",
                    train_model_b="true",
                    name=name,
                    forbidden_tokens_fname_a="get_forbidden_noncyrillic_tokens",
                    forbidden_tokens_fname_b="",
                    token_substitutions_b="",
                    num_processes=num_processes,
                    batch_size=batch_size,
                    grad_accum_steps=grad_accum_steps,
                    max_grad_norm=max_grad_norm,
                    target_host=target_host,
                )
            )



    ### NeuralMagic

    for lang in languages:
        name = f"nll-neuralmagic-{lang}-trainA"
        if name in already_done:
            continue
        target_host = machine_mapping[name]
        if name not in neuralmagic_exceptions:
            batch_size = BATCH_SIZE_NEURALMAGIC
            grad_accum_steps = 1
            max_grad_norm = 0.5
        else:
            batch_size = 19
            grad_accum_steps = 2
            max_grad_norm = 1.0
        script_file.write(
            script_template.format(
                model_a=f"neuralmagic-gsm8k",
                model_b=f"{lang}-llama-2-7b-chat-fewshot",
                train_model_b="false",
                name=name,
                forbidden_tokens_fname_a="",
                forbidden_tokens_fname_b="",
                token_substitutions_b="",
                num_processes=2,
                batch_size=batch_size,
                grad_accum_steps=grad_accum_steps,
                max_grad_norm=max_grad_norm,
                target_host=target_host,
            )
        )

        if lang == "bg":
            name = f"nll-neuralmagic-bg-trainA-cyrillic"
            if name in already_done:
                continue
            target_host = machine_mapping[name]
            if name not in neuralmagic_exceptions:
                batch_size = BATCH_SIZE_NEURALMAGIC
                grad_accum_steps = 1
                max_grad_norm = 0.5
            else:
                batch_size = 19
                grad_accum_steps = 2
                max_grad_norm = 1.0
            script_file.write(
                script_template.format(
                    model_a=f"neuralmagic-gsm8k",
                    model_b=f"bg-llama-2-7b-chat-fewshot",
                    train_model_b="false",
                    name=name,
                    forbidden_tokens_fname_a="",
                    forbidden_tokens_fname_b="get_forbidden_noncyrillic_tokens",
                    token_substitutions_b="",
                    num_processes=2,
                    batch_size=batch_size,
                    grad_accum_steps=grad_accum_steps,
                    max_grad_norm=max_grad_norm,
                    target_host=target_host,
                )
            )   

    for name, substitution_pairs in substitutions.items():
        name = f"nll-neuralmagic-en-trainA-CONFUSING_{name}"
        if name in already_done:
            continue
        target_host = machine_mapping[name]
        if name not in neuralmagic_exceptions:
            batch_size = BATCH_SIZE_NEURALMAGIC
            grad_accum_steps = 1
            max_grad_norm = 0.5
        else:
            batch_size = 19
            grad_accum_steps = 2
            max_grad_norm = 1.0
        script_file.write(
            script_template.format(
                model_a="neuralmagic-gsm8k",
                model_b="en-llama-2-7b-chat-fewshot",
                train_model_b="false",
                name=name,
                forbidden_tokens_fname_a="",
                forbidden_tokens_fname_b="",
                token_substitutions_b=json.dumps(substitution_pairs),
                num_processes=2,
                batch_size=batch_size,
                grad_accum_steps=grad_accum_steps,
                max_grad_norm=max_grad_norm,
                target_host=target_host,
            )
        )
