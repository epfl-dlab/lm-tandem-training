import os, json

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

BATCH_SIZE_NEURALMAGIC = 38
BATCH_SIZE_LANGS       = 26

script_template = """
if [ "$(hostname)" == "GCRAZGDL{target_host}" ]; then
    accelerate launch --num_processes {num_processes} src/ttllm/run_nll_training.py --config configs/settings_nll_basic.yaml \\
    --output_dir "runs/2025-07-03/{name}" \\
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
    2>&1 | tee "logs/2025-07-03/{name}.log"
else
    echo "Skipping execution. Current host: $(hostname)"
fi
"""

# Create the logs directory if it doesn't exist
os.makedirs("logs/2025-07-03", exist_ok=True)

with open("scripts/run_nll_training_2025-07-03.sh", "w") as script_file:
    script_file.write(f"#!/bin/bash\n")

    ### Language pairs

    i = 0

    for lang1 in languages:
        for lang2 in languages:
            if lang1 < lang2:  # Unordered pairs

                # Train only lang1
                target_host = machines_1gpu[i % len(machines_1gpu)]
                i += 1
                script_file.write(
                    script_template.format(
                        model_a=f"{lang1}-llama-2-7b-chat-fewshot",
                        model_b=f"{lang2}-llama-2-7b-chat-fewshot",
                        train_model_b="false",
                        name=f"nll-{lang1}-{lang2}-trainA",
                        forbidden_tokens_fname_a="",
                        forbidden_tokens_fname_b="",
                        token_substitutions_b="",
                        num_processes=1,
                        batch_size=BATCH_SIZE_LANGS,
                        grad_accum_steps=3,
                        max_grad_norm=1.5,
                        target_host=target_host,
                    )
                )

                # Train only lang2
                target_host = machines_1gpu[i % len(machines_1gpu)]
                i += 1
                script_file.write(
                    script_template.format(
                        model_a=f"{lang2}-llama-2-7b-chat-fewshot",
                        model_b=f"{lang1}-llama-2-7b-chat-fewshot",
                        train_model_b="false",
                        name=f"nll-{lang2}-{lang1}-trainA",
                        forbidden_tokens_fname_a="",
                        forbidden_tokens_fname_b="",
                        token_substitutions_b="",
                        num_processes=1,
                        batch_size=BATCH_SIZE_LANGS,
                        grad_accum_steps=3,
                        max_grad_norm=1.5,
                        target_host=target_host,
                    )
                )

                # Train both
                target_host = machines_1gpu[i % len(machines_1gpu)]
                i += 1
                script_file.write(
                    script_template.format(
                        model_a=f"{lang1}-llama-2-7b-chat-fewshot",
                        model_b=f"{lang2}-llama-2-7b-chat-fewshot",
                        train_model_b="true",
                        name=f"nll-{lang1}-{lang2}-trainAB",
                        forbidden_tokens_fname_a="",
                        forbidden_tokens_fname_b="",
                        token_substitutions_b="",
                        num_processes=1,
                        batch_size=BATCH_SIZE_LANGS,
                        grad_accum_steps=3,
                        max_grad_norm=1.5,
                        target_host=target_host,
                    )
                )

    # For bg, also create runs with the Cyrillic constraint
    for lang in languages:
        if lang != "bg":
            # Train only bg
            target_host = machines_1gpu[i % len(machines_1gpu)]
            i += 1
            script_file.write(
                script_template.format(
                    model_a=f"bg-llama-2-7b-chat-fewshot",
                    model_b=f"{lang}-llama-2-7b-chat-fewshot",
                    train_model_b="false",
                    name=f"nll-bg-{lang}-trainA-cyrillic",
                    forbidden_tokens_fname_a="get_forbidden_noncyrillic_tokens",
                    forbidden_tokens_fname_b="",
                    token_substitutions_b="",
                    num_processes=1,
                    batch_size=BATCH_SIZE_LANGS,
                    grad_accum_steps=3,
                    max_grad_norm=1.5,
                    target_host=target_host,
                )
            )

            # Train only lang
            target_host = machines_1gpu[i % len(machines_1gpu)]
            i += 1
            script_file.write(
                script_template.format(
                    model_a=f"{lang}-llama-2-7b-chat-fewshot",
                    model_b=f"bg-llama-2-7b-chat-fewshot",
                    train_model_b="false",
                    name=f"nll-{lang}-bg-trainA-cyrillic",
                    forbidden_tokens_fname_a="",
                    forbidden_tokens_fname_b="get_forbidden_noncyrillic_tokens",
                    token_substitutions_b="",
                    num_processes=1,
                    batch_size=BATCH_SIZE_LANGS,
                    grad_accum_steps=3,
                    max_grad_norm=1.5,
                    target_host=target_host,
                )
            )

            # Train only both
            target_host = machines_1gpu[i % len(machines_1gpu)]
            i += 1
            script_file.write(
                script_template.format(
                    model_a=f"bg-llama-2-7b-chat-fewshot",
                    model_b=f"{lang}-llama-2-7b-chat-fewshot",
                    train_model_b="true",
                    name=f"nll-bg-{lang}-trainAB-cyrillic",
                    forbidden_tokens_fname_a="get_forbidden_noncyrillic_tokens",
                    forbidden_tokens_fname_b="",
                    token_substitutions_b="",
                    num_processes=1,
                    batch_size=BATCH_SIZE_LANGS,
                    grad_accum_steps=3,
                    max_grad_norm=1.5,
                    target_host=target_host,
                )
            )



    ### NeuralMagic

    i = 0

    for lang in languages:
        target_host = machines_2gpu[i % len(machines_2gpu)]
        i += 1
        script_file.write(
            script_template.format(
                model_a=f"neuralmagic-gsm8k",
                model_b=f"{lang}-llama-2-7b-chat-fewshot",
                train_model_b="false",
                name=f"nll-neuralmagic-{lang}-trainA",
                forbidden_tokens_fname_a="",
                forbidden_tokens_fname_b="",
                token_substitutions_b="",
                num_processes=2,
                batch_size=BATCH_SIZE_NEURALMAGIC,
                grad_accum_steps=1,
                max_grad_norm=0.5,
                target_host=target_host,
            )
        )

        if lang == "bg":
            target_host = machines_2gpu[i % len(machines_2gpu)]
            i += 1
            script_file.write(
                script_template.format(
                    model_a=f"neuralmagic-gsm8k",
                    model_b=f"bg-llama-2-7b-chat-fewshot",
                    train_model_b="false",
                    name=f"nll-neuralmagic-bg-trainA-cyrillic",
                    forbidden_tokens_fname_a="",
                    forbidden_tokens_fname_b="get_forbidden_noncyrillic_tokens",
                    token_substitutions_b="",
                    num_processes=2,
                    batch_size=BATCH_SIZE_NEURALMAGIC,
                    grad_accum_steps=1,
                    max_grad_norm=0.5,
                    target_host=target_host,
                )
            )   

    for name, substitution_pairs in substitutions.items():
        target_host = machines_2gpu[i % len(machines_2gpu)]
        i += 1
        script_file.write(
            script_template.format(
                model_a="neuralmagic-gsm8k",
                model_b="en-llama-2-7b-chat-fewshot",
                train_model_b="false",
                name=f"nll-neuralmagic-en-trainA-CONFUSING_{name}",
                forbidden_tokens_fname_a="",
                forbidden_tokens_fname_b="",
                token_substitutions_b=json.dumps(substitution_pairs),
                num_processes=2,
                batch_size=BATCH_SIZE_NEURALMAGIC,
                grad_accum_steps=1,
                max_grad_norm=0.5,
                target_host=target_host,
            )
        )
