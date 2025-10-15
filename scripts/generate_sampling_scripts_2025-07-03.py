import os, json
import re, socket

languages = ["bg", "de", "en", "fr", "sr_lat"]

machines_1gpu = ["3182", "3186", "3198", "3199"]
machines_2gpu = ["3143"]

BATCH_SIZE_NEURALMAGIC = 100
BATCH_SIZE_LANGS       = 90
NUM_TEST_EXAMPLES      = -1

# CHECKPOINTS = "20 40 60 80"
# CHECKPOINTS = "90 70 50 30 10"
CHECKPOINTS = "05 15 25 35 45 55 65 75 85"

HOME_DIR = os.path.expanduser("~")
ADAPTER_DIR = f"{HOME_DIR}/github/llm-tandem/runs/2025-07-03"

DO_BASELINES = False

script_template = """
accelerate launch --num_processes {num_processes} src/ttllm/sample_tandem_training_longitudinal.py \\
    --run_name "{run_name}" \\
    --model_to_use "{model_to_use}" \\
    --batch_size {batch_size} \\
    --num_test_examples {num_test_examples} \\
    --max_new_tokens 256 \\
    --checkpoints {checkpoints} \\
    2>&1 | tee "logs/2025-07-03/{log_name}.log"
"""

# Create the logs directory if it doesn't exist
os.makedirs("logs/2025-07-03", exist_ok=True)

with open("scripts/sample_tandem_models_2025-07-03.sh", "w") as script_file:
    script_file.write(f"#!/bin/bash\n")

    ### Single models

    # NB: I later moved the baseline JSON files to a separate directory "baselines".

    if DO_BASELINES:
        i = 0
        for model in ['neuralmagic'] + languages:
            # Train only lang1
            target_host = machines_2gpu[i % len(machines_2gpu)]
            model_a = model
            model_b = "en" if model_a != "en" else "de"
            batch_size = BATCH_SIZE_NEURALMAGIC if model == "neuralmagic" else BATCH_SIZE_LANGS
            i += 1
            script_file.write(f"""\nif [ "$(hostname)" == "GCRAZGDL{target_host}" ]; then""")
            script_file.write(
                script_template.format(
                    num_processes=2,
                    run_name=f"nll-{model_a}-{model_b}-trainA",
                    model_to_use="A",
                    batch_size=batch_size,
                    num_test_examples=NUM_TEST_EXAMPLES,
                    checkpoints="0",
                    log_name=f"eval_{model}",
                )
            )
            script_file.write(f"""else\n    echo "Skipping execution. Current host: $(hostname)"\nfi\n""")

    ### Tandem models

    for run_name in os.listdir(ADAPTER_DIR):
        # NB: Important to have "AB" before "A" in the regex.
        match = re.match(r"^nll-(.*)-(.*)-train(AB|A)(.*)$", run_name)
        if not match:
            raise ValueError(f"Invalid run_name format: {run_name}")
        a, b, trained_models, suffix = match.groups()

        # Find the checkpoint with the highest index in the run_name directory
        run_path = os.path.join(ADAPTER_DIR, run_name)
        checkpoints = [int(folder.split('-')[1]) for folder in os.listdir(run_path) if folder.startswith('checkpoint-') and folder.split('-')[1].isdigit()]
        if not checkpoints:
            raise ValueError(f"No valid checkpoints found in {run_path}")
        highest_checkpoint = max(checkpoints)
        
        for model_to_use in trained_models:
            script_file.write(f"""\nNUM_PROCESSES=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)""")
            script_file.write(
                script_template.format(
                    num_processes="${NUM_PROCESSES}",
                    run_name=run_name,
                    model_to_use=model_to_use,
                    batch_size=BATCH_SIZE_LANGS,
                    num_test_examples=NUM_TEST_EXAMPLES,
                    # checkpoints=f"{CHECKPOINTS} {highest_checkpoint}",
                    checkpoints=f"{CHECKPOINTS}",
                    log_name=f"eval_{run_name}_model{model_to_use}",
                )
            )
