import os
import re

BATCH_SIZE_NEURALMAGIC = 100
BATCH_SIZE_LANGS       = 90
NUM_TEST_EXAMPLES      = -1

CHECKPOINTS = "20 40 60 80 10 30 50 70 90"

HOME_DIR = os.path.expanduser("~")
ADAPTER_DIR = f"{HOME_DIR}/github/llm-tandem/runs/2025-07-10"

already_done = {
   "nll-neuralmagic-bg-trainA_NO-MASKING",
   "nll-neuralmagic-bg-trainA-cyrillic_NO-MASKING",
   "nll-neuralmagic-en-trainA_NO-MASKING",
   "nll-neuralmagic-fr-trainA_NO-MASKING",
}

script_template = """
accelerate launch --num_processes {num_processes} src/ttllm/sample_tandem_training_longitudinal.py \\
    --run_date "2025-07-10" \\
    --run_name "{run_name}" \\
    --model_to_use "{model_to_use}" \\
    --batch_size {batch_size} \\
    --num_test_examples {num_test_examples} \\
    --max_new_tokens 256 \\
    --checkpoints {checkpoints} \\
    2>&1 | tee "logs/2025-07-10/{log_name}.log"
"""

# Create the logs directory if it doesn't exist
os.makedirs("logs/2025-07-10", exist_ok=True)

with open("scripts/sample_tandem_models_2025-07-10.sh", "w") as script_file:
    script_file.write(f"#!/bin/bash\n")

    for run_name in os.listdir(ADAPTER_DIR):
        if run_name in already_done:
            continue

        # NB: Important to have "AB" before "A" in the regex.
        match = re.match(r"^nll-(.*)-(.*)-train(AB|A)(.*)_NO-MASKING$", run_name)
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
                    batch_size=BATCH_SIZE_NEURALMAGIC if a == "neuralmagic" else BATCH_SIZE_LANGS,
                    num_test_examples=NUM_TEST_EXAMPLES,
                    checkpoints=f"{CHECKPOINTS}",
                    log_name=f"eval_{run_name}_model{model_to_use}",
                )
            )
