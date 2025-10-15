#!/bin/bash

# Sweep over mu = masked_token_factor
# Run this script from the root of the repository

CONFIG="configs/settings_nll-neuralmagic-russian_mu-sweep.yaml"
SCRIPT="src/ttllm/run_nll_train_a.py"
OUTDIR="runs/nll-neuralmagic-russian_mu-sweep"
LOGDIR="logs/nll-neuralmagic-russian_mu-sweep"
mkdir -p "$LOGDIR"

# Grid values
MASKED_TOKEN_FACTORS=(0.0 0.125 0.25 0.5 0.75 1.0)

# Main loop
RUN_ID=0
for MU in "${MASKED_TOKEN_FACTORS[@]}"; do
    ((RUN_ID++))
    LOGFILE="$LOGDIR/mu=${MU}.log"
    echo "▶️  Starting run $RUN_ID: MU=$MU"
    echo "Logging to $LOGFILE"

    accelerate launch \
    --num_processes 2 \
    "$SCRIPT" \
    --config "$CONFIG" \
    --masked_token_factor "$MU" \
    --output_dir "$OUTDIR/mu=${MU}" \
    2>&1 | tee "$LOGFILE"

    echo "✅ Finished run $RUN_ID"
done
