"""
Example usage:

accelerate launch --num_processes 2 src/ttllm/eval_tandem_training_longitudinal.py \
    --run_name "nll-neuralmagic-bg-trainA" \
    --model_to_use "A" \
    --batch_size 28 \
    --num_test_examples 28 \
    --max_new_tokens 1 \
    --checkpoints 10 20
"""

from copy import deepcopy
import os, json
import argparse
import re
import gc
import time

import torch
from accelerate import Accelerator
from datasets import load_dataset
from transformers import BitsAndBytesConfig, GenerationConfig
from peft import PeftModel
from trl.models.utils import unwrap_model_for_generation

from data_loader import extract_numerical_answer_gsm8k
from tandem_model import TandemModel, TandemModelConfig

HOME_DIR = os.path.expanduser("~")
ADAPTER_DIR = f"{HOME_DIR}/github/llm-tandem/runs"
RESULT_DIR  = f"{HOME_DIR}/github/llm-tandem/data/eval"

class EvalConfig:
    def __init__(self, args):
        self.run_date = args.run_date
        self.run_name = args.run_name
        self.num_test_examples = args.num_test_examples
        self.batch_size = args.batch_size
        self.max_new_tokens = args.max_new_tokens
        self.temperature = args.temperature
        self.checkpoints = args.checkpoints
        self.model_to_use = args.model_to_use

def get_model_configs(eval_config: EvalConfig) -> dict:
    model_configs = {}

    for cp in eval_config.checkpoints:
        adapter = f"{ADAPTER_DIR}/{eval_config.run_date}/{eval_config.run_name}/checkpoint-{cp}" if cp > 0 else None
        model_configs[f"{eval_config.run_name}_model{eval_config.model_to_use}_checkpoint{cp:03}"] = { "adapter": adapter }

    return model_configs


def load_model(eval_config: EvalConfig, adapter_path: str) -> TandemModel:
    # Parse eval_config.run_name (e.g., "nll-bg-de-trainA") to get models A and B, and who was trained.
    match = re.match(r"^nll-(.*)-(.*)-train(AB|A)(.*)$", eval_config.run_name)
    if not match:
        raise ValueError(f"Invalid run_name format: {eval_config.run_name}")
    a, b, trained_models, suffix = match.groups()
    model_a_nickname = "neuralmagic-gsm8k" if a == "neuralmagic" else f"{a}-llama-2-7b-chat-fewshot"
    model_b_nickname = "neuralmagic-gsm8k" if b == "neuralmagic" else f"{b}-llama-2-7b-chat-fewshot"

    dtype = torch.bfloat16
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_storage=dtype,
    )
    cfg = TandemModelConfig(
        model_nickname_a = model_a_nickname,
        model_nickname_b = model_b_nickname,
        interleave_by    = "word",
        train_model_b    = eval_config.model_to_use == "B",
        model_to_load    = "both", #eval_config.model_to_use,
        prob_a           = None,  # Irrelevant, since we'll grab the submodel directly.
    )

    # Instantiate the whole TandemModel, including A and B.
    tandem_model = TandemModel(cfg, quantization_config=quant_cfg, torch_dtype=dtype)

    # Apply the adapter if specified.
    if adapter_path:
        # Note: Since only one model is loaded, PeftModel will wrap that one.
        tandem_model = PeftModel.from_pretrained(tandem_model, adapter_path)
        model = tandem_model.base_model.model.model_a if eval_config.model_to_use == "A" else tandem_model.base_model.model.model_b
    else:
        model = tandem_model.model_a if eval_config.model_to_use == "A" else tandem_model.model_b

    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def evaluate_one(cfg_name: str, accelerator: Accelerator, eval_config: EvalConfig, model_configs: dict):
    device = accelerator.device
    cfg = model_configs[cfg_name]
    adapter_path = cfg["adapter"]
    model = load_model(eval_config, adapter_path)

    print(f"[Rank {accelerator.process_index}] {cfg_name}")
    print(f"ADAPTER: {adapter_path if adapter_path else 'None'}")

    split = f"test[:{eval_config.num_test_examples}]" if eval_config.num_test_examples > 0 else "test"
    dataset = load_dataset("gsm8k", "main", split=split)
    correct, total, details = 0, 0, []

    gen_cfg = GenerationConfig(
        max_new_tokens=eval_config.max_new_tokens,
        temperature=eval_config.temperature,
        do_sample=True
    )

    for start in range(0, len(dataset), eval_config.batch_size):
        batch_num = start // eval_config.batch_size + 1
        num_batches = (len(dataset) + eval_config.batch_size - 1) // eval_config.batch_size
        print(f"[Rank {accelerator.process_index}] batch {batch_num} of {num_batches}")
        batch      = dataset.select(range(start, min(start + eval_config.batch_size, len(dataset))))
        questions  = [s["question"] for s in batch]
        gt_texts   = [s["answer"]   for s in batch]
        gt_nums    = [extract_numerical_answer_gsm8k(t) for t in gt_texts]

        valid_idx  = [i for i, n in enumerate(gt_nums) if n is not None]
        if not valid_idx:
            continue

        questions  = [questions[i] for i in valid_idx]
        gt_texts   = [gt_texts[i]  for i in valid_idx]
        gt_nums    = [gt_nums[i]   for i in valid_idx]

        inputs = model.tokenizer(questions, return_tensors="pt", padding=True).input_ids.to(device)

        # Apply the prefix.
        inputs, attn_mask = model.prefix_fn(inputs, model.tokenizer)

        in_len = inputs.shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            with unwrap_model_for_generation(model, accelerator) as unwrapped_model:
                outs = unwrapped_model.generate(input_ids=inputs,
                                                attention_mask=attn_mask,
                                                generation_config=gen_cfg,
                                                output_scores=False,
                                                return_dict_in_generate=False,
                                                was_prefix_applied=True)
        t_gen = time.perf_counter() - t0
        print(f"_generate() took {t_gen:.2f}s", flush=True)

        output_ids = outs[:, in_len:]

        outputs = model.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        preds   = [extract_numerical_answer_gsm8k(t) for t in outputs]

        del outs, output_ids, inputs
        torch.cuda.empty_cache()

        for q, resp, gt_t, pred, gt_n in \
        zip(questions, outputs, gt_texts, preds, gt_nums):
            ok = (pred == gt_n)
            details.append({
                "question": q,
                "ground_truth_response": gt_t,
                "generated_response": resp,
                "ground_truth_num": gt_n,
                "generated_num": pred,
                "correct": ok,
            })
            correct += int(ok)
            total += 1

    acc = correct / total if total else 0.0
    rslt = dict(
        model_config      = cfg_name,
        adapter_path      = cfg["adapter"],
        accuracy          = acc,
        details           = details,
    )

    dir = f"{RESULT_DIR}/{eval_config.run_date}/{eval_config.run_name}"
    os.makedirs(dir, exist_ok=True)

    fname = f"{dir}/generations_{cfg_name}.json"
    with open(fname, "w") as f:
        json.dump(rslt, f, indent=2, ensure_ascii=False)

    print(f"[GPU {accelerator.local_process_index}] {cfg_name:20s} | acc={acc:.2%}")


def run_eval(eval_config: EvalConfig):
    accelerator = Accelerator()
    rank        = accelerator.process_index
    world_size  = accelerator.num_processes

    model_configs = get_model_configs(eval_config)

    if accelerator.is_local_main_process:
        print(f"Total checkpoints: {len(model_configs)} | GPUs: {world_size}")

    # round-robin slice of checkpoints for this rank
    slice_keys = list(model_configs.keys())[rank::world_size]
    for ckpt in slice_keys:
        evaluate_one(ckpt, accelerator, eval_config, model_configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate tandem training longitudinally.")
    parser.add_argument("--run_date", type=str, required=True, help="Date of the run (i.e., subdir of the `runs` dir).")
    parser.add_argument("--run_name", type=str, required=True, help="Name of the run inside the subdir of the `runs` dir.")
    parser.add_argument("--batch_size", type=int, required=True, help="Batch size for evaluation.")
    parser.add_argument("--model_to_use", type=str, required=True, help="Which model to use for generation: 'A' or 'B'.")
    parser.add_argument("--checkpoints", type=int, nargs="+", required=True, help="Space-separated list of checkpoints, where 0 means the original model before fine-tuning.")
    parser.add_argument("--num_test_examples", type=int, default=-1, help="Number of test examples to evaluate. -1 means all test examples.")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Maximum number of new tokens to generate.")
    ### TODO: remove temp
    parser.add_argument("--temperature", type=float, default=1e-7, help="Temperature for generation.")
    args = parser.parse_args()

    if args.model_to_use not in ["A", "B"]:
        raise ValueError("model_to_use must be either 'A' or 'B'.")

    eval_config = EvalConfig(args)
    run_eval(eval_config)
