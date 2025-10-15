import os
import time
import torch
import json
from ttllm.data_loader import extract_numerical_answer_gsm8k
from ttllm.tandem_model import neuralmagic_prefix_fn, en_fewshot_prefix_fn, ru_fewshot_prefix_fn
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# Hardcoded limit for the number of examples to evaluate
NUM_EXAMPLES = 500
MAX_NEW_TOKENS = 250

HOME_DIR = os.path.expanduser("~")
OUTPUT_FILE = f"{HOME_DIR}/GitHub/llm-tandem/data/evaluation_results.json"

### TODO: We should also apply forbidden tokens!!!
MODEL_CONFIGS = {
    "neuralmagic-gsm8k": {
        "model_name": "neuralmagic/Llama-2-7b-gsm8k",
        "prefix_fn": neuralmagic_prefix_fn,
        "batch_size": 32,
    },
    "llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": en_fewshot_prefix_fn,
        "batch_size": 32,
    },
    "llama-2-13b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-13b-chat-hf",
        "prefix_fn": en_fewshot_prefix_fn,
        "batch_size": 12,
    },
    "russian-llama-2-7b-chat-fewshot": {
        "model_name": "meta-llama/Llama-2-7b-chat-hf",
        "prefix_fn": ru_fewshot_prefix_fn,
        "batch_size": 32,
    }
}

def evaluate_model(model_nickname, model_name, prefix_fn, device, num_examples, batch_size, max_new_tokens):
    """
    Evaluates a single model on the GSM8K test set.

    Args:
        model_name (str): The name of the model to load.
        prefix_fn (callable): The prefix function for formatting input.
        device (str): The GPU device to use (e.g., "cuda:0").
        num_examples (int): The number of examples to evaluate.
        batch_size (int): The batch size for generation.

    Returns:
        dict: A dictionary containing the model name, accuracy, and detailed results.
    """
    torch_dtype = torch.bfloat16
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch_dtype,
        bnb_4bit_quant_storage=torch_dtype,
    )

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"  # Ensure left-padding
    model = AutoModelForCausalLM.from_pretrained(model_name,
                                                 torch_dtype=torch_dtype,
                                                 quantization_config=quantization_config)
    model.to(device)
    model.eval()

    # Load GSM8K test set
    dataset = load_dataset("gsm8k", "main", split="test[:{}]".format(num_examples))

    correct = 0
    total = 0
    detailed_results = []

    for i in range(0, len(dataset), batch_size):
        print(f"Device {device}: Processing batch {i // batch_size + 1}/{(len(dataset) + batch_size - 1) // batch_size}...")
        batch = dataset.select(range(i, min(i + batch_size, len(dataset))))
        questions = [sample["question"] for sample in batch]
        ground_truth_texts = [sample["answer"] for sample in batch]
        ground_truth_nums = [extract_numerical_answer_gsm8k(sample["answer"]) for sample in batch]

        # Skip examples with no numerical answers
        valid_indices = [i for i, gt in enumerate(ground_truth_nums) if gt is not None]
        if not valid_indices:
            continue

        questions = [questions[i] for i in valid_indices]
        ground_truth_nums = [ground_truth_nums[i] for i in valid_indices]

        # Format input using the prefix function
        input_ids = tokenizer(questions, return_tensors="pt", padding=True).input_ids.to(device)
        input_ids, attention_mask = prefix_fn(input_ids, tokenizer)
        padded_input_len = input_ids.shape[1]

        # Generate model output
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,  # Use the attention mask from prefix_fn
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1e-7,
            )
        responses = tokenizer.batch_decode(outputs[:, padded_input_len:], skip_special_tokens=True)

        # Extract numerical answers from the model's output
        predicted_answers = [extract_numerical_answer_gsm8k(text) for text in responses]

        # Compare with ground truth and store detailed results
        for question, response, gt_text, pred, gt_num in zip(questions, responses, ground_truth_texts, predicted_answers, ground_truth_nums):
            is_correct = pred == gt_num
            detailed_results.append({
                "question": question,
                "ground_truth_response": gt_text,
                "generated_response": response,
                "ground_truth_num": gt_num,
                "generated_num": pred,
                "correct": is_correct
            })
            if is_correct:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    result = {
        "model_nickname": model_nickname,
        "model_name": model_name,
        "prefix_fn": prefix_fn.__name__,
        "accuracy": accuracy,
        "details": detailed_results
    }

    output_file = f"{HOME_DIR}/GitHub/llm-tandem/data/results_{model_nickname}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Model config: {model_nickname},\taccuracy: {result['accuracy']:.2%}")

    return result


def main():
    # Set multiprocessing start method to 'spawn'
    multiprocessing.set_start_method("spawn", force=True)

    # Assign GPUs to models
    devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    results = []

    # Use ProcessPoolExecutor for parallel evaluation
    with ProcessPoolExecutor(max_workers=len(devices)) as executor:
        futures = []
        for i, (model_name, config) in enumerate(MODEL_CONFIGS.items()):
            device = devices[i % len(devices)]
            futures.append(executor.submit(
                evaluate_model,
                model_name,
                config["model_name"],
                config["prefix_fn"],
                device,
                NUM_EXAMPLES,
                config["batch_size"],
                MAX_NEW_TOKENS
            ))

        # Collect results
        for future in futures:
            results.append(future.result())


if __name__ == "__main__":
    main()
