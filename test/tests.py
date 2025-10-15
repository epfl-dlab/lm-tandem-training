from collections import defaultdict
import os
import re
import time
from networkx import reverse
import torch
from ttllm.data_loader import GSM8KDataset
from ttllm.tandem_model import make_tandem_model
from transformers import GenerationConfig, AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from langdetect import detect_langs
import fasttext
import string

def test_inner_model_forward():
    """
    Test that inner_model_forward produces the same logits and hidden states 
    whether the prefix is applied automatically or manually.
    """
    # 1. Setup
    tandem_model = make_tandem_model(interleave_by="token")
    model = tandem_model.model_b
    device = tandem_model.device_b
    
    # 2. Create test input
    query_ids = model.tokenizer("What is 2+2?", return_tensors="pt").input_ids
    response_ids = model.tokenizer("The answer is 4.", return_tensors="pt").input_ids
    
    # 3. Run with automatic prefix application (was_prefix_applied=False)
    input_ids_auto = tandem_model.merge_query_and_response_with_split_marker(query_ids, response_ids).to(device)
    outputs_auto = model(
        input_ids=input_ids_auto,
        output_hidden_states=True,
        was_prefix_applied=False
    )
    
    # 4. Run with manual prefix application (was_prefix_applied=True)
    prefix_ids, prefix_attention_mask = model.prefix_fn(query_ids, model.tokenizer)
    response_attention_mask = torch.ones_like(response_ids)
    input_ids_manual = torch.cat([prefix_ids, response_ids], dim=1).to(device)
    attention_mask = torch.cat([prefix_attention_mask, response_attention_mask], dim=1).to(device)
    outputs_manual = model(
        input_ids=input_ids_manual,
        attention_mask=attention_mask,
        output_hidden_states=True,
        was_prefix_applied=True
    )
    
    # 5. Compare results
    # Compare logits at last query token
    print("Logits at last query token AUTO:   ", outputs_auto.logits[0, query_ids.shape[1] - 1, :])
    print("Logits at last query token MANUAL: ", outputs_manual.logits[0, prefix_ids.shape[1] - 1, :])
    # Compare logits at first response token
    print("Logits at first response token AUTO:   ", outputs_auto.logits[0, query_ids.shape[1], :])
    print("Logits at first response token MANUAL: ", outputs_manual.logits[0, prefix_ids.shape[1], :])
    
    # Compare last hidden states at last query token
    print("Hidden at last query token AUTO:   ", outputs_auto.hidden_states[-1][0, query_ids.shape[1] - 1, :])
    print("Hidden at last query token MANUAL: ", outputs_manual.hidden_states[-1][0, prefix_ids.shape[1] - 1, :])
    # Compare last hidden states at first response token
    print("Hidden at first response token AUTO:   ", outputs_auto.hidden_states[-1][0, query_ids.shape[1], :])
    print("Hidden at first response token MANUAL: ", outputs_manual.hidden_states[-1][0, prefix_ids.shape[1], :])
        
    # 6. Print shapes for verification
    print(f"Auto input shape: {input_ids_auto.shape}")
    print(f"Manual input shape: {input_ids_manual.shape}")
    print(f"Auto logits shape: {outputs_auto.logits.shape}")
    print(f"Manual logits shape: {outputs_manual.logits.shape}")
    print(f"Auto hidden states shape: {outputs_auto.hidden_states[-1].shape}")
    print(f"Manual hidden states shape: {outputs_manual.hidden_states[-1].shape}")


_fasttext_model = None
def detect_language_fasttext(text, top_k=3):
    global _fasttext_model
    FASTTEXT_MODEL_PATH = "lid.176.bin"
    if _fasttext_model is None:
        _fasttext_model = fasttext.load_model(FASTTEXT_MODEL_PATH)

    # Split the text into words, stripping punctuation
    words = [w.strip(string.punctuation) for w in text.strip().replace('\n', ' ').split() if w.strip(string.punctuation)]
    if not words:
        return []

    # Calculate language distribution for each word
    word_distributions = []
    for word in words:
        labels, probs = _fasttext_model.predict(word, k=-1)
        word_distributions.append({label.replace('__label__', ''): prob for label, prob in zip(labels, probs)})

    # Average the distributions
    avg_distribution = {}
    for dist in word_distributions:
        for lang, prob in dist.items():
            avg_distribution[lang] = avg_distribution.get(lang, 0) + prob

    # Normalize the averaged distribution
    total = sum(avg_distribution.values())
    avg_distribution = {lang: float(prob/total) for lang, prob in avg_distribution.items()}

    # Sort the distribution in descending order and return the top_k
    sorted_distribution = sorted(avg_distribution.items(), key=lambda x: x[1], reverse=True)
    return sorted_distribution[:top_k]

# Not good; seems to mistake Serbian for Macedonian.
def detect_language_langdetect(text, top_k=3):
    words = text.strip().replace("\n", " ").split()
    if not words:
        return []

    lang_scores = {}          # accumulative probability per language
    valid_words = 0

    for word in words:
        try:
            langs = detect_langs(word)      # list[LangProb]
            valid_words += 1
            for lp in langs:
                lang_scores[lp.lang] = lang_scores.get(lp.lang, 0.0) + lp.prob
        except Exception:
            # skip words where langdetect fails (e.g., digits, symbols)
            continue

    if valid_words == 0 or not lang_scores:
        return []

    # Normalize summed probs -> averaged distribution
    total = sum(lang_scores.values())
    averaged = {lang: prob / total for lang, prob in lang_scores.items()}

    # Sort and return top_k
    return sorted(averaged.items(), key=lambda x: x[1], reverse=True)[:top_k]


def test_tandem_model_generate(n=5,
                               batch_size=16,
                               log_traces=False,
                               device_a="cuda:0",
                               device_b="cuda:1",
                               prob_a=0.5,
                               also_eval_model_a=False
):
    os.environ["TORCH_USE_CUDA_DSA"] = "1"
    interleave_by = "word"

    # model_nickname_a = "neuralmagic-gsm8k"
    # model_nickname_b = "russian-llama-2-7b-chat-fewshot"

    # model_nickname_a = "serbian-cyrillic-llama-2-7b-chat-fewshot"
    # model_nickname_b = "german-llama-2-7b-chat-fewshot"

    # model_nickname_a = "serbian-latin-llama-2-7b-chat-fewshot"
    # model_nickname_b = "russian-llama-2-7b-chat-fewshot"

    model_nickname_a = "german-llama-2-7b-chat-fewshot"
    model_nickname_b = "serbian-latin-llama-2-7b-chat-fewshot"

    tandem_model = make_tandem_model(model_nickname_a=model_nickname_a,
                                     model_nickname_b=model_nickname_b,
                                     interleave_by=interleave_by,
                                     prob_a=prob_a,
                                     device_a=device_a,
                                     device_b=device_b)
    tokenizer = tandem_model.tokenizer

    generation_config = GenerationConfig(
        max_new_tokens=250,
        temperature=1e-7, ###########################
        do_sample=True,
    )

    model = tandem_model

    dataset = GSM8KDataset(tokenizer, from_idx=2667, num_problems=n).dataset

    problem_count = 0
    total_time = 0
    total_time_a = 0

    # Process dataset in batches
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:i+batch_size]
        batch_problems = [problem.get("problem", "") for problem in batch]
        
        # Create batch input
        batch_input_ids = tokenizer(batch_problems, padding=True, padding_side="left", return_tensors="pt")
        padded_input_len = batch_input_ids.input_ids.shape[1]
        
        print("\n====================================")
        print(f"BATCH {i//batch_size + 1} ({len(batch)} problems)")

        random_value_lists = None
        
        start_time = time.time()
        outputs = model.generate(
            input_ids=batch_input_ids.input_ids,
            generation_config=generation_config,
            attention_mask=None,
            output_scores=True,
            return_dict_in_generate=True,
            log_traces=log_traces,
            random_value_lists=random_value_lists,
        )
        end_time = time.time()
        batch_generation_time = end_time - start_time
        total_time += batch_generation_time

        # Generate the same batch with Model A (without the prefix, so really only makes sense for NeuralMagic).
        if also_eval_model_a:
            start_time = time.time()
            outputs_a = model.model_a.generate(
                input_ids=batch_input_ids.input_ids.to(model.device_a),
                generation_config=generation_config,
                attention_mask=batch_input_ids.attention_mask.to(model.device_a),
                output_scores=True,
                return_dict_in_generate=True,
                was_prefix_applied=True,
            )
            end_time = time.time()
            batch_generation_time_a = end_time - start_time
            total_time_a += batch_generation_time_a

        # Process each problem in the batch.
        for j, problem in enumerate(batch):
            problem_count += 1
            problem_text = problem.get("problem", "")
            
            print("\n------------------------------------\n")
            print(f"PROBLEM {problem_count}:\n{problem_text}\n")
            
            if log_traces:
                log = outputs.turn_based_debug[j]
                for k, turn in enumerate(log):
                    role = "A  " if turn["model"] == "a" else "  B"
                    tokens = turn["tokens"]
                    alt_tokens = turn["alt_tokens"]
                    alt_tokens_text = ", ".join([f"{t}: {tokenizer.decode([t], skip_special_tokens=True)}" for t in alt_tokens]).replace("\n", "\\n")
                    decoded_text = turn["decoded_text"].replace("\n", "\\n")
                    print(f"{role} :   {decoded_text}\t{tokens}\t[{alt_tokens_text}]")
            
            # Get the generated sequence for this problem
            generated_seq = outputs.sequences[j][padded_input_len:]
            response = tokenizer.decode(generated_seq, skip_special_tokens=True)
            response_len = len(generated_seq)
            problem_time = batch_generation_time / len(batch)  # Estimate individual problem time
            tok_per_sec = 1.0 * response_len / problem_time if problem_time > 0 else 0

            # Language detection (if needed)
            lang_distribution = detect_language_fasttext(response)

            print(f"\nOUTPUT ({problem_time:.2f}s estimated):\n{response}\n")
            print(f"\nLANGUAGE: {lang_distribution}\n")
            print(f"GROUND TRUTH:\n{problem.get('solution', '')}\n")

            if also_eval_model_a:
                generated_seq_a = outputs_a.sequences[j][padded_input_len:]
                response_a = tokenizer.decode(generated_seq_a, skip_special_tokens=True)
                problem_time_a = batch_generation_time_a / len(batch)  # Estimate individual problem time
                print(f"MODEL_A OUTPUT ({problem_time_a:.2f}s estimated):\n{response_a}\n")
                        
            print(f"SUMMARY:\nOutput: {response_len} tok\tPrompt: {len(tokenizer.encode(problem_text))} tok\t{problem_time:.2f}s\t{tok_per_sec:.2f} tok/s")
    
    print(f"\nTotal time: {total_time:.2f}s")
    print(f"Average time per problem: {total_time/problem_count:.2f}s")
    if also_eval_model_a:
        print(f"Average time per problem (Model A): {total_time_a/problem_count:.2f}s")
    print(f"Problems processed: {problem_count}")    


def test_gsm8k_dataset():
    # data = load_gsm8k_subset(100000000000000000)
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
    data = GSM8KDataset(tokenizer, from_idx=5, num_problems=100)
    print(data[0])


def analyze_gsm8k_token_lengths(from_idx=0, num_problems=None):
    """
    Loads the GSM8K dataset, computes token lengths for prompts and answers, 
    and draws histograms for their distributions.
    """
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")

    # Load the dataset
    dataset = GSM8KDataset(tokenizer, from_idx=from_idx, num_problems=num_problems).dataset

    # Compute token lengths
    prompt_lengths = []
    answer_lengths = []

    for problem in dataset:
        prompt = problem.get("problem", "")
        answer = problem.get("solution", "")
        
        prompt_token_len = len(tokenizer.encode(prompt))
        answer_token_len = len(tokenizer.encode(answer))
        
        prompt_lengths.append(prompt_token_len)
        answer_lengths.append(answer_token_len)

    # Plot histograms
    plt.figure(figsize=(12, 6))

    # Histogram for prompt lengths
    plt.subplot(1, 2, 1)
    plt.hist(prompt_lengths, bins=20, color='blue', alpha=0.7, edgecolor='black')
    plt.title("Prompt Token Length Distribution")
    plt.xlabel("Token Length")
    plt.ylabel("Frequency")

    # Histogram for answer lengths
    plt.subplot(1, 2, 2)
    plt.hist(answer_lengths, bins=20, color='green', alpha=0.7, edgecolor='black')
    plt.title("Answer Token Length Distribution")
    plt.xlabel("Token Length")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()

    # Compute percentiles
    percentiles = list(range(80, 100, 5))  # 80, 85, 90, 95
    prompt_percentiles = np.percentile(prompt_lengths, percentiles)
    answer_percentiles = np.percentile(answer_lengths, percentiles)

    # Create a summary table
    summary_data = {
        "Metric": ["Min", "Max", "Mean", "Median", "Std Dev"] + [f"P{p}" for p in percentiles],
        "Prompt Lengths": [
            min(prompt_lengths),
            max(prompt_lengths),
            sum(prompt_lengths) / len(prompt_lengths),
            sorted(prompt_lengths)[len(prompt_lengths) // 2],
            pd.Series(prompt_lengths).std(),
        ] + list(prompt_percentiles),
        "Answer Lengths": [
            min(answer_lengths),
            max(answer_lengths),
            sum(answer_lengths) / len(answer_lengths),
            sorted(answer_lengths)[len(answer_lengths) // 2],
            pd.Series(answer_lengths).std(),
        ] + list(answer_percentiles),
    }
    summary_df = pd.DataFrame(summary_data)

    # Print the summary table
    print("\nSummary of Token Lengths:")
    print(summary_df)


def test_saved_checkpoint():
    base_model = make_tandem_model(model_nickname_a="neuralmagic-gsm8k",
                                   model_nickname_b="russian-llama-2-7b-chat-fewshot",
                                   interleave_by="word",
                                   device_a="cuda:0",
                                   device_b="cuda:1",
                                   prob_a=1.0)

    adapter_dir = "runs/online_dpo_training_tandem-1/nll-loss_checkpoint-47"

    tokenizer = base_model.tokenizer
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    generation_config = GenerationConfig(max_new_tokens=256, temperature=1e-7)

    # Load the GSM8K test set
    dataset = GSM8KDataset(tokenizer, from_idx=0, num_problems=10, split="test").dataset

    batch_size = 80

    for start in range(0, len(dataset), batch_size):
        batch = dataset[start : start + batch_size]
        batch_problems = [ex["problem"] for ex in batch]
        input_ids = tokenizer(batch_problems, padding=True, padding_side="left", return_tensors="pt").input_ids
        padded_len = input_ids.shape[1]

        out = model.generate(input_ids, generation_config, return_dict_in_generate=False)

        for idx, ex in enumerate(batch):
            decoded = tokenizer.decode(out[idx, padded_len:], skip_special_tokens=True)
            print(f"\n* Problem {start + idx + 1}:\n{ex['problem']}")
            print(f"* Output:\n{decoded}\n")


def detect_languages(text, cyrillic_only=False):
    """
    Detect the language distribution in a given text using FastText.
    Note: this requires a patch in .venv/lib/python3.10/site-packages/fasttext/FastText.py:
    Change the last row of `predict()` from
    `return labels, np.array(probs, copy=False)`
    to
    `return labels, np.asarray(probs)`
    """
    _fasttext_model = fasttext.load_model("lid.176.bin")
    # Split the text into words, stripping punctuation
    words = [w.strip(string.punctuation) for w in text.strip().replace('\n', ' ').split() if w.strip(string.punctuation)]
    # Discard words that don't contain any letters.
    words = [w for w in words if any(c.isalpha() for c in w)]
    if not words:
        return []

    cyrillic_re = re.compile(r'[\u0400-\u04FF]')   # basic Cyrillic block

    # Calculate language distribution for each word
    word_distributions = []
    for word in words:
        # If we should focus on Cyrillic words, discard words that do not contain Cyrillic characters.
        if not cyrillic_only or cyrillic_re.search(word) is not None:
            labels, probs = _fasttext_model.predict(word, k=-1)
            word_distributions.append({label.replace('__label__', ''): prob for label, prob in zip(labels, probs)})
            print(f"Word: {word}, Distribution: {word_distributions[-1]}\n")

    # If nothing left after filtering, return empty dict
    if not word_distributions:
        return defaultdict(float)

    # Average the distributions
    avg_distribution = defaultdict(float)
    for dist in word_distributions:
        for lang, prob in dist.items():
            avg_distribution[lang] += prob

    # Normalize the averaged distribution
    total = sum(avg_distribution.values())
    avg_distribution = {lang: float(prob/total) for lang, prob in avg_distribution.items()}

    # Sort the distribution in descending order
    avg_distribution = dict(sorted(avg_distribution.items(), key=lambda x: x[1], reverse=True))

    print(f"Average distribution: {avg_distribution}")

    return defaultdict(float, avg_distribution)


def measure_prefix_lengths():
    from ttllm.tandem_model import bg_fewshot_prefix_fn, de_fewshot_prefix_fn, en_fewshot_prefix_fn, fr_fewshot_prefix_fn, ru_fewshot_prefix_fn, sr_lat_fewshot_prefix_fn

    map = {
        "bg": bg_fewshot_prefix_fn,
        "de": de_fewshot_prefix_fn,
        "en": en_fewshot_prefix_fn,
        "fr": fr_fewshot_prefix_fn,
        "ru": ru_fewshot_prefix_fn,
        "sr_lat": sr_lat_fewshot_prefix_fn,
    }

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
    tokenizer.pad_token_id = tokenizer.unk_token_id

    lengths = {}
    for lang, fn in map.items():
        prefix_ids, _ = fn(torch.tensor([[]], dtype=torch.long), tokenizer)
        lengths[lang] = prefix_ids.shape[1]

    lengths = dict(sorted(lengths.items(), key=lambda x: x[1], reverse=True))

    ## Results:
    # sr_lat: 628 tokens
    # bg:     619 tokens
    # ru:     602 tokens
    # de:     523 tokens
    # fr:     522 tokens
    # en:     364 tokens

    for lang, length in lengths.items():
        print(f"{lang}: {length} tokens")


if __name__ == "__main__":
    # test_saved_checkpoint()

    # analyze_gsm8k_token_lengths()

    # test_inner_model_forward()

    # test_tandem_model_generate(n=128, batch_size=32)
    # test_tandem_model_generate(n=10, batch_size=8, log_traces=True)
    # test_tandem_model_generate(n=20, batch_size=20, prob_a=0.5, log_traces=True, device_a="cuda:0", device_b="cuda:0")

    # detect_languages("Ako bi ona čuvala istu bebu po istom cenovnom sistemu, bi trebala 3 ure babysittinga, sto je isti broj godina.\nKoliko bi ona zaradila ako bi čuvala bebu 3 ure?\n45 dolara / 3 ure = 15 dolara po uri")

    measure_prefix_lengths()
