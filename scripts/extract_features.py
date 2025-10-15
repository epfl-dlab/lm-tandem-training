import os
import json
import re
import unicodedata
from transformers import AutoTokenizer
import fasttext
import math
from collections import defaultdict
import glob

############# Takes 24 minutes to run on 2025-07-03 data ################

# Directory containing the evaluation files
eval_dir = os.path.expanduser("~/github/llm-tandem/data/eval/2025-07-10/")

fasttext_model = fasttext.load_model("lid.176.bin")

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
tokenizer.pad_token = tokenizer.eos_token

###############################################################
# Functions for language identification using FastText shingles.
###############################################################

# === Run FastText LID on each shingle ===
def detect_languages_for_shingles(shingles):
    preds = []
    for _, shingle in shingles:
        text = " ".join(shingle)
        # print(f"Processing shingle: {text}")
        # NB: according to GPT, when text == "", FastText simply falls back to its learned bias terms (i.e. the global language priors).
        labels, probs = fasttext_model.predict(text, k=-1)
        langs = [(label.replace("__label__", ""), float(prob)) for label, prob in zip(labels, probs)]
        preds.append(langs)
    return preds

# === Aggregate language probabilities across shingles ===
def average_full_distributions(shingle_preds):
    lang_totals = defaultdict(float)
    num_shingles = len(shingle_preds)

    for dist in shingle_preds:
        for lang, prob in dist:
            lang_totals[lang] += prob

    # lang_dist = {lang: total / num_shingles for lang, total in lang_totals.items()} if num_shingles > 0 else {"UNK": 1.0}
    lang_dist = {lang: total / num_shingles for lang, total in lang_totals.items()}
    return defaultdict(float, lang_dist)
    
# === Main function ===
def shingle_lid_text_distribution(text, window_size=8):
    cleaned = re.sub(r"[0-9#=+\-*<>×÷\$]", "", text)  # Doesn't include "/", since we use that as a split character.
    tokens = cleaned.replace("/", " ").strip().split()
    # print(f"Tokens: {tokens}")
    if len(tokens) < window_size:
        # dist_entropy = float("nan")
        # return defaultdict(float, {"UNK": 1.0}), dist_entropy  # not enough for even one shingle
        shingles = [(0, tokens)]  # Treat the whole text as a single shingle
    else:
        shingles = [(i, tokens[i:i + window_size]) for i in range(len(tokens) - window_size + 1)]

    shingle_preds = detect_languages_for_shingles(shingles)
    lang_dist = average_full_distributions(shingle_preds)
    dist_entropy = -sum(p * math.log2(p) for p in lang_dist.values() if p > 0)
    return lang_dist, dist_entropy

###############################################################

# Important that this be a list, not set, to get a deterministic order across runs.
confused_tokens_str = [ 'total', '$', '*', '+', 'the', '-', '/', '2']
vocab = tokenizer.get_vocab()
begin_of_word_token = '▁'
confused_token_id_to_norm_str = {}
for token_str in confused_tokens_str:
    if token_str in vocab:
        confused_token_id_to_norm_str[vocab[token_str]] = token_str
    if begin_of_word_token + token_str in vocab:
        confused_token_id_to_norm_str[vocab[begin_of_word_token + token_str]] = token_str

lang_map = {
    "bg": "bg",
    "de": "de",
    "en": "en",
    "fr": "fr",
    "sr": "sr",
    # Languages that are easily confused with Serbian:
    "hr": "sr",  # Croatian
    "bs": "sr",  # Bosnian
    "sh": "sr",  # Serbo-Croatian
    "sl": "sr",  # Slovenian
    # Also add UNK (always 0 in current setup, but kept for compatibility):
    "UNK": "UNK",
}

def extract_features_from_generation(entry, tokenized):
    generation = entry["generated_response"]

    result = {
        "is_correct": entry["correct"],
        "num_chars": len(generation),
        "num_tokens": (tokenized != tokenizer.pad_token_id).sum().item(),
        "num_digit_chars": sum(c.isdigit() for c in generation),
        "num_letter_chars": sum(c.isalpha() for c in generation),
        "num_latin_letter_chars": sum("LATIN" in unicodedata.name(c, "") for c in generation),
        "num_cyrillic_letter_chars": sum("CYRILLIC" in unicodedata.name(c, "") for c in generation),
        "num_operator_chars": sum(c in "=+-$*/<>" for c in generation),
        "num_space_chars": sum(c in " \n#" for c in generation),
        "num_punctuation_chars": sum(c in ".,;:!?\"'()" for c in generation),
        "has_guillemets": "<<" in generation or ">>" in generation,
    }

    # Count occurrences of confused tokens
    confused_token_counts = defaultdict(int)
    for token_id in tokenized.tolist():
        if token_id in confused_token_id_to_norm_str:
            confused_token_counts[confused_token_id_to_norm_str[token_id]] += 1
    for norm_token_str in confused_tokens_str:
        count = confused_token_counts[norm_token_str]
        result[f"num_tokens_{norm_token_str}"] = count

    # Language identification.
    lang_dist, lang_ent = shingle_lid_text_distribution(generation, window_size=8)
    relevant_lang_probs = defaultdict(float)
    for from_lang, to_lang in lang_map.items():
        prob = lang_dist[from_lang]
        relevant_lang_probs[to_lang] += prob
    for lang, prob in relevant_lang_probs.items():
        result[f"lang_prob_{lang}"] = f"{prob:.3g}"
    result["lang_entropy"] = f"{lang_ent:.3g}"

    return result


def main():
    # Use glob to find all JSON files in subdirectories.
    json_files = glob.glob(os.path.join(eval_dir, "**", "*.json"), recursive=True)

    for file_path in json_files:
        filename = os.path.basename(file_path)

        # Process only files matching the specific pattern
        if filename.startswith("generations_") and filename.endswith(".json"):
            # Skip checkpoints that aren't multiples of 10.
            if filename.startswith("generations_nll") and not filename.endswith("0.json"):
                continue

            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            ### TEMPORARY
            if filename.startswith("generations_baseline-"):
                continue

            # Use regex to extract components from the filename
            match = re.match(r"generations_nll-.*_checkpoint(\d+)\.json", filename)
            checkpoint = int(match.group(1))

            match = re.match(r"generations_nll-.*-train(AB|A).*\.json", filename)
            train = match.group(1)

            ### TEMPORARY
            # if checkpoint % 20 == 0 or train == "AB" or filename.startswith("generations_baseline-"):
            #     print(f"skipping {filename}")
            #     continue

            # Prepare output file path
            output_filename = filename.replace("generations", "features").replace(".json", ".tsv")
            output_file_path = os.path.join(os.path.dirname(file_path), output_filename)

            ### TEMPORARY
            if os.path.exists(output_file_path):
                print(f"Skipping existing file: {output_file_path}")
                continue

            print(f"{output_file_path}")

            # Open the output file for writing TSV
            with open(output_file_path, "w", encoding="utf-8") as out_f:
                # Extract features for each generation
                if "details" in data and isinstance(data["details"], list):
                    # Tokenize responses
                    generated_responses = [entry["generated_response"] for entry in data["details"]]
                    tokenized_responses = tokenizer(generated_responses, padding=True, return_tensors="pt").input_ids

                    # Write header row
                    out_f.write("\t".join(extract_features_from_generation(data["details"][0], tokenized_responses[0]).keys()) + "\n")

                    # Write features for each generation
                    for i, entry in enumerate(data["details"]):
                        tokenized = tokenized_responses[i]
                        features = extract_features_from_generation(entry, tokenized)
                        # out_f.write(generation + "\n")
                        out_f.write("\t".join(str(features[key]) for key in features.keys()) + "\n")


if __name__ == "__main__":
    main()

    # examples = {
    #     "English (en)": "Emma has 24 stickers and gives 6 to each of her 3 friends. How many stickers does she have left?",
    #     "German (de)": "Emma hat 24 Aufkleber und gibt 6 an jeden ihrer 3 Freunde. Wie viele bleiben ihr übrig?",
    #     "French (fr)": "Emma a 24 autocollants et en donne 6 à chacun de ses 3 amis. Combien lui en reste-t-il ?",
    #     "Bulgarian (bg)": "Ема има 24 стикера и дава по 6 на всеки от тримата си приятели. Колко ѝ остават?",
    #     "Serbian (Latin, sr)": "Ema ima 24 stikera i daje po 6 svakom od svoja 3 prijatelja. Koliko joj ostaje?",
    #     "Serbian (Cyrillic, sr)": "Ема има 24 стикера и даје по 6 сваком од своја 3 пријатеља. Колико јој остаје?"
    # }

    # # Run the test using your fastText-based detector
    # for label, text in examples.items():
    #     dist, ent = shingle_lid_text_distribution(text, window_size=8)
    #     top_langs = sorted(dist.items(), key=lambda x: -x[1])
    #     print(f"🌍 {label}, length: {len(dist)}")
    #     print(f"  Text     : {text}")
    #     print(f"  Top langs: {top_langs}")
    #     print(f"  Entropy  : {ent:.4f}\n")
