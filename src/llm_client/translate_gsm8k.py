import sys
import os
import time
import json
from datasets import load_dataset, load_from_disk, DatasetDict, Dataset

"""
Usage:
python src/llm_client/translate_gsm8k.py sr_lat,sr_cyr,bg,de,ru,fr,nl,pl
"""

# Add the src directory to PYTHONPATH dynamically
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, '..', '..')
sys.path.append(src_path)

from models.inference import LM, LMFactory
from utils.reusable_classes import Conversation, SystemMessage, AssistantMessage, UserMessage
from models.adapters import LMConfig

# you can use the LMConfig object to specify things like temperature
config = LMConfig(temperature=0.2)

# instantiate model
lm_small = LMFactory(model_name='gpt-4.1-mini', provider='azure', config=config).create_instance()
# lm_large = LMFactory(model_name='gpt-4.1',      provider='azure', config=config).create_instance()

lang_map = {
    'bg': 'Bulgarian',
    'de': 'German',
    'fr': 'French',
    'nl': 'Dutch',
    'pl': 'Polish',
    'ru': 'Russian',
    'sr_lat': 'Serbian, using the Latin alphabet',
    'sr_cyr': 'Serbian, using the Cyrillic alphabet',
}

def check_sample(sample):
    question = sample['question']
    orig_question = sample['original_question']
    reason = ""
    if len(question) > 2 * len(orig_question):
        reason += "long, "
    if "---" in question:
        reason += "---, "
    if question[-1] != orig_question[-1]:
        reason += "punct, "
    return reason

def get_translation_from_lm(lang, question, answer, lm_instance):
    prompt = f"Translate the following text to {lang_map[lang]}, giving me only the translation, nothing else:\n\n{question}"
    t0 = time.perf_counter()
    # Returns a list of responses of length 1.
    responses = lm_instance(prompt)
    t_gen = time.perf_counter() - t0
    if responses and len(responses) > 0 and responses[0]:
        response = responses[0]
        return {
            'question': response.completion,
            'original_question': question,
            'answer': answer,
            'time': t_gen,
            'model': response.model_name,
        }
    else:
        raise RuntimeError(f"❌  No response, aborting.")

def process_split(lang, split, num_samples=float("inf")):
    assert split in ['train', 'test'], "Invalid split name"
    hf_dataset = load_dataset("gsm8k", "main", split=split)
    done_data = {}

    jsonl_file = f"data/gsm8k/raw/gsm8k_{lang}_{split}.jsonl"

    # Load the already-done data from disk, if it exists, so we can skip already processed questions.
    if os.path.exists(jsonl_file):
        with open(jsonl_file, "r") as f:
            for line in f:
                sample = json.loads(line)
                done_data[sample['original_question']] = sample
        print(f"Loaded {len(done_data)} samples from existing file for {lang} {split} split.")

    i = 0
    # Storing to a temp new file just to be safe.
    # new_jsonl_file = f"data/gsm8k/raw/gsm8k_{lang}_{split}___NEW.jsonl"

    with open(jsonl_file, "w") as f:
        for sample in hf_dataset:
            i += 1
            if i > num_samples:
                break
            question = sample['question']
            answer   = sample['answer']
            if question in done_data:
                print(f"Skipping question {i}")
                sample = done_data[question]
            else:
                # continue #####################
                sample = get_translation_from_lm(lang, question, answer, lm_small)

            reason_for_suspicion = check_sample(sample)
            if reason_for_suspicion:
                # We used to have a weaker prompt in the first round (didn't say "nothing else"), so some samples
                # may have issues. We will retry them.
                print(f"❗️ Sample {i} in {split} split has issues, retrying: {reason_for_suspicion.strip(', ')}")
                sample = get_translation_from_lm(lang, question, answer, lm_small)

            print(f"[{lang} {split} {i}] {sample}")
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def main():
    if len(sys.argv) <= 1:
        raise ValueError("Please provide a comma-separated list of language codes as a command line argument.")

    # Read set of languages from command line arguments. The languages are specified as a comma-separated list.
    langs = sys.argv[1].split(',')
    for lang in langs:
        if lang not in lang_map:
            raise ValueError(f"Language '{lang}' is not supported. Available languages: {list(lang_map.keys())}")

        print(f"▶️  Starting lang = {lang}")

        process_split(lang, 'train')
        process_split(lang, 'test')

        print(f"✅  Done with lang = {lang}")

        ## May later transform the data into a DatasetDict in a postprocessing step, if desired:
        # dataset = DatasetDict({
        #     "train": Dataset.from_list(train_data),
        #     "test":  Dataset.from_list(test_data),
        # })
        # outdir = f"data/gsm8k/gsm8k_{lang}"
        # dataset.save_to_disk(outdir)


if __name__ == "__main__":
    main()

# dataset = load_from_disk(outdir)


# # call model with N prompts to be executed in parallel
# system_msg = SystemMessage("translate with no preamble or other comments")
# ast_msg_1 = AssistantMessage("a fairly easy math problem about 1 + 3")
# ast_msg_2 = AssistantMessage("a very difficult math equation")

# # by wrapping the prompts in Conversation objects, you signal they do not depend on each other
# parallel_prompts = [
#   Conversation(messages=[system_msg, ast_msg_1]),
# #   Conversation(messages=[system_msg, ast_msg_1])
# ]
# responses = lm(Conversation(messages=[system_msg, UserMessage("translate 1 + 3")])),

# # You can very the number of samples per completion and the response format
# print(responses)
