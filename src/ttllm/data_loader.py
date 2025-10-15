from datasets import load_dataset
from typing import List, Dict
import re
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# Source: https://github.com/volcengine/verl/blob/v0.1/verl/utils/reward_score/gsm8k.py
def extract_numerical_answer_gsm8k(solution_str, method='strict') -> float:
    assert method in ['strict', 'flexible']

    if method == 'strict':
        # this also tests the formatting of the model
        solution = re.search("#### (\\-?\\$?[0-9\\.\\,]+)", solution_str)
        if solution is None:
            final_answer = None
        else:
            final_answer = solution.group(0)
            final_answer = final_answer.split('#### ')[1].replace(',', '').replace('$', '')
    elif method == 'flexible':
        answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)
        final_answer = None
        if len(answer) == 0:
            # no reward if there is no answer
            pass
        else:
            invalid_str = ['', '.']
            # find the last number that is not '.'
            for final_answer in reversed(answer):
                if final_answer not in invalid_str:
                    break
    if final_answer is None:
        # print(f"Warning: No numerical answer found in the response text: {solution_str}")
        return None
    try:
        final_answer = float(final_answer)
    except ValueError:
        # This happens for strings that match the regex but still aren't well-formed numbers, e.g., "10.10.10.0"
        return None
    return final_answer


# Create a dataset class compatible with TRL's PPOTrainer.
class GSM8KDataset(Dataset):
    def __init__(self,
                 tokenizer,
                 from_idx: int = 0,
                 num_problems: int = None,
                 split: str = "train"):
        self.tokenizer = tokenizer
        dataset_raw = load_dataset("gsm8k", "main", split=split)
        if num_problems is None:
            num_problems = len(dataset_raw) - from_idx

        # Ensure we don't exceed the available examples
        to_idx = min(from_idx + num_problems, len(dataset_raw))
        dataset_raw = dataset_raw.select(range(from_idx, to_idx))

        self.dataset = []
        for i, sample in enumerate(dataset_raw):
            self.dataset.append({
                "id": i + from_idx,
                "problem": sample["question"],
                "solution": sample["answer"],
                "numerical_answer": extract_numerical_answer_gsm8k(sample["answer"]),
            })
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        item = self.dataset[idx]
        input_ids = self.tokenizer(item["problem"], return_tensors="pt").input_ids.squeeze(0)
        
        # Only return tensor fields that can be properly batched.
        return {
            "id": item["id"],
            "input_ids": input_ids,
            "numerical_answer": item["numerical_answer"]
        }
