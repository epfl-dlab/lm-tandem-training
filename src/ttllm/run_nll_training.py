"""
Usage:

accelerate launch \
    --num_processes 2 \
    src/ttllm/run_nll_train_a.py \
    --config configs/settings_nll-neuralmagic-russian.yaml
"""

from collections import defaultdict
import json
import string
import unicodedata
from peft import PeftModel
from transformers import GenerationConfig, BitsAndBytesConfig, PreTrainedModel
from transformers.training_args import OptimizerNames
import re, os, random, copy, time, sys
import fasttext
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from datasets import load_dataset
from trl import (
    LogCompletionsCallback,
    OnlineDPOTrainer,
    OnlineDPOConfig,
    TrlParser,
    get_peft_config,
)
from trl.trainer.callbacks import LogCompletionsCallback
from trl.trainer.utils import empty_cache, truncate_right
from trl.trainer.judges import BasePairwiseJudge
from trl.models.utils import unwrap_model_for_generation
from distutils.util import strtobool
from typing import Any, List, Optional, Union
from dataclasses import dataclass

from tandem_model import TandemModel, TandemModelConfig, get_forbidden_noncyrillic_tokens

ROLLOUTS_PER_PROMPT = 2

########################
# Custom dataclasses
########################
@dataclass
class MyOnlineDPOConfig(OnlineDPOConfig):
    attn_implementation: str = "flash_attention_2"  # or "torch" for standard attention
    use_cache: bool = False  # Whether to use cache for faster inference
    torch_dtype: str = "bfloat16"
    use_peft: bool = False
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    lora_target_modules: List[str] = None
    exclude_modules: List[str] = None
    lora_modules_to_save: List[str] = None
    lora_r: int = 16
    lora_dropout: float = 0.1
    lora_alpha: int = 16
    lora_task_type: str = "CAUSAL_LM"
    use_dora: bool = False
    use_rslora: bool = False
    masked_token_factor: float = None
    flip_mask_for_first_turn: bool = None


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
        return None
    try:
        return float(final_answer)
    except ValueError:
        return None


def get_gsm8k_reward(response_text: str, ground_truth_answer: float) -> list[float]:
    TOLERANCE = 1e-6

    predicted_answer = extract_numerical_answer_gsm8k(response_text)
    if predicted_answer is None:
        # could not parse a number – count as wrong but keep going
        return(0.0)
    try:
        is_match = abs(float(predicted_answer) - float(ground_truth_answer)) < TOLERANCE
    except Exception as e:            # still malformed
        is_match = False
    return 1.0 if is_match else 0.0


class GSM8KCorrectnessJudge(BasePairwiseJudge):
    def __init__(self, prompt_to_answer):
        super().__init__()
        self.prompt_to_answer = prompt_to_answer

    def judge(self, prompts, completion_pairs):
        # prompts: list of strings
        # completion_pairs: list of string pairs (completion1, completion2)
        # Return a list of pairs, specifying for each completion if it's correct (1) or incorrect (0)
        results = []

        for prompt, (c1, c2) in zip(prompts, completion_pairs):
            ground_truth = self.prompt_to_answer[prompt]

            reward1 = get_gsm8k_reward(c1, ground_truth)
            reward2 = get_gsm8k_reward(c2, ground_truth)

            results.append((reward1, reward2))

        return results


class MyOnlineDPOTrainer(OnlineDPOTrainer):
    def __init__(
        self,
        model: Union[PreTrainedModel, nn.Module],
        **kwargs
    ) -> None:
        super().__init__(model, **kwargs)

        # Turn self.stats into a defaultdict, so we can easily add new keys.
        self.stats = defaultdict(list, self.stats)

        # We don't need these from OnlineDPOTrainer.
        del self.stats["objective/kl"]
        del self.stats["objective/non_score_reward"]
        del self.stats["logps/chosen"]
        del self.stats["logps/rejected"]
        del self.stats["rewards/chosen"]
        del self.stats["rewards/rejected"]
        del self.stats["rewards/margins"]
        del self.stats["rewards/accuracies"]
        del self.stats["beta"]

        self.my_step = 0
        self.forbidden_noncyrillic_tokens = get_forbidden_noncyrillic_tokens(self.model.tokenizer)
        self.masked_token_factor = None  # set in run_training()
        self.flip_mask_for_first_turn = None # set in run_training()
        # Load as follows: wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
        self._fasttext_model = fasttext.load_model("lid.176.bin")
        self._prompt_translations = self._load_prompt_translations()

        if not hasattr(self, "is_encoder_decoder"):
            cfg = getattr(self.model, "config", None)
            self.is_encoder_decoder = bool(getattr(cfg, "is_encoder_decoder", False))


    def _load_prompt_translations(self):
        jsonl_dir = os.environ['HOME'] + "/github/llm-tandem/data/gsm8k/raw"
        langs = ["bg", "de", "fr", "nl", "pl", "ru", "sr_cyr", "sr_lat"]
        trans = {}

        for lang in langs:
            trans_lang = {}
            for split in ["train", "test"]:
                jsonl_file = f"{jsonl_dir}/gsm8k_{lang}_{split}.jsonl"
                with open(jsonl_file, "r") as f:
                    for line in f:
                        sample = json.loads(line)
                        trans_lang[sample['original_question']] = sample["question"]
            trans[lang] = trans_lang
        return trans


    def _get_token_class(self, token_id: int):
        if isinstance(token_id, torch.Tensor):
            token_id = token_id.item()

        token_str = self.processing_class.convert_ids_to_tokens(token_id)

        # Remove the special "beginning of word" marker if present.
        if token_str.startswith("▁"):
            token_str = token_str[1:]

        if len(token_str) > 0:
            c = token_str[0]
            if c.isdigit():
                return "NUMBER"
            elif c.isalpha():
                if "LATIN" in unicodedata.name(c):
                    return "LATIN"
                elif "CYRILLIC" in unicodedata.name(c):
                    return "CYRILLIC"

        return "OTHER"


    def detect_languages(self, text, cyrillic_only=False):
        """
        Detect the language distribution in a given text using FastText.
        Note: this requires a patch in .venv/lib/python3.10/site-packages/fasttext/FastText.py:
        Change the last row of `predict()` from
        `return labels, np.array(probs, copy=False)`
        to
        `return labels, np.asarray(probs)`
        """
        # Split the text into words, stripping punctuation
        words = [w.strip(string.punctuation) for w in text.strip().replace('\n', ' ').split()]
        # Discard words that don't contain any letters.
        words = [w for w in words if any(c.isalpha() for c in w)]
        # If we should focus on Cyrillic words, discard words that do not contain Cyrillic characters.
        if cyrillic_only:
            cyrillic_re = re.compile(r'[\u0400-\u04FF]')   # basic Cyrillic block
            words = [w for w in words if cyrillic_re.search(w) is not None]

        # If nothing left after filtering, return empty dict
        if not words:
            return defaultdict(float)

        # Calculate language distribution for each word
        word_distributions = []
        for word in words:
            labels, probs = self._fasttext_model.predict(word, k=-1)
            word_distributions.append({label.replace('__label__', ''): prob for label, prob in zip(labels, probs)})

        # Average the distributions
        avg_distribution = defaultdict(float)
        for dist in word_distributions:
            for lang, prob in dist.items():
                avg_distribution[lang] += prob

        # Normalize the averaged distribution
        total = sum(avg_distribution.values())
        avg_distribution = {lang: float(prob/total) for lang, prob in avg_distribution.items()}

        return defaultdict(float, avg_distribution)


    def _generate(self, model, prompts):
        print(f"[Rank {self.accelerator.process_index}] _generate on {self.accelerator.device}", flush=True)

        eos_token_id = self.processing_class.eos_token_id
        pad_token_id = self.processing_class.pad_token_id

        log_traces = False

        inputs = [{"prompt": prompt} for prompt in prompts]
        inputs = [self.tokenize_row(x, self.is_encoder_decoder, self.processing_class) for x in inputs]
        inputs = self.data_collator(inputs)

        # Preallocate the random values used for deciding whether A or B goes next.
        random_value_lists = [[random.random() for _ in range(self.generation_config.max_new_tokens)] for _ in range(len(prompts))]

        inputs = self._prepare_inputs(inputs)

        # Duplicate all the inputs, since we want to sample 2 completions per prompt.
        prompt_ids = inputs["prompt_input_ids"].repeat(ROLLOUTS_PER_PROMPT, 1)
        prompt_mask = inputs["prompt_attention_mask"].repeat(ROLLOUTS_PER_PROMPT, 1)
        random_value_lists_repeated = []
        # Do the same number of rollouts with the preallocated random values as with their flipped versions.
        for i in range(ROLLOUTS_PER_PROMPT):
            rands = copy.deepcopy(random_value_lists)
            if i % 2 == 1:
                rands = [[1 - r for r in rvl] for rvl in rands]
            random_value_lists_repeated.extend(rands)

        # Sample 2 completions per prompt of size `max_new_tokens` from the model
        with unwrap_model_for_generation(
            model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            outputs = unwrapped_model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                generation_config=self.generation_config,
                return_dict_in_generate=True,
                output_scores=False,
                log_traces=log_traces,
                random_value_lists=random_value_lists_repeated,
            )

        completion_ids = outputs.sequences[:, prompt_ids.size(1):]
        completion_ids, completion_mask = truncate_right(completion_ids, eos_token_id, pad_token_id)

        model_a_mask = outputs.model_a_mask
        # Only consider non-padding tokens as generated by model A.
        model_a_mask = model_a_mask & completion_mask.bool()
        model_a_mask = model_a_mask.long()

        if log_traces:
            for j in range(len(outputs.turn_based_debug)):
                token_turns = []
                word_turns = []
                words = []
                for k in range(len(outputs.turn_based_debug[j])):
                    log = outputs.turn_based_debug[j][k]
                    token_turns.extend([log["model"]] * len(log["tokens"]))
                    word_turns.append(log["model"])
                    words.append(log["decoded_text"].replace("\n", "\\n"))
                print(word_turns)
                print(list(zip(word_turns, words)))
                print(list(zip(token_turns, model_a_mask[j].tolist(), completion_ids[j].tolist())))
                print("=====================================")

        del outputs
        torch.cuda.empty_cache()

        return prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask


    def _forward(self, model, prompt_ids, prompt_mask, completion_ids, completion_mask):
        rank = self.accelerator.process_index
        print(f"[Rank {rank}] _forward on {self.accelerator.device}", flush=True)

        def remove_column(matrix: torch.Tensor, col: int):
            return torch.cat((matrix[:, :col], matrix[:, col + 1:]), dim=1)

        # Get the number of tokens to truncate from prompt
        # NB: since model.forward() wraps the prompt into the prefix (e.g., including few-shot demos, the actual
        # prompt length inside model.forward() might be larger than self.max_length).
        num_tokens_to_truncate = max(prompt_ids.size(1) + completion_ids.size(1) - self.max_length, 0)

        if num_tokens_to_truncate > 0:
            print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!! Truncating {num_tokens_to_truncate} tokens from the left of the prompt!")

        # Truncate left to avoid oom
        prompt_ids = prompt_ids[:, num_tokens_to_truncate:]
        split_marker_position = prompt_ids.size(1)

        prompt_completion_ids = self.model.merge_query_and_response_with_split_marker(prompt_ids, completion_ids)

        # Get the logprobs of the completions from the model.
        # NB: attn mask is computed by model.forward().
        if self.model.train_model_b:
            output_a, output_b = model(prompt_completion_ids, attention_mask=None)
        else:
            output_a = model(prompt_completion_ids, attention_mask=None)
        
        logits_a = remove_column(output_a.logits, split_marker_position)
        logits_a = logits_a[:, prompt_ids.size(1) - 1 : -1]
        log_softmax_a = logits_a.log_softmax(dim=-1)
        logprobs_a = torch.take_along_dim(log_softmax_a, completion_ids.unsqueeze(-1), dim=2).squeeze(-1)

        if self.model.train_model_b:
            logits_b = remove_column(output_b.logits, split_marker_position)
            logits_b = logits_b[:, prompt_ids.size(1) - 1 : -1]
            log_softmax_b = logits_b.log_softmax(dim=-1)
            logprobs_b = torch.take_along_dim(log_softmax_b, completion_ids.unsqueeze(-1), dim=2).squeeze(-1)
            return logprobs_a, logprobs_b
        else:
            return logprobs_a, None


    def training_step(
        self, model: nn.Module, inputs: dict[str, Union[torch.Tensor, Any]], num_items_in_batch: Optional[int] = None
    ) -> torch.Tensor:
        if self.judge is None:
            raise ValueError("No judge provided. Please provide a judge.")

        if self.args.loss_type != "sigmoid":
            raise NotImplementedError(f"invalid loss type {self.loss_type}")

        self.my_step += 1

        model.train()

        prompts = inputs["prompt"]
        batch_size = len(prompts)
        rank = self.accelerator.process_index

        t0 = time.perf_counter()
        prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask = self._generate(model, prompts)
        t_gen = time.perf_counter() - t0
        print(f"[Rank {rank}] _generate() took {t_gen:.2f}s", flush=True)

        # Dummy to iterate faster: prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask as all ones.
        # prompt_ids = 1640 * torch.ones((batch_size * 2, 10), device=self.accelerator.device, dtype=torch.long)
        # prompt_mask = torch.ones((batch_size * 2, 10), device=self.accelerator.device, dtype=torch.long)
        # completion_ids = 1640 * torch.ones((batch_size * 2, 7), device=self.accelerator.device, dtype=torch.long)
        # completion_mask = torch.ones((batch_size * 2, 7), device=self.accelerator.device, dtype=torch.long)
        # model_a_mask = torch.ones((batch_size * 2, 7), device=self.accelerator.device, dtype=torch.long)
        # correct_mask = torch.ones((batch_size * 2,), device=self.accelerator.device, dtype=torch.long)

        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

        print("================================", flush=True)
        print(f"Rank: {rank}", flush=True)
        print(f"Step: {self.my_step}", flush=True)
        print(f"Prompts ({prompt_ids.shape}): {prompts}", flush=True)
        print(f"Completions ({completion_ids.shape}): {completions}", flush=True)

        #########################
        # tokens = [self.processing_class.convert_ids_to_tokens(token_id) for token_id in completion_ids.view(-1).tolist() if token_id != self.processing_class.pad_token_id]
        # visualized_tokens = "|".join(tokens)
        # print(f"Visualized tokens: {visualized_tokens}", flush=True)
        #########################

        pair_scores = self.judge.judge(prompts, list(zip(completions[:batch_size], completions[batch_size:])))

        device = prompt_ids.device

        model_b_mask = (~model_a_mask.bool() & completion_mask.bool()).long()

        # Store for each rollout whether it is correct or not.
        first_correct_mask = torch.tensor([ps[0] == 1 for ps in pair_scores], device=device)
        second_correct_mask = torch.tensor([ps[1] == 1 for ps in pair_scores], device=device)
        correct_mask = torch.cat((first_correct_mask, second_correct_mask), dim=0)

        tie_mask = torch.tensor([ps[0] == ps[1] for ps in pair_scores], device=device)
        # Only keep rows where both A and B have at least one token (ignore the B condition if prob_a == 1).
        if self.model.prob_a < 1:
            both_models_mask = (model_a_mask.sum(dim=1) > 0) & (model_b_mask.sum(dim=1) > 0)
        else:
            both_models_mask = (model_a_mask.sum(dim=1) > 0)
        valid_mask = correct_mask & both_models_mask

        ########################## DEBUG
        # if rank == 0:
        #     valid_mask = torch.zeros_like(valid_mask, device=device, dtype=torch.bool)
        ##########################

        valid_batch_size = int(valid_mask.sum().item())

        #########################################################################
        # BEGIN: Compute stats for later logging
        #########################################################################
        contain_eos_token = torch.any(completion_ids == self.processing_class.eos_token_id, dim=-1)
        completion_length = completion_mask.sum(dim=1)
        correct = torch.tensor([0.5 * sum(ps) for ps in pair_scores], device=device)
        contain_guillemets = torch.tensor(["<<" in completion or ">>" in completion for completion in completions], device=device).float()
        both_correct = torch.tensor([ps[0] == 1 and ps[1] == 1 for ps in pair_scores], device=device).float()
        both_incorrect = torch.tensor([ps[0] == 0 and ps[1] == 0 for ps in pair_scores], device=device).float()

        # For each row, get a list of tokens that aren't the begin-of-word token (id 29871).
        begin_of_word_token_id = self.tokenizer.vocab['▁']
        filtered_token_lists = [completion[completion != begin_of_word_token_id] for completion in completion_ids]

        first_token_classes = [self._get_token_class(lst[0]) for lst in filtered_token_lists]
        latin_first_token    = torch.tensor([cls == "LATIN"    for cls in first_token_classes], device=device).float()
        cyrillic_first_token = torch.tensor([cls == "CYRILLIC" for cls in first_token_classes], device=device).float()
        number_first_token   = torch.tensor([cls == "NUMBER"   for cls in first_token_classes], device=device).float()
        other_first_token    = torch.tensor([cls == "OTHER"    for cls in first_token_classes], device=device).float()

        def _compute_fraction_of_token_class(mask, token_class: str):
            unmasked_token_lists = [c[m.bool()] for c, m in zip(completion_ids, mask)]
            filtered_token_lists = [completion[completion != begin_of_word_token_id] for completion in unmasked_token_lists]
            return torch.tensor([
                float('nan') if len(lst) == 0 else sum(1 for token in lst if self._get_token_class(token) == token_class) / len(lst)
                for lst in filtered_token_lists
            ], device=device).float()

        fraction_latin_a    = _compute_fraction_of_token_class(model_a_mask, "LATIN")
        fraction_cyrillic_a = _compute_fraction_of_token_class(model_a_mask, "CYRILLIC")
        fraction_number_a   = _compute_fraction_of_token_class(model_a_mask, "NUMBER")
        fraction_other_a    = _compute_fraction_of_token_class(model_a_mask, "OTHER")

        fraction_latin_b    = _compute_fraction_of_token_class(model_b_mask, "LATIN")
        fraction_cyrillic_b = _compute_fraction_of_token_class(model_b_mask, "CYRILLIC")
        fraction_number_b   = _compute_fraction_of_token_class(model_b_mask, "NUMBER")
        fraction_other_b    = _compute_fraction_of_token_class(model_b_mask, "OTHER")

        langs = {"en"}
        # Add the languages of the models. If the lang is "sr_cyr" or "sr_lat", use only "sr".
        langs.add(self.model.model_lang_a.split("_")[0])
        langs.add(self.model.model_lang_b.split("_")[0])

        # NB: This is a micro-average over words, not a macro-average over prompts.
        # Could be broken into A and B.
        lang_probs = self.detect_languages(" ".join(completions))
        lang_prob_tensors = {}
        for lang in langs:
            lang_prob_tensors[lang] = torch.tensor(lang_probs[lang], device=device)

        def _compute_substituted_token_fractions(model_mask, confusion_dict):
            substituted_token_fractions = {}
            if confusion_dict is not None:
                for substituted_token in confusion_dict:
                    token_str = self.processing_class.convert_ids_to_tokens(substituted_token)
                    substituted_token_fractions[token_str] = (completion_ids * model_mask == substituted_token).sum(1) / model_mask.sum(1)
            return substituted_token_fractions

        # Note the flipped model ids: we expect A to not generate tokens confused by B, and vice versa.
        substituted_token_fractions_a = _compute_substituted_token_fractions(model_a_mask, self.model.confusion_dict_b)
        substituted_token_fractions_b = _compute_substituted_token_fractions(model_b_mask, self.model.confusion_dict_a)

        #########################################################################
        # END: Compute stats for later logging
        #########################################################################

        # Forward passes required to compute loss.
        corr_prompt_ids      = prompt_ids[valid_mask]
        corr_prompt_mask     = prompt_mask[valid_mask]
        corr_completion_ids  = completion_ids[valid_mask]
        corr_completion_mask = completion_mask[valid_mask]
        corr_model_a_mask    = model_a_mask[valid_mask]
        corr_model_b_mask    = model_b_mask[valid_mask]
        
        # Save a copy of the first input row for the dummy case (before deletion).
        orig_prompt_ids_row_0  = prompt_ids[:1].clone()
        orig_prompt_mask_row_0 = prompt_mask[:1].clone()
        
        del prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask, model_b_mask

        if valid_batch_size > 0:
            # corr_logprobs_b is None if we're not training model B.
            corr_logprobs_a, corr_logprobs_b = self._forward(model,
                                                             corr_prompt_ids,
                                                             corr_prompt_mask,
                                                             corr_completion_ids,
                                                             corr_completion_mask)

            # Soft-mask the other model's tokens.
            token_weights_a = corr_model_a_mask.float() + self.masked_token_factor * corr_model_b_mask.float()
            token_weights_b = corr_model_b_mask.float() + self.masked_token_factor * corr_model_a_mask.float()

            # if self.flip_mask_for_first_turn:
            #     # Always learn from B's initial tokens.
            #     mask = (torch.cumsum(corr_model_a_mask, dim=1) == 0)
            #     token_weights[mask] = 1.0
            #     # Never learn from A's initial tokens.
            #     mask = (torch.cumsum(corr_model_b_mask, dim=1) == 0)
            #     token_weights[mask] = 0.0

            nll_losses_a = -(corr_logprobs_a * token_weights_a).sum(1) / token_weights_a.sum(1)

            mean_entropy = -corr_logprobs_a.sum(1).mean()

            del corr_logprobs_a

            if self.model.train_model_b:
                nll_losses_b = -(corr_logprobs_b * token_weights_b).sum(1) / token_weights_b.sum(1)
                losses = (nll_losses_a + nll_losses_b) / 2.0
                del corr_logprobs_b
            else:
                nll_losses_b = torch.empty(0, device=device)
                losses = nll_losses_a

            # Average over all pairs.
            # NB: Since effective batch sizes are different due to correctness filtering, data points in different batches get different weights. Maybe renorm?
            loss = losses.mean()

        else:
            print(f"~~~~~~~~~~~~~~~~~~~ [Rank {rank}] no correct completions – calling _forward with dummy data to avoid deadlock", flush=True)

            # Use real token IDs from the current batch to avoid translation table lookup issues
            dummy_prompt_ids      = orig_prompt_ids_row_0
            dummy_prompt_mask     = orig_prompt_mask_row_0
            dummy_completion_ids  = torch.ones((1, 1), device=device, dtype=torch.long)
            dummy_completion_mask = torch.ones((1, 1), device=device, dtype=torch.long)

            # Call _forward with dummy data to keep distributed training synchronized
            dummy_logprobs_a, dummy_logprobs_b = self._forward(model,
                                                               dummy_prompt_ids,
                                                               dummy_prompt_mask,
                                                               dummy_completion_ids,
                                                               dummy_completion_mask)
            
            # Use the dummy logprobs to create a loss that involves model parameters but evaluates to zero.
            # This ensures proper gradient computation and DDP sync.
            dummy_loss = dummy_logprobs_a.sum() * 0.0
            if dummy_logprobs_b is not None:
                dummy_loss += dummy_logprobs_b.sum() * 0.0
            loss = dummy_loss

            # Set up empty tensors for logging
            dummy = torch.empty(0, device=device)
            nll_losses_a    = dummy
            nll_losses_b    = dummy
            mean_entropy    = dummy

        #######################################################################

        print("================================")
        print(f"[Rank {rank}] num correct", valid_mask.sum(), flush=True)
        print(f"[Rank {rank}] nll_losses_a", nll_losses_a, flush=True)
        if self.model.train_model_b:
            print(f"[Rank {rank}] nll_losses_b", nll_losses_b, flush=True)
        print("================================")

        # Log everything
        # if self.state.global_step == 0:
        #     self._init_wandb_logs(langs)

        self.stats["objective/entropy"].append(self._gather_and_avg(mean_entropy))

        self.stats["val/completion_length"].append(self._gather_and_avg(completion_length.float()))
        self.stats["val/contain_eos_token"].append(self._gather_and_avg(contain_eos_token.float()))
        self.stats["val/contains_guillemets"].append(self._gather_and_avg(contain_guillemets))

        self.stats["val/latin_first_token"].append(self._gather_and_avg(latin_first_token))
        self.stats["val/cyrillic_first_token"].append(self._gather_and_avg(cyrillic_first_token))
        self.stats["val/number_first_token"].append(self._gather_and_avg(number_first_token))
        self.stats["val/other_first_token"].append(self._gather_and_avg(other_first_token))

        self.stats["val/fraction_latin_a"].append(self._gather_and_avg(fraction_latin_a))
        self.stats["val/fraction_cyrillic_a"].append(self._gather_and_avg(fraction_cyrillic_a))
        self.stats["val/fraction_number_a"].append(self._gather_and_avg(fraction_number_a))
        self.stats["val/fraction_other_a"].append(self._gather_and_avg(fraction_other_a))

        self.stats["val/fraction_latin_b"].append(self._gather_and_avg(fraction_latin_b))
        self.stats["val/fraction_cyrillic_b"].append(self._gather_and_avg(fraction_cyrillic_b))
        self.stats["val/fraction_number_b"].append(self._gather_and_avg(fraction_number_b))
        self.stats["val/fraction_other_b"].append(self._gather_and_avg(fraction_other_b))

        for lang in langs:
            lang_prob = lang_prob_tensors[lang]
            self.stats[f"val/lang_prob_{lang}"].append(self._gather_and_avg(lang_prob))

        for token, fractions in substituted_token_fractions_a.items():
            self.stats[f"val/substituted_token_fraction_a_{token}"].append(self._gather_and_avg(fractions))

        for token, fractions in substituted_token_fractions_b.items():
            self.stats[f"val/substituted_token_fraction_b_{token}"].append(self._gather_and_avg(fractions))

        self.stats["val/fraction_correct"].append(self._gather_and_avg(correct))
        self.stats["val/fraction_ties"].append(self._gather_and_avg(tie_mask.float()))
        self.stats["val/empty_batch"].append(self._gather_and_avg(torch.tensor(valid_batch_size == 0, device=device, dtype=torch.float)))
        self.stats["val/fraction_both_correct"].append(self._gather_and_avg(both_correct))
        self.stats["val/fraction_both_incorrect"].append(self._gather_and_avg(both_incorrect))

        self.stats["train/nll_loss_a"].append(self._gather_and_avg(nll_losses_a))
        if self.model.train_model_b:
            self.stats["train/nll_loss_b"].append(self._gather_and_avg(nll_losses_b))

        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
        ):
            empty_cache()

        kwargs = {}

        # For LOMO optimizers you need to explicitly use the learnign rate
        if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            kwargs["learning_rate"] = self._get_learning_rate()

        # if self.use_apex:
        #     with amp.scale_loss(loss, self.optimizer) as scaled_loss:
        #         scaled_loss.backward()
        # else:
        self.accelerator.backward(loss, **kwargs)

        print(f"[Rank {rank}] update done", flush=True)

        # Make sure all bulky objects are deleted.
        del corr_prompt_ids, corr_prompt_mask, corr_completion_ids, corr_completion_mask
        del corr_model_a_mask, corr_model_b_mask
        del mean_entropy, contain_eos_token
        torch.cuda.empty_cache()

        return loss.detach() / self.args.gradient_accumulation_steps


    def _gather_and_avg(self, tensor: torch.Tensor) -> float:
        t = tensor.detach().float().reshape(-1)
        local_sum   = t.sum()
        local_count = t.new_tensor(t.numel(), dtype=torch.float32)

        packed = torch.stack([local_sum, local_count])
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)

        total_sum, total_count = packed
        return (total_sum / total_count).item() if total_count > 0 else float("nan")


    # This is just a hack to force the logged stats into a certain order in the WandB UI.
    # (Doesn't seem to work, though.)
    def _init_wandb_logs(self, langs):
        keys = \
        ["train/nll_loss_a"] \
        + (["train/nll_loss_b"] if self.model.train_model_b else []) \
        + [
            "val/fraction_correct",
            "val/completion_length",
            "val/contain_eos_token",
            "val/contains_guillemets",
        ] \
        + [f"val/lang_prob_{lang}" for lang in langs] \
        + [
            "val/latin_first_token",
            "val/cyrillic_first_token",
            "val/number_first_token",
            "val/other_first_token",
            "val/fraction_latin_a",
            "val/fraction_cyrillic_a",
            "val/fraction_number_a",
            "val/fraction_other_a",
            "val/fraction_latin_b",
            "val/fraction_cyrillic_b",
            "val/fraction_number_b",
            "val/fraction_other_b",
            "val/empty_batch",
            "val/fraction_ties",
            "val/fraction_both_correct",
            "val/fraction_both_incorrect",
        ]

        for key in keys:
            self.log({key: float('nan')})


def run_training():
    # Maybe this helps with OOM errors...
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # Maybe this helps with debugging...
    os.environ["TORCH_USE_CUDA_DSA"] = "1"
    ############ DEBUG ONLY (this brings GPU utlization down to 70% and slows evrything down):
    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    parser = TrlParser((MyOnlineDPOConfig, TandemModelConfig))
    training_args, model_args = parser.parse_args_and_config()
    ######### Turned off by Bob.
    # training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}

    model_kwargs = dict(
        attn_implementation=training_args.attn_implementation,
        torch_dtype=training_args.torch_dtype if training_args.torch_dtype in ["auto", None] else getattr(torch, training_args.torch_dtype),
        use_cache=False if training_args.gradient_checkpointing else True,
        low_cpu_mem_usage=True if not strtobool(os.environ.get("ACCELERATE_USE_DEEPSPEED", "false")) else None,  # Reduces memory usage on CPU for loading the model
        # device_map=get_kbit_device_map() if quantization_config is not None else None,
    )

    if training_args.load_in_4bit:
        model_kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=model_kwargs['torch_dtype'],
            bnb_4bit_quant_storage=model_kwargs['torch_dtype'],
        )

    peft_config = get_peft_config(training_args) if training_args.use_peft else None

    print(f'Model parameters {model_args}')
    print(f'Training/evaluation parameters {training_args}')

    tandem_model = TandemModel(model_args, **model_kwargs)

    tokenizer = tandem_model.tokenizer

    dataset = load_dataset("gsm8k", "main", split="train")

    dataset = dataset.map(lambda example: {"prompt": example["question"]}, remove_columns=["question"])

    train_dataset = dataset

    prompt_to_answer = { sample["prompt"]: extract_numerical_answer_gsm8k(sample["answer"]) for sample in dataset }

    judge = GSM8KCorrectnessJudge(prompt_to_answer)

    trainer = MyOnlineDPOTrainer(
        model=tandem_model,
        judge=judge,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.masked_token_factor = training_args.masked_token_factor
    trainer.flip_mask_for_first_turn = training_args.flip_mask_for_first_turn

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_new_tokens, do_sample=True, temperature=training_args.temperature
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    if isinstance(tandem_model, PeftModel):
        print("LoRA check:")
        print(f"    * PEFT config: {tandem_model.peft_config}")
        def print_trainable_params(model):
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            print(f"    * Trainable params: {trainable} / {total} ({100 * trainable / total:.2f}%)")
        print_trainable_params(tandem_model)

    if getattr(training_args, "resume_from_checkpoint", None):
        print(f"~~~~~~~~ Resuming from checkpoint: {training_args.resume_from_checkpoint}")
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    else:
        print("~~~~~~~~ Starting training from scratch")
        trainer.train()
    
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    run_training()
