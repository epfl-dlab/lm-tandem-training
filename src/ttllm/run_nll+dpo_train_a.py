"""
Usage:

accelerate launch \
    --num_processes 2 \
    src/ttllm/run_nll+dpo_train_a.py \
    --config configs/settings_nll+dpo_neuralmagic-russian.yaml
"""

from collections import defaultdict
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


# ROLLOUTS_PER_PROMPT = 2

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
    initial_davidson_tie_param: float = 0.0
    lr_davidson_tie_param: float = 0.1
    loss_weight_for_ties: float = 1.0
    nll_loss_weight: float = None
    dpo_loss_weight: float = None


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

            ############ DEBUGGING
            # reward1 = 0.0 if "<<" in c1 or ">>" in c1 else 1.0
            # reward2 = 0.0 if "<<" in c2 or ">>" in c2 else 1.0

            results.append((reward1, reward2))
      
            # print(f"Prompt: {prompt}")
            # print(f"Completion 1: {c1}")
            # print(f"Completion 2: {c2}")
            # print(f"Reward 1: {reward1}")
            # print(f"Reward 2: {reward2}")
            # print(f"Rank: {results[-1]}")
            # print("-" * 50)

        return results


class MyOnlineDPOTrainer(OnlineDPOTrainer):
    def __init__(
        self,
        model: Union[PreTrainedModel, nn.Module],
        **kwargs
    ) -> None:
        super().__init__(model, **kwargs)
        self.stats["val/fraction_correct"] = []
        self.stats["val/fraction_ties"] = []
        self.stats["val/fraction_both_correct"] = []
        self.stats["val/fraction_both_incorrect"] = []
        self.stats["val/completion_length"] = []
        self.stats["val/contains_guillemets"] = []
        self.stats["val/fraction_noncyrillic_a"] = []
        self.stats["val/fraction_noncyrillic_b"] = []
        self.stats["val/lang_prob_sr"] = []
        self.stats["val/lang_prob_ru"] = []
        self.stats["val/lang_prob_mk"] = []
        self.stats["val/nll_loss"] = []
        self.stats["val/dpo_loss"] = []
        self.stats["val/empty_batch"] = []
        
        # self.stats["params/davidson_tie_param"] = []
        # self.stats["val/predicted_tie_prob"] = []
        # self.stats["train/non_tie_loss"] = []
        # self.stats["train/non_tie_dpo_loss"] = []
        # self.stats["train/non_tie_nll_loss_correct"] = []
        self.my_step = 0
        self.forbidden_noncyrillic_tokens = get_forbidden_noncyrillic_tokens(self.model.tokenizer)
        self.davidson_tie_param = None    # set in run_training()
        self.loss_weight_for_ties = None  # set in run_training()
        self.nll_loss_weight = None       # set in run_training()
        self.dpo_loss_weight = None       # set in run_training()
        self._fasttext_model = fasttext.load_model("lid.176.bin")

        if not hasattr(self, "is_encoder_decoder"):
            cfg = getattr(self.model, "config", None)
            self.is_encoder_decoder = bool(getattr(cfg, "is_encoder_decoder", False))


    def detect_cyrillic_languages(self, text):
        """
        Detect the language distribution in a given text using FastText.
        Note: this requires a patch in .venv/lib/python3.10/site-packages/fasttext/FastText.py:
        Change the last row of `predict()` from
        `return labels, np.array(probs, copy=False)`
        to
        `return labels, np.asarray(probs)`
        """
        # Split the text into words
        words = text.strip().replace('\n', ' ').split()
        if not words:
            return []

        cyrillic_re = re.compile(r'[\u0400-\u04FF]')   # basic Cyrillic block

        # Calculate language distribution for each word
        word_distributions = []
        for word in words:
            # Discard words that do not contain Cyrillic characters.
            if cyrillic_re.search(word) is not None:
                labels, probs = self._fasttext_model.predict(word, k=-1)
                word_distributions.append({label.replace('__label__', ''): prob for label, prob in zip(labels, probs)})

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

        return avg_distribution


    def _generate(self, model, prompts):
        print(f"[Rank {self.accelerator.process_index}] _generate on {self.accelerator.device}", flush=True)

        eos_token_id = self.processing_class.eos_token_id
        pad_token_id = self.processing_class.pad_token_id

        log_traces = False

        # Apply chat template and tokenize the input. We do this on-the-fly to enable the use of reward models and
        # policies with different tokenizers / chat templates.
        inputs = [{"prompt": prompt} for prompt in prompts]
        # inputs = [maybe_apply_chat_template(x, self.processing_class) for x in inputs]
        inputs = [self.tokenize_row(x, self.is_encoder_decoder, self.processing_class) for x in inputs]
        inputs = self.data_collator(inputs)

        # Preallocate the random values used for deciding whether A or B goes next.
        random_value_lists = [[random.random() for _ in range(self.generation_config.max_new_tokens)] for _ in range(len(prompts))]

        inputs = self._prepare_inputs(inputs)

        # Duplicate all the inputs, since we want to sample 2 completions per prompt.
        prompt_ids = inputs["prompt_input_ids"].repeat(2, 1)
        prompt_mask = inputs["prompt_attention_mask"].repeat(2, 1)
        random_value_lists_repeated = []
        for _ in range(2):
            random_value_lists_repeated.extend(copy.deepcopy(random_value_lists))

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

        # Only consider non-padding tokens as generated by model A.
        model_a_mask = (outputs.model_a_mask & completion_mask.bool()).long()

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
        print(f"[Rank {self.accelerator.process_index}] _forward on {self.accelerator.device}", flush=True)

        def remove_column(matrix: torch.Tensor, col: int):
            return torch.cat((matrix[:, :col], matrix[:, col + 1:]), dim=1)

        # Get the number of tokens to truncate from prompt
        # NB: since model.forward() wraps the prompt into the prefix (e.g., including few-shot demos, the actual
        # prompt length inside model.forward() might be larger than self.max_length).
        ##### POTENTIAL ISSUE!!!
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
        logprobs_a = torch.take_along_dim(logits_a.log_softmax(dim=-1), completion_ids.unsqueeze(-1), dim=2).squeeze(-1)

        if self.model.train_model_b:
            logits_b = remove_column(output_b.logits, split_marker_position)
            logits_b = logits_b[:, prompt_ids.size(1) - 1 : -1]
            logprobs_b = torch.take_along_dim(logits_b.log_softmax(dim=-1), completion_ids.unsqueeze(-1), dim=2).squeeze(-1)
            return logprobs_a, logprobs_b
        else:
            return logprobs_a


    def training_step(
        self, model: nn.Module, inputs: dict[str, Union[torch.Tensor, Any]], num_items_in_batch: Optional[int] = None
    ) -> torch.Tensor:
        # print(f"[Rank {self.accelerator.process_index}] training_step on {self.accelerator.device}", flush=True)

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
        # This results in 2*batch_size completions.
        prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask = self._generate(model, prompts)
        t_gen = time.perf_counter() - t0
        print(f"[Rank {rank}] _generate() took {t_gen:.2f}s", flush=True)

        # Dummy to iterate faster: prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask as all ones.
        # prompt_ids = torch.ones((batch_size * 2, 100), device=self.accelerator.device, dtype=torch.long)
        # prompt_mask = torch.ones((batch_size * 2, 100), device=self.accelerator.device, dtype=torch.long)
        # completion_ids = torch.ones((batch_size * 2, 256), device=self.accelerator.device, dtype=torch.long)
        # completion_mask = torch.ones((batch_size * 2, 256), device=self.accelerator.device, dtype=torch.long)
        # model_a_mask = torch.ones((batch_size * 2, 256), device=self.accelerator.device, dtype=torch.long)
        # correct_mask = torch.ones((batch_size * 2,), device=self.accelerator.device, dtype=torch.long)

        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

        print("================================", flush=True)
        print(f"Rank: {rank}", flush=True)
        print(f"Step: {self.my_step}", flush=True)
        print(f"Prompts ({prompt_ids.shape}): {prompts}", flush=True)
        print(f"Completions ({completion_ids.shape}): {completions}", flush=True)

        pair_scores = self.judge.judge(prompts, list(zip(completions[:batch_size], completions[batch_size:])))

        device = prompt_ids.device

        # print(f"Prompt IDs: {prompt_ids}")
        # print(f"Prompt Mask: {prompt_mask}")
        # print(f"Completion IDs: {completion_ids}")
        # print(f"Completion Mask: {completion_mask}")
        # print(f"Model A Mask: {model_a_mask}")
        # print(f"Completions: {completions}")
        # print(f"Pair Scores: {pair_scores}")

        model_b_mask = (~model_a_mask.bool() & completion_mask.bool()).long()

        # Store for each rollout whether it is correct or not.
        first_correct_mask  = torch.tensor([ps[0] == 1 for ps in pair_scores], device=device)
        second_correct_mask = torch.tensor([ps[1] == 1 for ps in pair_scores], device=device)
        correct_mask = torch.cat((first_correct_mask, second_correct_mask), dim=0)
        # Solutions where both A and B have at least one token in both rollouts.
        both_models_mask = (model_a_mask.sum(dim=1) > 0) & (model_b_mask.sum(dim=1) > 0)
        both_models_mask = both_models_mask[:batch_size] & both_models_mask[batch_size:]
        # Solutions that are part of a tie.
        correct_tie_mask   = torch.tensor([ps[0] == 1 and ps[1] == 1 for ps in pair_scores], device=device)
        incorrect_tie_mask = torch.tensor([ps[0] == 0 and ps[1] == 0 for ps in pair_scores], device=device)
        tie_mask = correct_tie_mask | incorrect_tie_mask

        #############################################################
        # print("\nBEFORE:")
        # print("\n".join(map(str, zip(prompts + prompts, completions, correct_mask.tolist()))), flush=True)
        #############################################################

        ####### TODO: if not doing DPO, then we shouldn't use the tie_mask to filter out rollouts.
        valid_mask = (both_models_mask & ~tie_mask).repeat(2)
        valid_batch_size = int(valid_mask.sum().item() // 2)

        # Convert ranks to a True/False mask (True means first rollout is better).
        # This will choose an arbitrary one for ties, but ties will be discarded later.
        chosen_mask = torch.tensor([ps[0] == 1 for ps in pair_scores], device=device)
        batch_range = torch.arange(batch_size, device=device)
        chosen_indices   = batch_range + (~chosen_mask * batch_size)
        rejected_indices = batch_range + ( chosen_mask * batch_size)

        # Indices for permuting tensors so the first half is the chosen examples and the second half the rejected examples.
        # (cr = chosen and rejected)
        cr_indices = torch.cat((chosen_indices, rejected_indices), dim=0)

        #########################################################################
        # BEGIN: Compute stats for later logging
        #########################################################################
        contain_eos_token = torch.any(completion_ids == self.processing_class.eos_token_id, dim=-1)
        completion_length = completion_mask.sum(dim=1)
        correct = torch.tensor([0.5 * sum(ps) for ps in pair_scores], device=device)
        contain_guillemets = torch.tensor(["<<" in completion or ">>" in completion for completion in completions], device=device).float()

        # Count for each row in completion_ids what fraction of tokens are non-Cyrillic
        forbidden_tokens_tensor = torch.tensor(self.forbidden_noncyrillic_tokens, device=completion_ids.device)
        non_cyrillic_mask = torch.isin(completion_ids, forbidden_tokens_tensor)
        non_cyrillic_mask_a = non_cyrillic_mask.float() * model_a_mask
        non_cyrillic_mask_b = non_cyrillic_mask.float() * model_b_mask
        fraction_noncyrillic_a = non_cyrillic_mask_a.sum(dim=1) / model_a_mask.sum(dim=1)
        fraction_noncyrillic_b = non_cyrillic_mask_b.sum(dim=1) / model_b_mask.sum(dim=1)

        # NB: This is a micro-average over words, not a macro-average over prompts.
        # Could be broken into A and B.
        lang_probs = self.detect_cyrillic_languages(" ".join(completions))
        lang_prob_sr = torch.tensor(lang_probs.get("sr", 0.0), device=device)
        lang_prob_ru = torch.tensor(lang_probs.get("ru", 0.0), device=device)
        lang_prob_mk = torch.tensor(lang_probs.get("mk", 0.0), device=device)
        #########################################################################
        # END: Compute stats for later logging
        #########################################################################

        # Swap pairs (so correct always comes first) and discard invalid rollouts.
        valid_prompt_ids      = prompt_ids[cr_indices][valid_mask]
        valid_prompt_mask     = prompt_mask[cr_indices][valid_mask]
        valid_completion_ids  = completion_ids[cr_indices][valid_mask]
        valid_completion_mask = completion_mask[cr_indices][valid_mask]
        valid_model_a_mask    = model_a_mask[cr_indices][valid_mask]
        # valid_model_b_mask    = model_b_mask[cr_indices][valid_mask]
        valid_correct_mask    = correct_mask[cr_indices][valid_mask]
        del prompt_ids, prompt_mask, completion_ids, completion_mask, model_a_mask, model_b_mask

        ######################################
        # def dec(completion_ids):
        #     return self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print("\nAFTER:")
        # print("\n".join(map(str, zip(dec(valid_prompt_ids), dec(valid_completion_ids), valid_correct_mask.tolist()))), flush=True)
        ######################################

        if valid_batch_size > 0:
            # Model A.
            logprobs_a = self._forward(model, valid_prompt_ids, valid_prompt_mask, valid_completion_ids, valid_completion_mask)
            # Ref models.
            with torch.no_grad():
                with self.model.disable_adapter():
                    ref_logprobs_a = self._forward(self.model, valid_prompt_ids, valid_prompt_mask, valid_completion_ids, valid_completion_mask)

            # Mask out the padding tokens and model_b tokens (recall that model_a_mask already masks out padding tokens).
            token_mask = valid_model_a_mask

            logprobs_sum = (logprobs_a * token_mask).sum(dim=1)
            ref_logprobs_sum = (ref_logprobs_a * token_mask).sum(dim=1)

            # Split the chosen and rejected examples
            chosen_logprobs_sum, rejected_logprobs_sum = torch.split(logprobs_sum, valid_batch_size)
            chosen_ref_logprobs_sum, rejected_ref_logprobs_sum = torch.split(ref_logprobs_sum, valid_batch_size)

            # Compute DPO loss on pairs.
            chosen_rewards = self.beta * (chosen_logprobs_sum - chosen_ref_logprobs_sum).unsqueeze(1)
            rejected_rewards = self.beta * (rejected_logprobs_sum - rejected_ref_logprobs_sum).unsqueeze(1)
            # tie_rewards = self.davidson_tie_param + (chosen_rewards + rejected_rewards) / 2
            all_rewards = torch.cat((chosen_rewards, rejected_rewards), dim=1)
            all_logsoftmax = F.log_softmax(all_rewards, dim=1)
            chosen_logsoftmax = all_logsoftmax[:, 0]
            dpo_losses__SOFTMAX = -chosen_logsoftmax
            # tie_logsoftmax = all_logsoftmax[:, 2]
            # predicted_tie_prob = torch.exp(tie_logsoftmax)
            # dpo_losses = torch.where(tie_mask, -self.loss_weight_for_ties * tie_logsoftmax, -chosen_logsoftmax)



            #############################
            pi_logratios = chosen_logprobs_sum - rejected_logprobs_sum
            ref_logratios = chosen_ref_logprobs_sum - rejected_ref_logprobs_sum
            logits = pi_logratios - ref_logratios
            dpo_losses = -F.logsigmoid(self.beta * logits)
            print(f"[Rank {rank}]\nSIGMOID: {dpo_losses}\nSOFTMAX: {dpo_losses__SOFTMAX}", flush=True)
            #############################



            # Compute NLL loss on chosen examples.
            chosen_lengths = token_mask.sum(dim=1)[:valid_batch_size]
            nll_losses = -chosen_logprobs_sum / chosen_lengths

            losses = (  self.dpo_loss_weight * dpo_losses
                      + self.nll_loss_weight * nll_losses)

            ############## TODO: since effective batch sizes are different due to correctness filtering, data points in different batches get different weights. Renorm!
            loss = losses.mean()

            kl = logprobs_a - ref_logprobs_a
            mean_kl = kl.sum(1).mean()
            non_score_reward = (-self.beta * kl).sum(1)
            mean_non_score_reward = non_score_reward.mean()
            mean_entropy = -logprobs_a.sum(1).mean()
            chosen_rewards = self.beta * (chosen_logprobs_sum - chosen_ref_logprobs_sum)
            rejected_rewards = self.beta * (rejected_logprobs_sum - rejected_ref_logprobs_sum)
            accuracy = chosen_rewards > rejected_rewards

        else:
            if self.accelerator.process_index == 0:
                print(f"~~~~~~~~~~~~~~~~~~~ [Rank {rank}] no correct completions – skipping _forward()", flush=True)

            # zero = torch.tensor(0.0, device=device)
            # dummy = torch.tensor(float("nan"), device=device)
            dummy = torch.empty(0, device=device)
            chosen_logprobs_sum         = dummy
            chosen_ref_logprobs_sum     = dummy
            rejected_logprobs_sum       = dummy
            rejected_ref_logprobs_sum   = dummy
            dpo_losses                  = dummy
            nll_losses                  = dummy
            logprobs_a                  = dummy
            ref_logprobs_a              = dummy
            mean_kl                     = dummy
            mean_non_score_reward       = dummy
            mean_entropy                = dummy
            chosen_rewards              = dummy
            rejected_rewards            = dummy
            accuracy                    = dummy

            # Zero scalar keeps the graph valid and synchronizes gradients.
            loss = torch.tensor(0.0, device=device, requires_grad=True)


        ########### These are useful to look at for debugging!!!
        print("================================", flush=True)
        # print(f"[Rank {rank}] correct_mask", correct_mask, flush=True)
        # print(f"[Rank {rank}] corr_logprobs_sum", corr_logprobs_sum, flush=True)
        # print(f"[Rank {rank}] chosen_lengths", chosen_lengths, flush=True)
        print(f"[Rank {rank}] num correct", correct_mask.sum(), flush=True)
        print(f"[Rank {rank}] num non-ties", (~tie_mask).sum(), flush=True)
        print(f"[Rank {rank}] dpo_losses", dpo_losses, flush=True)
        print(f"[Rank {rank}] nll_losses", nll_losses, flush=True)
        print(f"[Rank {rank}] loss", loss, flush=True)
        print("================================", flush=True)
        ###################################################

        # Log everything
        self.stats["val/completion_length"].append(self._gather_and_avg(completion_length))
        self.stats["val/contain_eos_token"].append(self._gather_and_avg(contain_eos_token))

        self.stats["logps/chosen"].append(self._gather_and_avg(chosen_logprobs_sum))
        self.stats["logps/rejected"].append(self._gather_and_avg(rejected_logprobs_sum))

        self.stats["objective/kl"].append(self._gather_and_avg(mean_kl))
        self.stats["objective/non_score_reward"].append(self._gather_and_avg(mean_non_score_reward))
        self.stats["objective/entropy"].append(self._gather_and_avg(mean_entropy))

        gathered_chosen_rewards = self._gather_and_avg(chosen_rewards)
        gathered_rejected_rewards = self._gather_and_avg(rejected_rewards)
        self.stats["rewards/chosen"].append(gathered_chosen_rewards)
        self.stats["rewards/rejected"].append(gathered_rejected_rewards)
        self.stats["rewards/margins"].append(gathered_chosen_rewards - gathered_rejected_rewards)
        self.stats["rewards/accuracies"].append(self._gather_and_avg(accuracy))
        self.stats["beta"].append(self.beta)

        # Added by Bob:
        self.stats["val/fraction_correct"].append(self._gather_and_avg(correct))
        self.stats["val/contains_guillemets"].append(self._gather_and_avg(contain_guillemets))
        self.stats["val/fraction_noncyrillic_a"].append(self._gather_and_avg(fraction_noncyrillic_a))
        self.stats["val/fraction_noncyrillic_b"].append(self._gather_and_avg(fraction_noncyrillic_b))
        self.stats["val/lang_prob_sr"].append(self._gather_and_avg(lang_prob_sr))
        self.stats["val/lang_prob_ru"].append(self._gather_and_avg(lang_prob_ru))
        self.stats["val/lang_prob_mk"].append(self._gather_and_avg(lang_prob_mk))
        self.stats["val/fraction_ties"].append(self._gather_and_avg(tie_mask))
        self.stats["val/empty_batch"].append(self._gather_and_avg(torch.tensor(valid_batch_size == 0, device=device, dtype=torch.float)))
        self.stats["val/fraction_both_correct"].append(self._gather_and_avg(correct_tie_mask))
        self.stats["val/fraction_both_incorrect"].append(self._gather_and_avg(incorrect_tie_mask))
        # self.stats["params/davidson_tie_param"].append(self.davidson_tie_param.item())
        # self.stats["val/predicted_tie_prob"].append(self.accelerator.gather_for_metrics(predicted_tie_prob).mean().item())
        self.stats["val/dpo_loss"].append(self._gather_and_avg(dpo_losses))
        self.stats["val/nll_loss"].append(self._gather_and_avg(nll_losses))

        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
        ):
            empty_cache()

        kwargs = {}

        # For LOMO optimizers you need to explicitly use the learnign rate
        if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            kwargs["learning_rate"] = self._get_learning_rate()

        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training

        if self.use_apex:
            with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            # self.accelerator.backward(loss, **kwargs)
            scaled_loss = loss / self.args.gradient_accumulation_steps
            self.accelerator.backward(scaled_loss, **kwargs)

        print(f"[Rank {rank}] update done", flush=True)

        ######## TODO: make sure all bulky objects are deleted.
        del valid_prompt_ids, valid_prompt_mask, valid_completion_ids, valid_completion_mask
        # del corr_logprobs, corr_ref_logprobs, kl, non_score_reward,
        del mean_entropy, contain_eos_token
        torch.cuda.empty_cache()

        return loss.detach() / self.args.gradient_accumulation_steps


    # def _gather_and_avg(self, tensor: torch.Tensor) -> float:
    #     tensor = tensor.float()
    #     print(f"[Rank {self.accelerator.process_index}] _gather_and_avg on {self.accelerator.device}. Tensor shape: {tensor.shape}", flush=True)
    #     # To avoid stalling collectives, pad all to the same size.
    #     padded = self.accelerator.pad_across_processes(tensor, dim=0, pad_index=float("nan"))
    #     gathered = self.accelerator.gather_for_metrics(padded)
    #     if self.accelerator.process_index == 0:
    #         gathered = gathered.cpu()
    #     value = torch.nanmean(gathered).item()
    #     del gathered
    #     return value

    # def _gather_and_avg(self, tensor: torch.Tensor) -> float:
    #     t = tensor.float().reshape(-1)            # 1-D for simple counting

    #     isnan       = torch.isnan(t)
    #     local_sum   = torch.where(isnan, 0.0, t).sum()
    #     local_count = (~isnan).sum().float()      # number of finite elements

    #     packed = torch.stack([local_sum, local_count])   # shape (2,)
    #     gathered = self.accelerator.gather_for_metrics(packed)  # shape (world*2,)
    #     gathered = gathered.view(-1, 2)

    #     total_sum   = gathered[:, 0].sum()
    #     total_count = gathered[:, 1].sum()

    #     return (total_sum / total_count).item() if total_count > 0 else float("nan")

    def _gather_and_avg(self, tensor: torch.Tensor) -> float:
        t = tensor.detach().float().reshape(-1)
        local_sum   = t.sum()
        local_count = t.new_tensor(t.numel(), dtype=torch.float32)

        packed = torch.stack([local_sum, local_count])
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)

        total_sum, total_count = packed
        return (total_sum / total_count).item() if total_count > 0 else float("nan")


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

    # train_dataset = dataset.select(range(0, 1000))
    # eval_dataset = dataset.select(range(1000, 2000))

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

    trainer.loss_weight_for_ties = training_args.loss_weight_for_ties
    trainer.nll_loss_weight = training_args.nll_loss_weight
    trainer.dpo_loss_weight = training_args.dpo_loss_weight

    trainer.create_optimizer()

    # Add the tie weight parameter for the Davidson extenstion of Bradley-Terry.
    if training_args.loss_weight_for_ties != 0:
        davidson_tie_param = nn.Parameter(torch.tensor(training_args.initial_davidson_tie_param, requires_grad=True))
        trainer.optimizer.add_param_group({
            "params": [davidson_tie_param],
            "lr": training_args.lr_davidson_tie_param
        })
        trainer.davidson_tie_param = davidson_tie_param
    # No training required if we don't use the Davidson extension of Bradley-Terry.
    else:
        trainer.davidson_tie_param = torch.tensor(-1e9, requires_grad=False)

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
    # test_judge()
    run_training()
