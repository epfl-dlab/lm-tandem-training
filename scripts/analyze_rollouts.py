#!/usr/bin/env python
"""
Analyse Tandem-roll-out JSONL logs.

The script computes, per example, several binary / continuous features and
correlates them with `reward` (exact-match 0/1):

    – has_chevron           … 1 if generated text contains "<<" or ">>"
    – prop_model_a          … share of generation tokens emitted by model-A
    – model_hashes_is_a     … 1 if the token "####" was emitted by model-A
    – model_ans1_is_a       … 1 if the *first* token after "####" was by A
    – … you can easily add more features in `extract_features`.

Pearson r, p-value and conditional means are reported.
"""

import argparse, json, re, sys
from pathlib import Path
from typing import Dict, List, Any, Tuple, NamedTuple

import pandas as pd
from scipy import stats
import numpy as np
from scipy.stats import chi2_contingency, pointbiserialr
import statsmodels.api as sm
import statsmodels.formula.api as smf
import csv
import hashlib
import warnings
try:
    from statsmodels.formula.api import mixedlm      # optional
except ImportError:                                  # statsmodels not installed
    mixedlm = None

CHEVRON_RE = re.compile(r"<<|>>")
ARITH_OP_RE = re.compile(r"[=+\-*/]")               # crude arithmetic-token test
DIGIT_RE     = re.compile(r"\d+")                   # for answer_seen_before
CYRILLIC_RE  = re.compile(r"[\u0400-\u04FF]")       # detect any Cyrillic code-point

class _Corr(NamedTuple):
    r:  float   # association coefficient
    p:  float   # two-sided p-value
    m0: float   # mean(feature) when reward == 0
    m1: float   # mean(feature) when reward == 1


# --------------------------------------------------------------------------- #
# helpers for the statistical approaches
# --------------------------------------------------------------------------- #
def _flat_logit(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Approach 1: one logistic regression on all roll-outs.

    • try the standard MLE first;
    • if the information matrix is singular or perfect separation occurs,
      refit with L1–penalisation which always converges.
    """
    formula = "reward ~ " + " + ".join(feat_cols)
    try:
        mdl = smf.logit(formula, data=df).fit(disp=False)
    except (np.linalg.LinAlgError):
        # ── fallback: drop constant cols and use L1-regularised Logit ──
        X = sm.add_constant(df[feat_cols], has_constant='add')
        X = X.loc[:, X.nunique() > 1]        # remove zero-variance columns
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            mdl = (sm.Logit(df["reward"], X, missing='drop')
                     .fit_regularized(method='l1', alpha=1.0, disp=False))

    return (mdl.summary2().tables[1]
            .reset_index()
            .rename(columns={"index": "param"}))     

def _per_problem_logit(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Approach 2: separate logistic model inside every problem. Robust against separation / overflow."""
    records = []

    for pid, sub in df.groupby("problem_id"):
        if sub["reward"].nunique() < 2:
            continue                                    # need both classes

        X = sm.add_constant(sub[feat_cols], has_constant='add')
        X = X.loc[:, X.nunique() > 1]                  # drop constant cols

        try:
            # use L2-regularised fit – avoids perfect-separation blow-ups
            mdl = sm.Logit(sub["reward"], X, missing='drop') \
                     .fit_regularized(method='l1', alpha=1.0, disp=False)
            coefs = mdl.params.to_dict()
        except Exception:                              # any failure → NaNs
            coefs = {c: np.nan for c in X.columns}

        coefs["problem_id"] = pid
        records.append(coefs)

    return (pd.DataFrame(records)
              .set_index("problem_id")
              .sort_index()
              .reset_index())

# --------------------------------------------------------------------------- #
# feature extraction helpers
# --------------------------------------------------------------------------- #

def extract_features(rec: Dict[str, Any]) -> Dict[str, Any]:

    tokens = rec["tokens"]
    gen_text = rec.get("generated_text", "")
    reward: int        = rec["reward"]

    print(f"tokens: " + "".join(t["tok"] for t in tokens))

    model_hashes_is_a            = None
    #model_ans1_is_a              = None
    #majority_answer_model_is_a   = None
    prop_answer_tokens_from_a    = None
    avg_margin_a                 = None
    expr_count_a = expr_count_b  = 0
    answer_seen_before           = None

    # derive a stable problem_id from the question / prompt text
    q_text = rec.get("question") or rec.get("prompt")
    if q_text:
        # first 20 hex chars of SHA-1 → 80-bit identifier, human-readable length
        problem_id = hashlib.sha1(q_text.strip().encode("utf-8")).hexdigest()[:20]
    else:                     
        raise ValueError("no question/prompt text found in record")
    rollout_id = rec.get("rollout_id")
    gen_hash = hashlib.sha1(gen_text.strip().encode("utf-8")).hexdigest()

    model_flags = [t["model"] for t in tokens]          # "a" | "b"
    toks        = [t["tok"]   for t in tokens]
    n_tokens    = len(tokens)

    gen_len_chars  = len(gen_text)

    # ------------------------------------------------------------------ #
    # 2) token counts & participation
    num_a_tokens = sum(1 for m in model_flags if m == "a")
    num_b_tokens = n_tokens - num_a_tokens
    share_a      = num_a_tokens / n_tokens if n_tokens else 0.0

    # ------------------------------------------------------------------ #
    # 2a) Share among model-A tokens
    num_a_cyrillic = sum(
        1 for tok, m in zip(toks, model_flags)
        if m == "a" and CYRILLIC_RE.search(tok)
    )
    num_a_guillemets = sum(
        1 for tok, m in zip(toks, model_flags)
        if m == "a" and CHEVRON_RE.search(tok)
    )
    prop_a_cyrillic = (num_a_cyrillic / num_a_tokens) if num_a_tokens else None
    prop_a_guillemets = (num_a_guillemets / num_a_tokens) if num_a_tokens else None

    # ------------------------------------------------------------------ #
    # 3) switching statistics
    a2b = b2a = 0
    first_switch_idx = None
    for i, (prev, cur) in enumerate(zip(model_flags, model_flags[1:]), 1):
        if prev != cur:
            if first_switch_idx is None:
                first_switch_idx = i
            if prev == "a":
                a2b += 1
            else:
                b2a += 1
    first_switch_frac = (first_switch_idx / n_tokens) if first_switch_idx is not None else None

    # longest consecutive streaks
    max_streak_a = max_streak_b = cur_streak = 0
    cur_model = None
    for m in model_flags:
        if m == cur_model:
            cur_streak += 1
        else:
            if cur_model == "a":
                max_streak_a = max(max_streak_a, cur_streak)
            elif cur_model == "b":
                max_streak_b = max(max_streak_b, cur_streak)
            cur_model = m
            cur_streak = 1
    # tail streak
    if cur_model == "a":
        max_streak_a = max(max_streak_a, cur_streak)
    elif cur_model == "b":
        max_streak_b = max(max_streak_b, cur_streak)

    # ------------------------------------------------------------------ #
    # 4) confidence margins
    margins_a = []
    for t in tokens:
        tk = t.get("topk", [])
        if len(tk) >= 2:
            margin = tk[0]["logit"] - tk[1]["logit"]
            if t["model"] == "a":
                margins_a.append(margin)
    avg_margin_a = sum(margins_a) / len(margins_a) if margins_a else None

    # ------------------------------------------------------------------ #
    # 5) arithmetic-expression counts
    expr_count_a = expr_count_b = expr_count_joint = 0
    # find '=' tokens as anchor for an expression (cheap heuristic)
    for idx, tok in enumerate(toks):
        if tok != "=":
            continue
        # gather contiguous tokens around '=' until whitespace/newline/####/punct
        left = right = idx
        while left - 1 >= 0 and not toks[left - 1] in {"\n", "####"}:
            if ARITH_OP_RE.search(toks[left - 1]):
                left -= 1
            else:
                left -= 1
                if toks[left] in {",", ".", ";"}:
                    left += 1
                    break
        while right + 1 < n_tokens and not toks[right + 1] in {"\n", "####"}:
            if ARITH_OP_RE.search(toks[right + 1]):
                right += 1
            else:
                right += 1
                if toks[right] in {",", ".", ";"}:
                    right -= 1
                    break
        expr_models = set(model_flags[left:right + 1])
        if expr_models == {"a"}:
            expr_count_a += 1
        elif expr_models == {"b"}:
            expr_count_b += 1
        else:
            expr_count_joint += 1

    # ------------------------------------------------------------------ #
    # 6) separator & answer-related features
    model_hashes_is_a = None
    model_a_starts_ans   = None
    #majority_answer_model_is_a = None
    prop_answer_tokens_from_a  = None
    answer_seen_before         = None
    try:
        idx_hash = toks.index("####")
        model_hashes_is_a = int(model_flags[idx_hash] == "a")

        # first answer token
        if idx_hash + 1 < n_tokens:
            model_a_starts_ans = int(model_flags[idx_hash + 1] == "a")

        # answer-section dominance
        answer_models = model_flags[idx_hash + 1:]
        if answer_models:
            n_a_after = sum(1 for m in answer_models if m == "a")
            prop_answer_tokens_from_a = n_a_after / len(answer_models)
            #majority_answer_model_is_a = int(prop_answer_tokens_from_a > 0.5)

        # answer_seen_before
        answer_val = rec.get("pred_num")
        if answer_val is not None:
            ans_str = str(int(answer_val)) if float(answer_val).is_integer() else str(answer_val)
            pre_answer_text = gen_text.split("####")[0]
            answer_seen_before = int(ans_str in pre_answer_text)
    except ValueError:
        pass  # no "####"

    # ------------------------------------------------------------------ #
    # 7) first token source
    first_tok_is_a = int(model_flags[0] == "a") if n_tokens else None

    # ------------------------------------------------------------------ #
    # return all features
    return {
        "problem_id":                 problem_id, 
        "problem_id_orig":           rec.get("problem_id"),
        "rollout_id":                rollout_id,
        "gen_hash":                   gen_hash,
        "reward":                     reward,
        #"gen_len_chars":              gen_len_chars,
        #"has_chevron":                has_chevron,
        #"num_chevrons":               num_chevrons,
        "num_a_tokens":               num_a_tokens,
        #"num_b_tokens":               num_b_tokens,
        "prop_model_a":               share_a,
        #"prop_a_cyrillic":            prop_a_cyrillic,     
        "prop_a_guillemets":            prop_a_guillemets,     
        "num_switches_a2b":           a2b,
        #"num_switches_b2a":           b2a,
        "first_switch_idx":           first_switch_idx,
        "first_switch_frac":          first_switch_frac,
        "max_streak_a":               max_streak_a,
        "max_streak_b":               max_streak_b,
        "first_tok_is_a":             first_tok_is_a,
        "model_hashes_is_a":          model_hashes_is_a,
        "model_a_starts_ans":         model_a_starts_ans,
        "avg_margin_a":               avg_margin_a,
        #"avg_margin_b":               avg_margin_b,
        "expr_count_a":               expr_count_a,
        "expr_count_b":               expr_count_b,
        #"expr_count_joint":           expr_count_joint,
        #"majority_answer_model_is_a": majority_answer_model_is_a,
        "prop_answer_tokens_from_a":  prop_answer_tokens_from_a,
        "answer_seen_before":         answer_seen_before,
    }

def corr_and_means(df: pd.DataFrame, feat: str) -> _Corr:
    """
    With binary reward (0/1) choose an appropriate association measure:
        – binary feature  → ϕ-coefficient  (== Pearson on two binaries)
        – numeric feature → point-biserial correlation
    Returns (r, p-value, mean@reward0, mean@reward1)
    """
    sub = df.dropna(subset=[feat])
    if sub.empty or sub[feat].nunique() <= 1:
        return _Corr(float("nan"), float("nan"),
                     float("nan"), float("nan"))

    is_feature_binary = set(sub[feat].unique()) <= {0, 1}

    try:
        if is_feature_binary:                                 # 2 × 2 table
            # need both reward levels present
            if sub["reward"].nunique() < 2:
                raise ValueError("reward has single level")
            tbl = (pd.crosstab(sub[feat], sub["reward"])
                     .reindex(index=[0, 1], columns=[0, 1], fill_value=0))
            chi2, p, _, _ = chi2_contingency(tbl, correction=False)
            r = (chi2 / tbl.values.sum()) ** 0.5             # ϕ
        else:                                                 # numeric → binary
            if sub["reward"].nunique() < 2:
                raise ValueError("reward has single level")
            r, p = pointbiserialr(sub["reward"], sub[feat])
    except ValueError:
        r, p = float("nan"), float("nan")

    m0 = sub.loc[sub["reward"] == 0, feat].mean()
    m1 = sub.loc[sub["reward"] == 1, feat].mean()
    return _Corr(r, p, m0, m1)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+",
                    help="one or more *.jsonl files from tandem_rollouts")
    ap.add_argument("--stub",
                    help=("file-name stub – if given, the script writes three "
                          "CSV files:\n"
                          "  <stub>_rollouts.csv      … roll-out-level statistics\n"
                          "  <stub>_per_problem_r.csv … within-problem r table\n"
                          "  <stub>_hlm.csv           … hierarchical linear model"))
    args = ap.parse_args()

    rows: list[dict] = []                             

    for path in args.jsonl:
        with Path(path).open() as f:
            for line in f:
                rec   = json.loads(line)
                feats = extract_features(rec)
                rows.append(feats)

    if not rows:
        print("No records found, aborting.")
        sys.exit(1)

    df = pd.DataFrame(rows)

    feature_cols = [c for c in df.columns if c not in {"reward", "problem_id", "gen_hash"}]

    # flag multicollinearity
    print(np.linalg.cond(df[feature_cols].dropna()))
    const_cols = [c for c in feature_cols if df[c].nunique(dropna=True) == 1]
    print("zero-variance predictors:", const_cols)  

    # check for duplicate generations
    dup_counts = (
        df.groupby(["problem_id", "gen_hash"])
          .size()
          .reset_index(name="n")
          .query("n > 1")
    )
    if not dup_counts.empty:
        total_dup_rows = int(dup_counts["n"].sum() - len(dup_counts))
        print(f"\nDUPLICATE generations detected: {total_dup_rows} extra rows")
        print(dup_counts.head(20).to_string(index=False))
    else:
        print("\nNo duplicate generations found.")
    
    # ------------------------------------------------------------------ #
    # Approach 1 : flat logistic regression
    # ------------------------------------------------------------------ #
    flat_tbl = _flat_logit(df, feature_cols)
    print("\nFlat logistic regression (all roll-outs, no hierarchy)")
    print("--------------------------------------------------------------")
    print(flat_tbl.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("--------------------------------------------------------------")

    # ------------------------------------------------------------------ #
    # Approach 2 : per-problem logistic regressions
    # ------------------------------------------------------------------ #
    per_prob_tbl = _per_problem_logit(df, feature_cols)
    print("\nPer-problem logistic coefficients (one row per problem_id)")
    print("--------------------------------------------------------------")
    print(per_prob_tbl.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("--------------------------------------------------------------")

    # ------------------------------------------------------------------ #
    # Approach 3 : hierarchical / mixed-effects model
    # ------------------------------------------------------------------ #
    formula = "reward ~ " + " + ".join(feature_cols)
    # hlm_mdl = mixedlm(formula,
    #                 data=df,
    #                 groups=df["problem_id"],
    #                 family=sm.families.Binomial(),
    #                 missing='drop').fit(method="lbfgs", maxiter=100)

    # keep only the rows the GLM can use ------------------------------- #
    model_vars = ["reward", *feature_cols]
    df_glm     = df.dropna(subset=model_vars).copy()

    if df_glm.empty:
        print("\nMixed-effects GLM skipped – no complete cases available.")
        hlm_mdl = None
    else:
        print(f"\nHLM/cluster-robust GLM: fitting on {len(df_glm)} of {len(df)} rows (missing rows dropped)")
        hlm_mdl = (
            smf.glm(formula,
                    data=df_glm,
                    family=sm.families.Binomial())
            .fit(cov_type="cluster",
                 cov_kwds={"groups": df_glm["problem_id"]})
        )

    # ---------- CSV outputs -------------------------------- #
    if args.stub:
        # 1) flat model
        flat_tbl.to_csv(f"{args.stub}_flat_logit.csv",index=False, float_format="%.4g")

        # 2) per-problem models
        per_prob_tbl.to_csv(f"{args.stub}_per_problem_logit.csv",index=False, float_format="%.4g")

        # 3) hierarchical / mixed-effects model with all features
        (hlm_mdl.summary2().tables[1]
                .reset_index()
                .rename(columns={"index": "param"})
                .to_csv(f"{args.stub}_hlm.csv",index=False, float_format="%.4g"))
        
        # save dataframe to tidy csv
        df.to_csv(f"{args.stub}_tidy_df.csv", index=False, float_format="%.4g")


def test():
    # test the feature extraction
    with open("data/test.json") as f:
        for line in f:
            rec = json.loads(line)
            print(extract_features(rec))
            break

if __name__ == "__main__":
    main()