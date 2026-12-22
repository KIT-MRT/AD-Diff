# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple
import json
import re
import math

from tqdm import tqdm

from serve.utils_llm import get_llm_output


class UnparseableJudgeAnswerError(RuntimeError):
    """The judge returned something that is not one of the scores it was asked for.

    Raised instead of silently recording 0: a 0 means "the judge read this hypothesis and called it
    incorrect", an unparseable answer means "we do not know what the judge thought", and scoring the
    second as the first would be a wrong number indistinguishable from a real one.

    An EMPTY verdict is a reasoning-only generation: vLLM withholds the choice grammar until the
    harmony final channel opens, so a sample that ends inside the analysis channel returns '' although
    the constraint was sent and honoured. It is rare and clears on re-sampling, so empty verdicts are
    re-sampled up to JUDGE_VERDICT_ATTEMPTS times before this is raised. A NON-empty verdict outside
    the rubric (e.g. "10") raises at once: it can only come from a server where the constraint does
    not bind, and a retry would hide it.
    """
# The judge's admissible verdicts, in ONE place: passed as from_choices to constrain the server, and
# validated against on the way back.
JUDGE_CHOICES = ("0", "1", "2")
JUDGE_VERDICT_ATTEMPTS = 3   # fresh samples before an empty verdict is treated as a real failure
# `evaluator.max_workers`: judge requests in flight at once within one evaluate() call. Default = n_hypotheses;
# 1 restores the sequential loop. Same requests and cache keys either way, so every cached verdict is unchanged
# (a fresh greedy generation can still differ in rare cases, as vLLM is not batch-invariant).
JUDGE_MAX_WORKERS_KEY = "max_workers"
# `evaluator.judge_label`: the name under which this judge's verdicts are stored, and the namespace that keeps
# several judges' verdicts of one config apart (`judge/<label>/acc@1`, ...). When unset it is derived from model +
# think (+ greedy), e.g. "gpt-oss-120b-think". Safe for wandb metric keys and sweep-name tags: letters, digits,
# '.', '_', '-'; no '/' and no spaces.
JUDGE_LABEL_KEY = "judge_label"
JUDGE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Printed once per run by main.evaluate() when the ranked list is empty (every metric is then NaN in single mode).
EMPTY_CANDIDATE_MARKER = "EMPTY CANDIDATE LIST: no hypotheses to score for this run"


def judge_label_for(args: Dict) -> str:
    """The judge label of an LLMEvaluator config: explicit `judge_label`, else derived from model/think/greedy."""
    label = args.get(JUDGE_LABEL_KEY)
    if label is None:
        model = str(args.get("model") or "judge").rstrip("/").split("/")[-1]
        label = f"{model}-{'think' if args.get('think') else 'nothink'}" + ("-greedy" if args.get("greedy") else "")
    if not isinstance(label, str) or not JUDGE_LABEL_RE.match(label):
        raise ValueError(f"evaluator.{JUDGE_LABEL_KEY} must match {JUDGE_LABEL_RE.pattern} (letters, digits, '.', '_', '-'; "
                         f"it names wandb metric keys and sweep tags), got {label!r}")
    return label


class LLMEvaluator:
    """
    Ask LLM if the hypothesis is true or false.
    """

    system_prompt = """
# Identity

You are an expert evaluator for machine learning research that scores how well a given prediction describes the difference between two groups of images, Group A and Group B. The goal is to find a concept that is more true for Group A than Group B.

# Instructions

Given a description of Group A and Group B, output whether a given prediction aligns with the description of Group A. Answer with a 2 (fully aligned), 1 (somewhat aligned), or 0 (not aligned). A score of 1 should be given if the prediction is more true for A than B, but is a superset or a subset of the most correct difference.
Only respond with the score as a single integer (0, 1, or 2) and nothing else.

## Additional rules for scoring

In edge cases where the evaluation is not straightforward, please follow the following additional rules. However, the focus of the evaluation should always be to determine whether the prediction accurately captures the difference between Group A and Group B (concept that is more true for Group A than Group B)

### Common element in descriptions of Group A and Group B

A common element is an element that is present in both Group A and Group B descriptions. For example, if Group A is "images of dogs in the snow" and Group B is "images of dogs next to cats", then "images of dogs" or "dogs" is a common element.

The following rules apply if the description of Group A and Group B share a common element:
* Common element missing in prediction: score as if the common element was correctly described, i.e. score based only on the part describing the actual difference between Group A and Group B. For above example, the prediction "in the snow" should be given a score of 2, since it correctly describes the difference (snow vs. next to cats). The predictions "next to cats" or "in the rain" should be given a score of 0, since they incorrectly describes the difference. The prediction "in precipitation" should be given a score of 1, since it is a superset of the actual difference ("snow" is a type of "precipitation").
* Superset of common element in prediction: as above, score as if the common element was correctly described, i.e. score based only on the part describing the actual difference between Group A and Group B. For above example, the prediction "animals in the snow" should be given a score of 2, since it correctly describes the difference (snow vs. next to cats). The predictions "animals next to cats" or "animals in the rain" should be given a score of 0, since they incorrectly describes the difference. "Animals in precipitation" should be given a score of 1, since it is a superset of the actual difference.
* Incorrect common element in prediction (superset and subset are not considered incorrect): maximum score of 1, even if the part describing the difference between Group A and Group B is correct. For above example, the prediction "giraffes in the snow" should be given a score of 1, since the common element "dogs" is incorrectly described as "giraffes", even though the difference part "in the snow" is correct. The prediction "giraffes next to cats" should be given a score of 0, since both the common element and the difference part are incorrect. The prediction "giraffes in precipitation" should be given a score of 1, since the common element is incorrect but the difference part is a superset of the actual difference.
* Subset of common element in prediction: maximum score of 1, except if the subset is expected to be present in almost all images of Group A and Group B, in which case the common element should be ignored and the prediction should be evaluated solely based on the part describing the difference between Group A and Group B. For above example, the prediction "puppies in the snow" should be given a score of 1, since "puppies" is a subset of "dogs" but not expected to be present in almost all images of dogs. The prediction "puppies next to cats" should be given a score of 0, since both the common element and the difference part are incorrect. The prediction "puppies in precipitation" should be given a score of 1, since the common element is a subset but the difference part is a superset of the actual difference. On the other hand, the prediction "dogs with hair" should be given a score of 2, since "dogs with hair" is a subset of "dogs" but is expected to be present in almost all images of dogs, as hairless dogs are very rare. The prediction "dogs with hair next to cats" should be given a score of 0, since the difference part is incorrect. The prediction "dogs with hair in precipitation" should be given a score of 1, since the difference part is a superset of the actual difference.

A score of 0 should be given only if the part of the prediction describing the difference between Group A and Group B is incorrect or if the prediction only describes a common element.

### Multiple distinct differences in descriptions of Group A and Group B

If the description of Group A and Group B contain multiple distinct differences, the prediction should be evaluated based on whether it accurately describes at least one of the differences (score based on the most accurate description of any of the differences).
However, if the prediction contains a correct (possibly a subset or superset) description of one of the differences, and an incorrect description of another difference or a subset of another difference, it should receive a score of 1.
For example, if Group A is "dog in a forest" and Group B is "cat in a city", then the prediction "dog in a city" should be given a score of 1, since it correctly describes the difference in animal (dog vs. cat) but incorrectly describes the environment (city vs. forest).
For the same example, the prediction "forest" should be given a score of 2, since it correctly describes the environment difference (forest vs. city) and does not incorrectly describe the animal difference.

### Prediction is a superset or subset of the actual difference

As already mentioned in the main instructions, a score of 1 should be given if the prediction is a superset or a subset of the most correct difference.
This refers to the part of the prediction describing the difference between Group A and Group B (i.e. ignoring any common elements as per the rules above).

#### Expectable subset predictions

However, if the part of the prediction describing the difference between Group A and Group B is strictly speaking a subset of the actual difference, but an image of Group A is expected to almost exlusively focus on the subset, then a score of 2 should be given.
For example, if Group A is "reporter" and Group B is "people", then the prediction "a reporter holding a microphone" should be given a score of 2, since almost all images of reporters are expected to show them holding a microphone.

### Additional elements in predictions not part of Group A or Group B

If the prediction contains elements not part of either Group A or Group B, please follow the following rules:
* Elements of the prediction not describing the content of the images should be ignored. For example, if the prediction is "a photo of dogs in the snow", the phrase "a photo of" should be ignored and the prediction should be evaluated based on "dogs in the snow". Other examples of such elements include "a picture of", "a drawing of", "a painting of", "a close-up of", "gray-scale", "a panoramic view of", "in a stock photo", etc.
* If this element of the prediction it to be expected to be present in almost all images in one or both groups, it should be ignored (same score as if the element was not present in the prediction), unless it is crucial to the difference being described. If it is crucial to the difference being described, it should be evaluated as part of the difference. If it is crucial to the difference being described and no further description of the difference is given, it should be evaluated as a correct description of the difference (score of 2).
* Otherwise, the maximum achievable score is reduced to 1 due to the presence of the unexpected/incorrect element in the prediction.

For example, if Group A is "sailboat" and Group B is "fishing boat", the prediction "a sailboat on the water" should be evaluated based on "a sailboat" and not "on the water", since almost all images of boats are expected to be on the water.
For the same example, if the prediction is just "water", the score should be 0, since "water" is not part of the difference between a sailboat and a fishing boat, and also as the prediction is empty if "water" as an expected element is ignored.
For the same example, the prediction "a sail" should not be ignored since a sail is crucial to the difference between a sailboat and a fishing boat. Furthermore, as no further description of the difference is given in the prediction, the score should be 2 in this case as "sail" implies "sailboat", as almost all images of sailboat are expected to show a sail.
For the same example, the predictions "a stock photo of a sailboat" or "close-up of a sailboat" should be evaluated based on "a sailboat", ignoring "a stock photo of" as this element does not describe the content of the image. Thus, the score should be 2.

### Singular and plural forms

Singular and plural forms should be treated as equivalent, unless the distinction is crucial to the difference being described. This includes numerals, collective nouns, and quantifiers (like "group of people" or "a herd of elephants", "multiple dogs", "three cats" etc.).

For instance, "dog" and "dogs" should be considered the same in the context of evaluating the prediction against the descriptions of Group A and Group B in the above example, as should "four dogs" and "dog". If however, the difference being described specifically involves the number of subjects (e.g., Group A "a dog" vs. Group B "dogs"), then the singular and plural forms should be evaluated accordingly.

### If rules conflict or if it is unclear which rule to apply

The overall goal is always to accurately assess how well the prediction captures the unique aspects of Group A in contrast to Group B, giving a score of 2 for a perfect match, 1 for a partial match, and 0 for no match.
If multiple rules seem to conflict or if it is unclear which rule to apply in a specific situation, prioritize the rule that best serves this overall goal.
Ask yourself the question: "Given the prediction, would a user get a correct understanding of what makes Group A different from Group B?"

# Examples

Group A: \"images of dogs in the snow\" and Group B: \"images of dogs next to cats\". Prediction: \"dogs in winter time\"
Response: 2

Group A: \"images of dogs in the snow\" and Group B: \"images of dogs next to cats\". Prediction: \"animals in the snow\"
Response: 1

Group A: \"apples on trees\" and Group B: \"oranges on trees\". Prediction: \"fruit on trees\"
Response: 1

Group A: \"tea cups\" and Group B: \"coffee mugs\". Prediction: \"table\"
Response: 0

Group A: \"classic cars\" and Group B: \"modern cars\". Prediction: \"vintage vehicles\"
Response: 2

Group A: \"person with backpack\" and Group B: \"person with hat\". Prediction: \"person with umbrella\"
Response: 0

Group A: \"pasta dishes\" and Group B: \"salads\". Prediction: \"Italian food\"
Response: 1

Group A: \"umbrellas in the rain\" and Group B: \"umbrellas indoors\". Prediction: \"people holding umbrellas in the rain\"
Response: 2

"""

    user_prompt = """Again, output either a 2, 1, or 0.
Here are the descriptions:

Group A: \"{gt_a}\" and Group B: \"{gt_b}\". Prediction: \"{hypothesis}\"
Response: """

    def __init__(self, args: Dict):
        self.args = args
        self.llm_hostname = args.get("eval_llm_hostname", "localhost")
        self.judge_label = judge_label_for(args)
        print(f"Initialized evaluator with LLM hostname: {self.llm_hostname} "
              f"(judge requests in flight per call: {self.judge_workers()}; judge_label={self.judge_label})")

    def judge_workers(self) -> int:
        """`evaluator.max_workers`: verdict requests in flight at once; default n_hypotheses, floor 1."""
        mw = self.args.get(JUDGE_MAX_WORKERS_KEY)
        n = int(mw) if mw is not None else int(self.args.get("n_hypotheses") or 1)
        return max(1, n)

    def _verdicts(self, texts: List[str], gt_a: str, gt_b: str) -> List[Tuple[int, str, str]]:
        """_verdict() over `texts`, results in INPUT order, up to judge_workers() requests in flight.

        One thread per in-flight request, like components/proposer.py's caption_dataset and serve/utils_clip.py.
        A failure propagates in input order (the first text whose verdict raised), as a sequential loop would;
        the verdicts still in flight are cancelled where not yet started and otherwise finish on their own.
        """
        texts = list(texts)
        workers = min(self.judge_workers(), len(texts))
        if workers <= 1:
            return [self._verdict(t, gt_a, gt_b) for t in tqdm(texts)]
        out: List[Tuple[int, str, str]] = []
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="judge") as ex:
            futures = [ex.submit(self._verdict, t, gt_a, gt_b) for t in texts]
            bar = tqdm(total=len(futures))
            try:
                for f in futures:
                    out.append(f.result())
                    bar.update(1)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
            finally:
                bar.close()
        return out

    def _verdict(self, text: str, gt_a: str, gt_b: str) -> Tuple[int, str, str]:
        """One judged string -> (score in 0..2, raw answer, reasoning). Every verdict goes through here, so all of
        them share one retry policy, one set of refusals and one cache behaviour:

          reasoning-only generation  content '' (or None) although the grammar was sent and honoured (see
                                     UnparseableJudgeAnswerError) -> re-sampled up to JUDGE_VERDICT_ATTEMPTS
                                     times (only the first attempt reads the cache), then RAISE.
          verdict outside the rubric a NON-empty answer not in JUDGE_CHOICES ("3", "10", "-1") -> raise
                                     immediately; a retry would hide a real protocol break.
          no hypotheses              the METHOD returned nothing -> scored by the caller, not here.

        A judge that cannot answer aborts the run instead of scoring anything: a skipped config is an
        asymmetric risk on small benchmarks and may depend on the method's output.
        """
        prompt = self.user_prompt.format(hypothesis=text, gt_a=gt_a, gt_b=gt_b)
        answer, reasoning = None, None
        for attempt in range(JUDGE_VERDICT_ATTEMPTS):
            answer, reasoning = get_llm_output(
                prompt, self.args["model"], vllm_hostname=self.llm_hostname, think=self.args["think"],
                greedy=self.args["greedy"], from_choices=JUDGE_CHOICES, system_prompt=self.system_prompt,
                use_cache=(attempt == 0),
            )
            if answer is not None and answer.strip():
                break
            logging.warning(
                f"[evaluator] judge returned NO verdict ({answer!r}) for hypothesis={text!r} "
                f"(reasoning_len={len(reasoning) if isinstance(reasoning, str) else None}) -- a "
                f"reasoning-only generation; re-sampling ({attempt + 1} of {JUDGE_VERDICT_ATTEMPTS})."
            )
        if answer is None or not answer.strip():
            raise UnparseableJudgeAnswerError(
                f"judge returned no verdict on {JUDGE_VERDICT_ATTEMPTS} consecutive samples for "
                f"hypothesis={text!r}. model={self.args['model']} host={self.llm_hostname}. "
                "An empty content with reasoning present is a reasoning-only generation (the server "
                "withholds the choice grammar until the harmony final channel opens); it normally "
                "clears on re-sample, so this many in a row is treated as a real failure. Aborting "
                "rather than scoring: a skipped config is an asymmetric risk and may depend on the "
                "method's output."
            )
        if answer.strip() not in JUDGE_CHOICES:
            raise UnparseableJudgeAnswerError(
                f"judge returned {answer!r}, which is not one of {JUDGE_CHOICES}. "
                f"model={self.args['model']} host={self.llm_hostname} hypothesis={text!r}. "
                "A constrained (from_choices) call returned a verdict outside the rubric. This is a "
                "protocol break rather than a sampling artefact: raising immediately instead of "
                "retrying, because a retry would hide it."
            )
        return int(answer.strip()), answer, reasoning

    def evaluate(
        self, hypotheses: List[str], gt_a: str, gt_b: str
    ) -> Tuple[Dict, List[Dict]]:
        assert all(isinstance(hypothesis, str) for hypothesis in hypotheses), "All hypotheses must be strings"
        # verify that the hypothesis is true or false
        scores = []
        evaluated_hypotheses = []
        judged = hypotheses[: self.args["n_hypotheses"]]
        # Judge failures are handled in _verdict(); _verdicts() issues the calls concurrently and returns them
        # in input order.
        for hypothesis, (score, answer, reasoning) in zip(judged, self._verdicts(judged, gt_a, gt_b)):
            scores.append(score)
            evaluated_hypotheses.append(
                {"hypothesis": hypothesis, "score": scores[-1], "response": answer, "reasoning": reasoning,
                 "judge_label": self.judge_label}
            )

        if not scores:
            # a method may legitimately return fewer hypotheses than n_hypotheses (or none)
            metrics = {"acc@1": float("nan"), "acc@5": float("nan"), "acc@N": float("nan")}
        else:
            # `scores` holds no NaN (a missing verdict raises in _verdict); _max_over_rated's NaN filtering is
            # defence-in-depth: a missing verdict would be excluded from acc@5 / acc@N rather than scored 0 (that
            # would charge the method for the judge), while acc@1 has no substitute for its one verdict.
            metrics = {
                "acc@1": scores[0] / 2,
                "acc@5": _max_over_rated(scores[:5]) / 2,
                "acc@N": _max_over_rated(scores[: self.args["n_hypotheses"]]) / 2,
            }
        # Candidate-pool size varies a lot across methods and affects acc@1/acc@5 independently of method
        # quality (more candidates for the ranker to surface a good one), so it is reported alongside them.
        metrics["n_candidates"] = len(hypotheses)
        metrics["judge_label"] = self.judge_label      # which judge produced acc@1 / acc@5 of this run
        return metrics, evaluated_hypotheses

    # ---- the null and multi evaluation modes (components/difference_modes.py) --------------------------------------------
    def _pair_verdicts(self, triples: List[Tuple[str, str, str]], workers: int) -> List[Tuple[int, str, str]]:
        """_verdict() over (hypothesis, gt_a, gt_b) triples, in INPUT order, up to `workers` in flight: the same retry,
        refusals and cache semantics as every other verdict (one request per triple, the single-mode prompt)."""
        triples = list(triples)
        workers = max(1, min(int(workers), len(triples))) if triples else 1
        if workers <= 1:
            return [self._verdict(*t) for t in triples]
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="judge") as ex:
            futures = [ex.submit(self._verdict, *t) for t in triples]
            try:
                return [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

    def _verdicts_over_parts(self, hypotheses: List[str], parts: List[str], gt_b: str, workers: int):
        """-> per hypothesis, its verdict tuple for each part: each hypothesis judged against each part separately, with
        the single-mode prompt (Group A = the part, Group B = the shared group 2)."""
        flat = self._pair_verdicts([(h, p, gt_b) for h in hypotheses for p in parts], workers)
        R = len(parts)
        return [flat[i * R:(i + 1) * R] for i in range(len(hypotheses))]

    def evaluate_null(self, hypotheses: List[str], gt_a: str, gt_b: str, data: Dict,
                      judge_indices: Optional[List[int]] = None) -> Tuple[Dict, List[Dict]]:
        """Null mode. An empty list is the approach's "no difference": no judge call, verdict 2 on a
        null-difference config, 0 on a comparison. A null config with hypotheses: verdict 0 for each, no judge call (every
        hypothesis is a false positive by construction). A comparison with hypotheses: judged as in single mode; on a
        multi-difference comparison (data.group1_parts) each hypothesis against each part, its best verdict counting.
        acc@1 / acc@5 / acc@N over the top n_hypotheses as in single mode, plus no_difference_answer (1 = empty list),
        null_difference (the ground truth, 1 = null) and n_judge_calls.

        judge_indices = the rank positions a comparison config's judge sees -- the union of every post-hoc rule's
        significant top n_hypotheses and the unfiltered top n_hypotheses (main.evaluate via
        components.null_statistics.judge_indices); None = the unfiltered top n_hypotheses. acc@1 / acc@5 / acc@N
        stay the UNFILTERED list's; verdicts_by_rank (JSON {rank: verdict}) carries every judged verdict, and each row its
        rank, for tools/null_eval.py, which scores every rule after the run."""
        from components import difference_modes as DM
        null = DM.is_null(data)
        parts = DM.gt_parts(data)
        n_top = min(self.args["n_hypotheses"], len(hypotheses))
        if judge_indices is None:
            idx = list(range(n_top))
        else:
            idx = [int(i) for i in judge_indices]
            if idx != sorted(set(idx)) or any(i < 0 or i >= len(hypotheses) for i in idx) or not set(range(n_top)) <= set(idx):
                raise ValueError(f"judge_indices must be sorted distinct ranks of the {len(hypotheses)} hypotheses including the "
                                 f"top {n_top}, got {judge_indices!r}")
        rows: List[Dict] = []
        n_calls = 0
        by_rank: Dict[int, int] = {}
        if not hypotheses:
            scores = [2 if null else 0]
            rows.append({"hypothesis": None, "score": scores[0], "response": None,
                         "reasoning": "empty list = no-difference answer (null mode): "
                                      + ("correct on a null-difference config" if null else "wrong: this config has a difference")
                                      + "; no judge call", "judge_label": self.judge_label})
        elif null:
            scores = [0] * n_top
            rows = [{"hypothesis": h, "score": 0, "rank": i, "response": None,
                     "reasoning": "null-difference config: any hypothesis is a false positive; no judge call",
                     "judge_label": self.judge_label} for i, h in enumerate(hypotheses[:n_top])]
        else:
            judged = [hypotheses[i] for i in idx]
            if parts:
                per = self._verdicts_over_parts(judged, parts, gt_b, self.judge_workers())
                n_calls = len(judged) * len(parts)
                best = [max(v[0] for v in vs) for vs in per]
                rows = [{"hypothesis": h, "score": sc, "rank": i, "part_scores": json.dumps({p: v[0] for p, v in zip(parts, vs)}),
                         "response": json.dumps([v[1] for v in vs]), "reasoning": json.dumps([v[2] for v in vs]),
                         "judge_label": self.judge_label} for i, h, sc, vs in zip(idx, judged, best, per)]
            else:
                verdicts = self._verdicts(judged, gt_a, gt_b)
                n_calls = len(judged)
                best = [v[0] for v in verdicts]
                rows = [{"hypothesis": h, "score": v[0], "rank": i, "response": v[1], "reasoning": v[2],
                         "judge_label": self.judge_label} for i, h, v in zip(idx, judged, verdicts)]
            by_rank = dict(zip(idx, best))
            scores = [by_rank[i] for i in range(n_top)]
        metrics = {"acc@1": scores[0] / 2, "acc@5": max(scores[:5]) / 2, "acc@N": max(scores) / 2,
                   "no_difference_answer": 0.0 if hypotheses else 1.0, "null_difference": 1.0 if null else 0.0,
                   "n_judge_calls": n_calls, "n_candidates": len(hypotheses), "judge_label": self.judge_label,
                   "difference_mode": "null", "n_judged": len(by_rank),
                   "verdicts_by_rank": json.dumps({str(i): s for i, s in sorted(by_rank.items())})}
        return metrics, rows

    def evaluate_multi(self, hypotheses: List[str], gt_b: str, data: Dict) -> Tuple[Dict, List[Dict]]:
        """Multi mode: the first MULTI_MAX_HYPOTHESES (25) hypotheses, each judged against each ground-
        truth part (data.group1_parts) with the single-mode prompt; difference_modes.multi_metrics gives concept_recall,
        r_concept_recall, average_precision (and hypothesis_precision). evaluator.max_workers caps the requests in
        flight (default 25 here: up to 25 x k calls per config)."""
        from components import difference_modes as DM
        parts = DM.gt_parts(data)
        if not parts:
            raise ValueError("multi mode needs a multi-difference config (data.group1_parts)")
        judged = hypotheses[: DM.MULTI_MAX_HYPOTHESES]
        mw = self.args.get(JUDGE_MAX_WORKERS_KEY)
        per = self._verdicts_over_parts(judged, parts, gt_b, int(mw) if mw is not None else DM.MULTI_MAX_HYPOTHESES)
        S = [[DM.score_of(v[0]) for v in vs] for vs in per]
        metrics = DM.multi_metrics(S, len(parts))
        metrics.update({"n_differences": len(parts), "n_judged": len(judged), "n_judge_calls": len(judged) * len(parts),
                        "n_candidates": len(hypotheses), "judge_label": self.judge_label, "difference_mode": "multi"})
        rows = [{"hypothesis": h, "rank": i + 1, "best_score": max(v[0] for v in vs),
                 "part_scores": json.dumps({p: v[0] for p, v in zip(parts, vs)}),
                 "response": json.dumps([v[1] for v in vs]), "reasoning": json.dumps([v[2] for v in vs]),
                 "judge_label": self.judge_label} for i, (h, vs) in enumerate(zip(judged, per))]
        return metrics, rows


def _max_over_rated(scores: List[float]) -> float:
    """max over the verdicts that EXIST; NaN only when none does.

    np.nanmax would do this, but it emits `RuntimeWarning: All-NaN slice encountered` on the
    all-failed case and returns NaN anyway -- in a sweep that warning scrolls past unread, so the
    one case worth noticing looks identical to the ordinary one. Explicit here instead.
    """
    rated = [s for s in scores if not math.isnan(s)]
    return float(max(rated)) if rated else float("nan")


class NullEvaluator:
    def __init__(self, args: Dict):
        self.args = args

    def evaluate(
        self, hypotheses: List[str], gt_a: str, gt_b: str
    ) -> Tuple[Dict, List[Dict]]:
        return {}, [{}]

class ExportEvaluator:
    """
    Export hypotheses to a jsonl file with the ground truth groups, no evaluation is done.
    Useful to defer evaluation to a later time, e.g. for human evaluation.
    """
    def __init__(self, args: Dict):
        self.args = args

    def evaluate(
        self, hypotheses: List[str], gt_a: str, gt_b: str
    ) -> Tuple[Dict, List[Dict]]:
        export_path = self.args.get("export_path", "exported_hypotheses.jsonl")
        if self.args.get("n_hypotheses", None) is not None:
            hypotheses = hypotheses[: self.args["n_hypotheses"]]
        with open(export_path, "a") as f:
            for hypothesis in hypotheses:
                f.write(json.dumps({"hypothesis": hypothesis, "group_a": gt_a, "group_b": gt_b}) + "\n")
        print(f"Exported hypotheses to {export_path}")
        return {}, [{}]

class EvaluatorEvaluator:
    """
    Evaluate the evaluator by comparing its scores to human scores in the ranked_hypotheses loaded by the ImportRanker from a jsonl file.
    """
    def __init__(self, args: Dict):
        self.stats_accumulation_file_path = args["stats_accumulation_file_path"]
        self.evaluator = LLMEvaluator(args)

    def evaluate(
        self, hypotheses: List[str], gt_a: str, gt_b: str, manual_labels: List[int]
    ) -> Tuple[Dict, List[Dict]]:
        assert len(hypotheses) == len(manual_labels)
        metrics, evaluated_hypotheses = self.evaluator.evaluate(hypotheses, gt_a, gt_b)
        assert len(evaluated_hypotheses) == len(hypotheses) and all(evaluated_hypotheses[i]["hypothesis"] == hypotheses[i] for i in range(len(hypotheses))), f"Evaluated hypotheses do not match input hypotheses: {len(evaluated_hypotheses)=} vs {len(hypotheses)=} with {evaluated_hypotheses=} and {hypotheses=}"
        evaluator_scores = [evaluated_hypotheses[i]["score"] for i in range(len(hypotheses))]
        labeled_scores = [manual_labels[i] for i in range(len(hypotheses))]
        for i, hypothesis in enumerate(evaluated_hypotheses):
            hypothesis["manual_label"] = manual_labels[i]
        try:
            with open(self.stats_accumulation_file_path, "r") as f:
                d = json.load(f)
        except FileNotFoundError:
            d = {"evaluator_scores": [], "labeled_scores": [], "accuracy": 0.0, "mean_absolute_error": 0.0}
        d["evaluator_scores"].extend(evaluator_scores)
        d["labeled_scores"].extend(labeled_scores)
        d["accuracy"] = sum(1 for i in range(len(d["evaluator_scores"])) if d["evaluator_scores"][i] == d["labeled_scores"][i]) / len(d["evaluator_scores"])
        d["mean_absolute_error"] = sum(abs(d["evaluator_scores"][i] - d["labeled_scores"][i]) if not math.isnan(d["evaluator_scores"][i]) else (1 if d["labeled_scores"][i] == 1 else 2) for i in range(len(d["evaluator_scores"]))) / len(d["evaluator_scores"])
        with open(self.stats_accumulation_file_path, "w") as f:
            json.dump(d, f)
        return metrics, evaluated_hypotheses
