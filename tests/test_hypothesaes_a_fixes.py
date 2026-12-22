"""Three robustness properties of the HypotheSAEs adapter:
  1. the image annotator's answer is constrained to start with Yes/No (structured_output regex, enforced by the vLLM
     server) and parsed tolerantly (parse_yes_no), so few answers end up "unparseable -> No";
  2. the fidelity record in the proposer's logs is a LIST of uniform records (wandb's Table refuses dicts keyed by
     candidate text), and main.py's _logs_table falls back to JSON text for nested cells whose shape differs between rows;
  3. upstream get_local_embeddings takes max_tokens_per_batch: batches formed longest-first under a token budget, so long
     captions next to a VLM holding most of the GPU do not run out of memory (the adapter passes 16384 by default).
Run: python tests/test_hypothesaes_a_fixes.py   (CPU only, no model, no server)
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import hypothesaes.adiff_proposer as AP  # noqa: E402
import hypothesaes.embedding as E  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- 1. parse_yes_no ------------------------------------------------------------------------------------------------------
P = AP.parse_yes_no
check("plain answers", P("Yes") == 1 and P("No") == 0 and P("yes.") == 1 and P("No, the image shows a bus.") == 0)
check("markdown, quotes, brackets and an echoed lead are stripped; the first word decides",
      P("**Yes** -- a hard hat is visible") == 1 and P('"No"') == 0 and P("Output: Yes") == 1 and P("Answer: no, nothing") == 0
      and P("**Output:** \"Yes, the person wears a vest\"") == 1 and P("(No)") == 0)
check("a leading explanation, an empty answer, a near-word or None are unparseable (-> None, counted, scored as No downstream)",
      P("The image shows a cyclist, so yes") is None and P("") is None and P(None) is None and P("Yesterday it rained") is None
      and P("Nope") is None)
check("a </think> block is skipped like upstream's parse_completion", P("<think>hmm</think>\nNo") == 0)
check("the annotator's structured output constrains the FIRST word to Yes/No and leaves the explanation free",
      AP.IMAGE_ANNOTATION_STRUCTURED_OUTPUT == {"regex": r"(Yes|No)[\s\S]*"})
import re  # noqa: E402

rx = re.compile(AP.IMAGE_ANNOTATION_STRUCTURED_OUTPUT["regex"])
check("...the regex accepts 'Yes', 'No.', 'Yes, because ...' and rejects an explanation-first answer",
      all(rx.fullmatch(t) for t in ("Yes", "No.", "Yes, because the vest is orange", "No\nthe image is dark"))
      and not rx.fullmatch("The image shows a bus, so No"))

# ---- 2. token_budget_batches ----------------------------------------------------------------------------------------------
B = E.token_budget_batches
check("max_tokens None: fixed batches in input order, as upstream", B([5, 5, 5, 5, 5], 2, None) == [[0, 1], [2, 3], [4]])
b = B([100, 10, 1000, 10, 100, 10], 128, 1000)
check("a budget: longest first, (len + 1) x longest <= budget; a single text that fills the budget forms a batch alone",
      b[0] == [2] and sorted(sum(b, [])) == [0, 1, 2, 3, 4, 5] and all(len(x) * max(100 if i in (0, 4) else 10 if i in (1, 3, 5) else 1000 for i in x) <= 1000 for x in b))
check("...a text longer than the budget is still embedded (batch of one)", B([5000, 5], 128, 1000) == [[0], [1]])
check("...batch_size still caps a batch of short texts", all(len(x) <= 3 for x in B([1] * 10, 3, 10 ** 6)) and len(B([1] * 10, 3, 10 ** 6)) == 4)
check("...the arithmetic: 16384 tokens hold 16 texts of 1024 or 64 of 256", len(B([1024] * 16, 128, 16384)) == 1 and len(B([256] * 64, 128, 16384)) == 1
      and len(B([1024] * 17, 128, 16384)) == 2)


# ---- 3. get_local_embeddings with the budget: the encode calls' batch shapes -----------------------------------------------
class _Tok:
    def __call__(self, texts, add_special_tokens=True, truncation=True, max_length=8192):
        return {"input_ids": [list(range(min(max_length, len(t.split()) + 2))) for t in texts]}   # words + 2 specials


class _FakeST:
    max_seq_length = 8192
    calls = []

    def __init__(self, model, device=None, **kw):
        self.tokenizer = _Tok()

    def encode(self, batch, **kw):
        _FakeST.calls.append((len(batch), kw.get("batch_size")))
        return np.ones((len(batch), 4), dtype=np.float32)


texts = ["w " * 1000, "x " * 1000, "a " * 10, "b " * 10, "c " * 10, "y " * 500]      # distinct (get_local_embeddings returns a dict)
_real = E.SentenceTransformer
E.SentenceTransformer = _FakeST
try:
    _FakeST.calls.clear()
    out = E.get_local_embeddings(texts, model="fake/model", batch_size=128, show_progress=False, cache_name=None)
    check("without the budget: one encode call of all 6 texts at batch_size 128 (upstream's loop)",
          _FakeST.calls == [(6, 128)] and set(out) == set(texts))
    _FakeST.calls.clear()
    out = E.get_local_embeddings(texts, model="fake/model", batch_size=128, show_progress=False, cache_name=None, max_tokens_per_batch=1100)
    check("with a 1100-token budget: the two 1002-token texts alone, then the 502 one with room for one 12-token text, then the rest; "
          "every text embedded once; encode's batch_size is the batch's length",
          [n for n, _ in _FakeST.calls] == [1, 1, 2, 2] and all(n == bs for n, bs in _FakeST.calls) and set(out) == set(texts) and len(out) == 6)
    _FakeST.calls.clear()
    E.get_local_embeddings(texts, model="nomic-ai/fake", batch_size=128, show_progress=False, cache_name=None, max_tokens_per_batch=10 ** 6)
    check("a huge budget: one batch again (the nomic prefix is counted and applied)", [n for n, _ in _FakeST.calls] == [6])
finally:
    E.SentenceTransformer = _real

# the adapter passes the budget by default and the knob is a config key
src = open(os.path.join(REPO, "external/HypotheSAEs/hypothesaes/adiff_proposer.py")).read()
check("the adapter passes max_tokens_per_batch (embedder_max_tokens_per_batch, default 16384) at both get_local_embeddings call sites",
      src.count('max_tokens_per_batch=self.args.get("embedder_max_tokens_per_batch", 16384)') == 2)

# ---- 4. main.py's safety net: a Table that wandb's typing refuses is logged with its nested cells as JSON text ----------------
os.environ.setdefault("WANDB_MODE", "offline")
import main as MAIN  # noqa: E402

rows_bad = [{"neuron_idx": 0, "image_interpretation": {"fidelity": {"cand A": {"f1": 1.0}}}},
            {"neuron_idx": 1, "image_interpretation": {"fidelity": {"cand B": {"f1": 0.5}}}}]
tbl = MAIN._logs_table(rows_bad)
check("a nested shape that differs between rows does not raise: the Table is built with the nested cells as JSON text",
      tbl is not None and isinstance(tbl.data[0][1], str) and '"cand A"' in tbl.data[0][1])
rows_ok = [{"neuron_idx": 0, "image_interpretation": {"fidelity": [{"candidate": "a", "f1": 1.0}]}},
           {"neuron_idx": 1, "image_interpretation": {"fidelity": [{"candidate": "b", "f1": 0.5}]}}]
tbl2 = MAIN._logs_table(rows_ok)
check("uniform rows go through unchanged (nested dicts stay dicts)", isinstance(tbl2.data[0][1], dict))

print(f"OK {len(PASSED)} checks passed")
