"""SAE early stopping on a held-out row fraction in HypotheSAEs' per-pair SAE fit (`proposer.sae_val_fraction` /
`proposer.sae_patience`; default off, and off in every paper arm).

Run: python tests/test_sae_early_stopping.py   (CPU only; no server, no model download)

What must hold:
  * `sae_val_fraction` (default 0.0) / `sae_patience` (default 5) are validated in __init__; with the split OFF the call
    into upstream `train_sae` gets no `val_embeddings` and every row; with the split ON the fit sees n - round(f*n) rows,
    upstream gets the held-out rows as `val_embeddings` plus `patience`, the split is reproducible per seed and drawn from
    its own generator, activations for selection are computed on ALL rows, and the per-run log carries `sae_training`;
  * a fit whose last batch would hold a single row (upstream's normalised MSE is inf on one row) drops or moves one row;
  * `quickstart.train_sae` keeps the per-epoch history on the model (`fit_history`), which is how the epochs actually
    trained are known.
"""
import importlib.util
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import yaml  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=Exception, needle=None):
    try:
        fn()
    except exc as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    except Exception:  # noqa: BLE001
        return False
    return False


def load(relpath, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================ H. HypotheSAEs adapter ==================================
H = load("tests/test_hypothesaes_image_input.py", "img_harness")   # installs the fakes on hypothesaes.adiff_proposer
AP = H.AP
BASE_IMG = dict(input_modality="images", embedding=H.EMB)

p0 = H.make(**BASE_IMG)
check("H1 defaults: split off, patience 5", p0.sae_val_fraction == 0.0 and p0.sae_patience == 5)
check("H2 sae_val_fraction >= 0.5 is refused", raises(lambda: H.make(**BASE_IMG, sae_val_fraction=0.5), ValueError, "[0, 0.5)"))
check("H2 a negative fraction is refused", raises(lambda: H.make(**BASE_IMG, sae_val_fraction=-0.1), ValueError, "[0, 0.5)"))
check("H2 sae_patience < 1 is refused", raises(lambda: H.make(**BASE_IMG, sae_val_fraction=0.1, sae_patience=0), ValueError, ">= 1"))

X16 = np.arange(16 * 3, dtype=np.float32).reshape(16, 3)
Xf, Xv, info = p0._holdout_split(X16, seed=123)
check("H3 split off: the fit array IS the input, nothing held out, no patience recorded",
      Xf is X16 and Xv is None and {k: info[k] for k in ("val_fraction", "n_val", "n_fit", "patience")} == {"val_fraction": 0.0, "n_val": 0, "n_fit": 16, "patience": None})
check("H3 split off: no kwargs reach upstream", p0._early_stop_kwargs(None) == {})
p25 = H.make(**BASE_IMG, sae_val_fraction=0.25, sae_patience=3)
Xf, Xv, info = p25._holdout_split(X16, seed=123)
rows = lambda M: {tuple(r) for r in M.tolist()}  # noqa: E731
check("H3 split on: round(0.25*16)=4 held out, 12 kept, disjoint and covering",
      Xf.shape == (12, 3) and Xv.shape == (4, 3) and not (rows(Xf) & rows(Xv)) and rows(Xf) | rows(Xv) == rows(X16))
check("H3 split on: info carries fraction, counts and patience",
      {k: info[k] for k in ("val_fraction", "n_val", "n_fit", "patience", "unit")} == {"val_fraction": 0.25, "n_val": 4, "n_fit": 12, "patience": 3, "unit": "rows"})
Xf2, Xv2, _ = p25._holdout_split(X16, seed=123)
Xf3, Xv3, _ = p25._holdout_split(X16, seed=124)
check("H3 the split is a function of the seed: same seed -> same rows, other seed -> other rows",
      np.array_equal(Xv, Xv2) and not np.array_equal(Xv, Xv3))
check("H3 the split does not touch torch's global RNG",
      (lambda: (__import__("torch").manual_seed(0), p25._holdout_split(X16, 5), __import__("torch").rand(1).item())[2]
       == (lambda: (__import__("torch").manual_seed(0), __import__("torch").rand(1).item())[1])())())
kw = p25._early_stop_kwargs(Xv)
check("H3 split on: upstream gets the held-out rows and the patience", set(kw) == {"val_embeddings", "patience"}
      and kw["val_embeddings"] is Xv and kw["patience"] == 3)
check("H3 a fraction that leaves no validation row is refused at fit time",
      raises(lambda: H.make(**BASE_IMG, sae_val_fraction=0.01)._holdout_split(X16, 1), ValueError, "needs >= 1"))

# ---- H3c: no single-row last batch (upstream's normalised MSE is inf on one row) --------------------------------
X17 = np.arange(17 * 3, dtype=np.float32).reshape(17, 3)
Xf, Xv, info = p0._holdout_split(X17, 1, batch_size=8)                 # split off, 17 % 8 == 1 -> drop one row
check("H3c split off: a fit of n % batch == 1 rows drops its last row and says so",
      Xf.shape == (16, 3) and Xv is None and info["n_dropped_single_row_batch"] == 1 and info["n_fit"] == 16 and np.array_equal(Xf, X17[:-1]))
Xf, Xv, info = p0._holdout_split(X17, 1, batch_size=512)
check("H3c split off, no hazard: the input itself", Xf is X17 and info["n_dropped_single_row_batch"] == 0)
p_rows = H.make(**BASE_IMG, sae_val_fraction=0.25, sae_patience=3)
Xf, Xv, info = p_rows._holdout_split(X17, 1, batch_size=13)            # 17 - round(4.25)=4 -> 13 fit rows, 13 % 13 == 0: fine
check("H3c rows split, no hazard: nothing moved", info["n_moved_single_row_batch"] == 0 and Xf.shape[0] == 13)
Xf, Xv, info = p_rows._holdout_split(X17, 1, batch_size=12)            # 13 % 12 == 1 -> one more row to validation
check("H3c rows split with the hazard: one more row moves to the validation side",
      info["n_moved_single_row_batch"] == 1 and Xf.shape[0] == 12 and Xv.shape[0] == 5 and info["n_val"] == 5)


class _WithHist:
    fit_history = {"train_loss": [1.0, 0.5, 0.4], "val_loss": [0.9, 0.6, 0.7], "dead_neuron_ratio": [0, 0, 0]}


rec = AP.HypotheSAEsProposer._sae_training_record(_WithHist(), {"n_val": 4}, 10)
check("H4 the training record reads the fit history: 3 of 10 epochs = stopped early, best/final val loss",
      rec["epochs_trained"] == 3 and rec["early_stopped"] is True and rec["best_val_loss"] == 0.6
      and rec["final_val_loss"] == 0.7 and rec["final_train_loss"] == 0.4 and rec["max_epochs"] == 10 and rec["n_val"] == 4)
rec0 = AP.HypotheSAEsProposer._sae_training_record(object(), {"n_val": 0}, 10)
check("H4 without a history (checkpoint, test double): epochs unknown, not early-stopped",
      rec0["epochs_trained"] is None and rec0["early_stopped"] is False and rec0["best_val_loss"] is None)

# ---- H5: the whole propose() in images mode, recording what reaches train_sae and get_activations ---------------
CALLS = []


class RecordingSAE(H.FakeSAE):
    def get_activations(self, X, show_progress=False):
        CALLS[-1]["activations_rows"] = int(X.shape[0])
        return super().get_activations(X, show_progress=show_progress)


def recording_train_sae(embeddings, M, K, **kw):
    CALLS.append({"n_fit": int(embeddings.shape[0]), "kw": dict(kw)})
    return RecordingSAE()


AP.train_sae = recording_train_sae
hyps0, logs0, _ = H.make(**BASE_IMG).propose(list(H.A), list(H.B))
c0 = CALLS[-1]
check("H5 split off: train_sae sees all 16 rows and NO early-stopping kwargs (upstream's call without a validation set)",
      c0["n_fit"] == 16 and "val_embeddings" not in c0["kw"] and "patience" not in c0["kw"] and c0["activations_rows"] == 16)
check("H5 split off: the log records n_val 0", logs0[0]["sae_training"]["n_val"] == 0 and logs0[0]["sae_training"]["val_fraction"] == 0.0)
hyps1, logs1, _ = H.make(**BASE_IMG, sae_val_fraction=0.25).propose(list(H.A), list(H.B))
c1 = CALLS[-1]
check("H5 split on: the fit sees 12 rows, upstream gets 4 validation rows and patience 5",
      c1["n_fit"] == 12 and c1["kw"]["val_embeddings"].shape == (4, H.D) and c1["kw"]["patience"] == 5)
check("H5 split on: activations for selection are computed on ALL 16 rows", c1["activations_rows"] == 16)
check("H5 split on: hypotheses still come out", len(hyps1) >= 1 and len(hyps1) == len(hyps0))
st = logs1[0]["sae_training"]
check("H5 split on: the log carries the split (n_val 4, n_fit 12, fraction, patience, max_epochs 200)",
      st["n_val"] == 4 and st["n_fit"] == 12 and st["val_fraction"] == 0.25 and st["patience"] == 5 and st["max_epochs"] == 200)

# ---- H7: the upstream wrapper keeps the history ----------------------------------------------------------------
import torch  # noqa: E402
from hypothesaes.quickstart import train_sae as real_train_sae  # noqa: E402

rng = np.random.default_rng(0)
Xr = rng.normal(size=(64, 8)).astype(np.float32)
torch.manual_seed(0)
s3 = real_train_sae(Xr, M=8, K=2, n_epochs=3, batch_size=16, show_progress=False)
check("H7 quickstart.train_sae keeps the fit history on the model; 3 epochs without a val set = 3 entries, no val loss",
      len(s3.fit_history["train_loss"]) == 3 and s3.fit_history["val_loss"] == [])
torch.manual_seed(0)
# learning_rate 0 freezes the weights, so the validation loss is exactly constant: epoch 2 is "no improvement",
# patience 1 stops there -- a deterministic exercise of upstream's rule and of the kept history.
s40 = real_train_sae(Xr[:48], M=8, K=2, n_epochs=40, batch_size=16, val_embeddings=Xr[48:], patience=1,
                     learning_rate=0.0, show_progress=False)
check("H7 with a val set and patience 1, a frozen fit stops after exactly 2 of 40 epochs and logs one val loss per epoch",
      len(s40.fit_history["train_loss"]) == 2 and len(s40.fit_history["val_loss"]) == 2
      and s40.fit_history["val_loss"][0] == s40.fit_history["val_loss"][1])

# ---- H6: the paper arms run without the split ----------------------------------------------------------------------
import glob  # noqa: E402
_hs = [f for f in glob.glob(os.path.join(REPO, "configs", "arms", "**", "*.yaml"), recursive=True)
       if ((yaml.safe_load(open(f)) or {}).get("proposer") or {}).get("method") == "HypotheSAEsProposer"]
check(f"H6 no paper HypotheSAEs arm sets sae_val_fraction / sae_patience ({len(_hs)} arms): the SAE fits on every row",
      _hs and all(not ({"sae_val_fraction", "sae_patience"} & set(yaml.safe_load(open(f))["proposer"])) for f in _hs))

print(f"OK {len(PASSED)} checks passed")
