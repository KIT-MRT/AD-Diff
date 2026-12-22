"""The HypotheSAEs caption-tier arms of the selection ablation, and the couplings they rely on.

Run: python tests/test_hypothesaes_tier.py   (or pytest; CPU only, no server, no model download)

Each ablation arm answers one question against configs/arms/hypothesaes_captions.yaml (logistic lasso selection ranked by
lasso weight, one greedy name per neuron from top-activating vs non-activating captions), so most of what is asserted
here is what must stay EQUAL between the arms, not what differs:
  * fidelity_scoring: the paper's interpretation tier (3 sampled candidates + fidelity scoring over 200 examples);
  * percentile_bins: the paper's example sampling for naming, nothing else;
  * lasso_ranked_by_p: the lasso-selected concepts ordered by Fisher p instead of lasso weight;
  * fisher_test: Fisher's exact test (BH) instead of the lasso, ranked by p.

The temperature coupling has its own tests because it is the one parameter the arms deliberately do NOT set:
`interpret_temperature` is derived from the candidate count inside the adapter, and pinning it in an arm would silently
decouple it if the candidate count were ever changed.
"""
import glob
import os
import sys

import pytest
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = os.path.join(REPO, "configs", "arms")
MODE_KEYS = ("difference_modes", "proposer_modes")   # which modes an arm runs, not how its approach is built


def _arm(name):
    with open(os.path.join(ARMS, f"{name}.yaml")) as f:
        return yaml.safe_load(f)


def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out


def _differing(a, b):
    fa = _flat({k: v for k, v in _arm(a).items() if k not in MODE_KEYS})
    fb = _flat({k: v for k, v in _arm(b).items() if k not in MODE_KEYS})
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


BASE = "hypothesaes_captions"
ABL = "selection_ablation/hypothesaes_captions_"


def _proposer_class():
    # Both paths: the adapter imports `serve` from the repo root, which is not on sys.path under `python tests/<file>.py`.
    for path in (REPO, os.path.join(REPO, "external", "HypotheSAEs")):
        if path not in sys.path:
            sys.path.insert(0, path)
    from hypothesaes.adiff_proposer import HypotheSAEsProposer
    return HypotheSAEsProposer


# --------------------------------------------------------------------------------------
# The coupling: temperature follows the candidate count, and is never pinned in an arm.
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_candidates,expected_temp", [(1, 0.0), (3, 0.7)])
def test_interpret_temperature_is_derived_from_candidate_count(n_candidates, expected_temp):
    """3 candidates => 0.7 (diversity is the INPUT to fidelity scoring); 1 candidate => greedy.

    Greedy at 3 candidates would produce three near-identical strings and then pay the annotator to choose between
    them. Temperature 0.7 at 1 candidate buys no diversity the method uses, only irreproducibility: this step goes out
    through /v1/responses, which the repository's cache does not cover.
    """
    cls = _proposer_class()
    p = cls.__new__(cls)                      # no __init__: this reads self.args only
    p.args = {"n_candidate_interpretations": n_candidates}
    cfg = p._build_interpret_config(seed=0)
    assert cfg.llm.temperature == pytest.approx(expected_temp), (
        f"{n_candidates} candidate(s) must give temperature {expected_temp}, got {cfg.llm.temperature}"
    )
    assert cfg.n_candidates == n_candidates


def test_an_explicit_interpret_temperature_still_wins():
    """The coupling is a DEFAULT, not a lock -- an explicit key must still override it."""
    cls = _proposer_class()
    p = cls.__new__(cls)
    p.args = {"n_candidate_interpretations": 3, "interpret_temperature": 0.0}
    assert p._build_interpret_config(seed=0).llm.temperature == pytest.approx(0.0)


def test_no_hypothesaes_arm_pins_interpret_temperature():
    """If an arm ever pins it, this test is where that decision gets argued, not discovered."""
    paths = [p for p in glob.glob(os.path.join(ARMS, "**", "*.yaml"), recursive=True)
             if ((yaml.safe_load(open(p)) or {}).get("proposer") or {}).get("method") == "HypotheSAEsProposer"]
    assert len(paths) >= 2 + 8 + 3, f"expected the paper's HypotheSAEs arms, found {len(paths)}"
    for path in paths:
        cfg = yaml.safe_load(open(path)) or {}
        assert "interpret_temperature" not in cfg.get("proposer", {}), (
            f"{os.path.relpath(path, ARMS)} pins interpret_temperature, decoupling it from the "
            f"candidate count. Remove it, or update this test with the reason."
        )


# --------------------------------------------------------------------------------------
# fidelity_scoring: ONE variable changed (the interpretation tier), or it answers nothing.
# --------------------------------------------------------------------------------------

def test_fidelity_scoring_changes_exactly_the_two_interpretation_keys():
    assert _differing(BASE, ABL + "fidelity_scoring") == ["proposer.n_candidate_interpretations", "proposer.n_scoring_examples"]
    tier = _arm(ABL + "fidelity_scoring")["proposer"]
    assert tier["n_candidate_interpretations"] == 3
    assert tier["n_scoring_examples"] == 200


def test_fidelity_scoring_does_not_set_paper_faithful():
    """paper_faithful would move SELECTION at the same time as interpretation (it switches every paper-vs-code divergence
    together), so the ablation must not set it."""
    assert _arm(ABL + "fidelity_scoring")["proposer"]["paper_faithful"] is False


def test_fidelity_scoring_keeps_the_shared_selection_layer():
    assert _arm(ABL + "fidelity_scoring")["proposer"]["selection"] == _arm(BASE)["proposer"]["selection"], (
        "the fidelity-scoring arm must keep the shared selection block byte-identical -- it is the interpretation "
        "tier under test, not selection.")


# --------------------------------------------------------------------------------------
# percentile_bins: the paper's example sampling without the rest of paper_faithful.
# --------------------------------------------------------------------------------------

def test_caption_example_sampling_key_sets_the_bins_alone():
    """The percentile-bins arm must get percentile bins with ONE greedy candidate and no fidelity scoring; without the key
    every caption arm resolves to the code default (top_zero; under paper_faithful: percentile_bins)."""
    from hypothesaes.interpret_neurons import sample_percentile_bins, sample_top_zero
    cls = _proposer_class()
    p = cls.__new__(cls)
    p.args = {"caption_example_sampling": "percentile_bins"}
    ic = p._build_interpret_config(seed=0)
    assert ic.sampling.function is sample_percentile_bins
    assert ic.sampling.sampling_kwargs == {"high_percentile": (80, 100), "low_percentile": (0, 10)}
    assert ic.n_candidates == 1 and ic.llm.temperature == pytest.approx(0.0)
    p.args = {}
    assert p._build_interpret_config(seed=0).sampling.function is sample_top_zero
    p.args = {"paper_faithful": True}
    assert p._build_interpret_config(seed=0).sampling.function is sample_percentile_bins
    p.args = {"paper_faithful": True, "caption_example_sampling": "top_zero"}
    assert p._build_interpret_config(seed=0).sampling.function is sample_top_zero, "an explicit key must win over the flag"


def test_caption_example_sampling_is_validated_and_caption_only():
    """A bad value, or the key on the image tier (whose key is image_example_sampling), is refused in __init__."""
    _proposer_class()
    src = open(os.path.join(REPO, "external", "HypotheSAEs", "hypothesaes", "adiff_proposer.py")).read()
    assert "proposer.caption_example_sampling must be top_zero or percentile_bins" in src
    assert "proposer.caption_example_sampling applies to input_modality: captions only" in src


def test_percentile_bins_arms_change_only_the_example_sampling():
    """captions and images: the main arm with exactly one key added (caption / image example sampling percentile_bins)."""
    for base, bins, key in ((BASE, ABL + "percentile_bins", "caption_example_sampling"),
                            ("hypothesaes_images", "selection_ablation/hypothesaes_images_percentile_bins", "image_example_sampling")):
        a, b = _arm(base), _arm(bins)
        assert {k: v for k, v in b.items() if k != "proposer"} == {k: v for k, v in a.items() if k != "proposer"}
        pb = dict(b["proposer"])
        assert pb.pop(key) == "percentile_bins" and pb == a["proposer"], f"{bins}: not {base} + {key} only"
        assert not a["proposer"].get("paper_faithful") and a["proposer"].get("n_candidate_interpretations", 1) == 1


def test_the_selection_block_keeps_paper_faithfuls_selection_inert():
    """Under a `selection:` block the adapter takes the shared selection layer and never consults selection_method (which
    paper_faithful would switch to lasso): a property of the ADAPTER that the ablation arms rely on."""
    src = open(os.path.join(REPO, "external", "HypotheSAEs", "hypothesaes", "adiff_proposer.py")).read()
    assert "if self.selection is not None:" in src
    i = src.index("if self.selection is not None:")
    j = src.index("self._rank_neurons_signed", i)
    between = src[i:j]
    assert "select_and_rank(" in between and "_setting(\"selection_method\"" not in between, (
        "the shared-layer branch must not consult selection_method")


# --------------------------------------------------------------------------------------
# lasso_ranked_by_p and fisher_test: the selection-method comparison.
# --------------------------------------------------------------------------------------

def test_lasso_ranked_by_p_differs_from_the_main_arm_in_rank_by_only():
    assert _differing(BASE, ABL + "lasso_ranked_by_p") == ["proposer.selection.rank_by"]
    sel = _arm(ABL + "lasso_ranked_by_p")["proposer"]["selection"]
    assert sel["rank_by"] == "p" and _arm(BASE)["proposer"]["selection"]["rank_by"] == "weight"
    assert sel["method"] == "lasso" and sel["lasso_model"] == "logistic" and sel["direction"] == "marginal"


def test_fisher_test_differs_from_lasso_ranked_by_p_in_the_selection_method_only():
    """feature_transform and lasso_model apply to the lasso only (raw is the adapter's default for Fisher), so what is
    COMPUTED differently is the method alone."""
    assert _differing(ABL + "lasso_ranked_by_p", ABL + "fisher_test") == [
        "proposer.selection.feature_transform", "proposer.selection.lasso_model", "proposer.selection.method"]
    sel = _arm(ABL + "fisher_test")["proposer"]["selection"]
    assert sel["method"] == "fisher_bh" and sel["rank_by"] == "p" and sel["invert_negatives"] is False


def test_selection_arms_have_no_fidelity_scoring_and_are_not_the_faithful_tier():
    for stem in (BASE, ABL + "lasso_ranked_by_p", ABL + "fisher_test"):
        pr = _arm(stem)["proposer"]
        assert "n_candidate_interpretations" not in pr and "n_scoring_examples" not in pr, stem
        assert pr["paper_faithful"] is False, stem
        assert "selection" in pr, f"{stem}: the shared selection layer, not upstream's native lasso path"


if __name__ == "__main__":
    # Run as a script too: delegate to pytest, so a test added later cannot be left out of a hand-written list.
    sys.exit(pytest.main([__file__, "-q"]))
