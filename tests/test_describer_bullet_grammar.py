"""The image describer (components/describers.py) constrains its answer to a bullet list of 1..hypotheses_per_region lines
(serve/utils_vlm.structured_output_regex with `min_bullets`, enforced by the server's structured decoding), so a greedy naming
answer cannot run away past its token budget (a truncated answer is used but not cached, so a rerun would regenerate it).
What must hold: the regex form; the image describer carries the grammar by default and can opt out; the factory and
HypotheSAEs' greedy and sampled describers pass it; the proposers' exact-N form is unchanged.
Run: python tests/test_describer_bullet_grammar.py   (CPU only, no server)
"""
import importlib.util
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import components.describers as KD  # noqa: E402
from components.data_types import Region  # noqa: E402
from serve.utils_vlm import structured_output_regex  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


# ---- 1. the grammar --------------------------------------------------------------------------------------------------------
exact = structured_output_regex({"bullets": 5})
upto = structured_output_regex({"bullets": 5, "min_bullets": 1})
check("the proposers' exact form is unchanged: 5 lines, no min_bullets key in it",
      exact == structured_output_regex({"bullets": 5, "min_bullets": 5}) and exact.count("{4}") == 1)
one, five, six = "* a", "\n".join(f"* item {i}" for i in range(5)), "\n".join(f"* item {i}" for i in range(6))
rx_u, rx_e = re.compile(upto), re.compile(exact)
check("min_bullets 1: one to five bullets match, six do not, a preamble does not, a sixth line does not",
      rx_u.fullmatch(one) and rx_u.fullmatch(five) and not rx_u.fullmatch(six) and not rx_u.fullmatch("Here they are:\n" + one)
      and not rx_u.fullmatch(five + "\nand more"))
check("...while the exact form needs five", not rx_e.fullmatch(one) and rx_e.fullmatch(five))
check("a double quote inside an item is still excluded", not rx_u.fullmatch('* "quoted"'))
check("min_bullets is validated", raises(lambda: structured_output_regex({"bullets": 5, "min_bullets": 0}))
      and raises(lambda: structured_output_regex({"bullets": 5, "min_bullets": 6})) and raises(lambda: structured_output_regex({"bullets": 5, "foo": 1})))

# ---- 2. the image describer: default on, opt-out, verbatim, no cap -> no grammar ---------------------------------------------
PROMPTS = {"prompt1": "A", "prompt2": "B", "prompt3": "C", "system_prompt": "S", "feature_prompt": "F"}
d = KD.ImageVLMDescriber("m", "h", "A", "B", "C", "S", hypotheses_per_region=5)
check("default: {'bullets': 5, 'min_bullets': 1}", d.grammar_kwargs() == {"structured_output": {"bullets": 5, "min_bullets": 1}})
check("structured_output=None: unconstrained (no grammar in the request)", KD.ImageVLMDescriber("m", "h", "A", "B", "C", "S", hypotheses_per_region=5, structured_output=None).grammar_kwargs() == {})
check("a dict is passed verbatim", KD.ImageVLMDescriber("m", "h", "A", "B", "C", "S", hypotheses_per_region=5, structured_output={"regex": "x"}).grammar_kwargs() == {"structured_output": {"regex": "x"}})
check("no hypotheses_per_region cap: no grammar (the whole list is the result, as before)", KD.ImageVLMDescriber("m", "h", "A", "B", "C", "S", hypotheses_per_region=None).grammar_kwargs() == {})

CALLS = []


def fake_vlm(images, prompt, model, hostname, **kw):
    CALLS.append(dict(kw))
    return "* one\n* two"


KD.get_vlm_output = fake_vlm
base = {"method": "image_vlm", "num_images_per_side": 2, "weighted_sampling": False, "target_sampling": "top_divergence", "hypotheses_per_region": 5}
ds1 = [{"path": f"/a{i}.jpg"} for i in range(4)]
ds2 = [{"path": f"/b{i}.jpg"} for i in range(4)]
reg = Region(region_id=7, rank=1, target_idx=np.array([0, 1]), reference_idx=np.array([0, 1, 2, 3]),
             reference_multiplicity=np.ones(4), random_reference_idx=np.zeros(0, dtype=np.int64), score=1.0,
             score_method="jsd", per_point_scores=np.array([1.0, 0.5]), cluster_label=7)
rng = np.random.default_rng(0)
KD.make_describer(base, model="m", vlm_hostname="h", prompts=PROMPTS).describe([reg], ds1, ds2, rng)
check("make_describer default: the VLM request carries the grammar, greedy, partial truncation, as one call",
      CALLS[-1]["structured_output"] == {"bullets": 5, "min_bullets": 1} and CALLS[-1]["greedy"] is True and CALLS[-1]["on_truncation"] == "partial")
KD.make_describer({**base, "image_vlm": {"structured_output": None}}, model="m", vlm_hostname="h", prompts=PROMPTS).describe([reg], ds1, ds2, rng)
check("description.image_vlm.structured_output: null opts out", "structured_output" not in CALLS[-1])
KD.make_describer({**base, "image_vlm": {"structured_output": {"bullets": 3}}}, model="m", vlm_hostname="h", prompts=PROMPTS).describe([reg], ds1, ds2, rng)
check("...and an explicit spec goes through verbatim", CALLS[-1]["structured_output"] == {"bullets": 3})

# ---- 3. HypotheSAEs: the greedy and the sampled candidate describer --------------------------------------------------------------
_real_make_describer = KD.make_describer
spec = importlib.util.spec_from_file_location("img_harness", os.path.join(REPO, "tests/test_hypothesaes_image_input.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)                       # installs fakes, among them a FakeDescriber factory on components.describers
KD.make_describer = _real_make_describer         # the adapter resolves make_describer at call time: use the real one here
import hypothesaes.adiff_proposer as AP  # noqa: E402

p = H.make(input_modality="images", embedding=H.EMB, describer_max_tokens=512)
check("HypotheSAEs greedy image describer: bullets 1..5 + the describer budget", p._image_describer(10).grammar_kwargs() == {"structured_output": {"bullets": 5, "min_bullets": 1}}
      and p._image_describer(10).max_tokens == 512)
REC = []
AP.get_vlm_output = lambda images, prompt, model, host, **kw: (REC.append(dict(kw)), "* c1\n* c2")[1]
sd = p._image_describer(10, candidate=1, seed=3)
sd._call(["/img/a0.jpg"], ["/img/b0.jpg"])
check("HypotheSAEs sampled describer: the same grammar on a sampled, seeded request",
      REC[-1]["structured_output"] == {"bullets": 5, "min_bullets": 1} and REC[-1]["greedy"] is False and REC[-1]["sampling_seed"] == 4 and REC[-1]["max_tokens"] == 512)

print(f"OK {len(PASSED)} checks passed")
