"""Fake pipeline components and a generated benchmark fixture for CPU tests of the sweep driver and main.py's stages.

No server and no model: `FakeProposer` scores every image from a stable hash (so NullRanker has real per-image
scores and AUROCs), draws ONE number from the config's proposer RNG and writes it into the hypothesis text (so a
run's output depends on its seed, which the equivalence tests rely on), and logs a logs-table and sampled images
through `wandb` exactly like the real proposers. `FakeEvaluator` scores a hypothesis 1.0 when it names group 1.
`make_fixture()` writes tiny PNGs, one csv file per set pair (`group_name,path`, main.py's `data.mode: csv`), a config tree the
sweep scripts can enumerate (`<root>/configs/<parent>/<pair>.yaml`), and a COMPLETE arm config derived from
configs/base.yaml that selects these fakes by dotted path (main._resolve_class).
"""
import os
import time
import zlib
from typing import Dict, List, Tuple

import numpy as np
import wandb
import yaml
from PIL import Image

from components.proposer import Proposer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeProposer(Proposer):
    def propose(self, dataset1: List[Dict], dataset2: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        fail_on = os.environ.get("AD_DIFF_FAKE_FAIL_ON")
        if fail_on and any(fail_on in it["path"] for it in dataset1):
            raise RuntimeError(f"fake proposer failure requested for {fail_on}")
        for part in filter(None, os.environ.get("AD_DIFF_FAKE_SLEEP", "").split(",")):   # "substr=seconds[,...]" on group 1's paths
            sub, secs = part.split("=")
            if any(sub in it["path"] for it in dataset1):
                time.sleep(float(secs))
        n = int(self.args.get("n_hypotheses", 3))
        if os.environ.get("AD_DIFF_FAKE_ENV_OUT"):   # records which GPUs the driver made visible to this worker
            with open(os.environ["AD_DIFF_FAKE_ENV_OUT"], "a") as f:
                f.write(f"{os.getpid()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}\n")
        g1, g2 = dataset1[0]["group_name"], dataset2[0]["group_name"]
        draw = float(self.rng.random())
        hyps = []
        for k in range(n):
            def score(item, side):
                u = (zlib.crc32(f"{item['path']}|{k}".encode()) % 1000) / 1000.0
                return 0.5 + 0.5 * u if side == 1 else 0.5 * u          # group 1 scores higher: AUROC > 0.5
            text = f"{g1} h{k} seed={draw:.6f}" if k == 0 else f"h{k} vs {g2} seed={draw:.6f}"
            hyps.append({"hypothesis": text, "scores1": [score(it, 1) for it in dataset1],
                         "scores2": [score(it, 2) for it in dataset2], "fake_rank": k})
        logs = [{"round": 0, "hypothesis": h["hypothesis"], "n1": len(dataset1), "n2": len(dataset2)} for h in hyps]
        images = [{"images_group_1": [wandb.Image(Image.open(it["path"]).convert("RGB"), caption=os.path.basename(it["path"])) for it in dataset1[:2]],
                   "images_group_2": [wandb.Image(Image.open(it["path"]).convert("RGB")) for it in dataset2[:2]]}]
        return hyps, logs, images


class FakeEvaluator:
    def __init__(self, args: Dict):
        self.args = args

    def evaluate(self, hypotheses: List[str], gt_a: str, gt_b: str) -> Tuple[Dict, List[Dict]]:
        n = self.args.get("n_hypotheses") or 5
        rows = [{"hypothesis": h, "score": 1.0 if gt_a.lower() in h.lower() else 0.0} for h in hypotheses[:n]]
        scores = [r["score"] for r in rows] or [0.0]
        return {"acc@1": scores[0], "acc@N": max(scores), "n_candidates": len(hypotheses)}, rows


def make_fixture(root: str, n_pairs: int = 3, n_per_side: int = 5, seed: int = 0, collide: bool = False) -> Dict:
    """`collide`: every config file is named `same.yaml` in its own parent directory (as the CLIP-filtered split repeats
    file stems across datasets), while the data behind each stays its own."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "csv"), exist_ok=True)
    configs = []
    for i in range(n_pairs):
        parent, a, b = f"p{i}", f"cat{i}a", f"cat{i}b"
        name = f"{parent}__{a}--{b}"
        imgdir = os.path.join(root, "images", name); os.makedirs(imgdir, exist_ok=True)
        rows = []
        for g in (a, b):
            for j in range(n_per_side):
                path = os.path.join(imgdir, f"{g}_{j}.png")
                Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(path)
                rows.append((g, path))
        with open(os.path.join(root, "csv", f"{name}.csv"), "w") as f:
            f.write("group_name,path\n" + "".join(f"{g},{p}\n" for g, p in rows))
        cfg_dir = os.path.join(root, "configs", parent); os.makedirs(cfg_dir, exist_ok=True)
        cfg = {"benchmark": "fake", "context_mode": "no_context",
               "data": {"mode": "csv", "root": os.path.join(root, "csv"), "name": name, "group1": a, "group2": b,
                        "difference": f"{a} vs {b}", "purity": 1.0, "subset": False}}
        cfg_path = os.path.join(cfg_dir, "same.yaml" if collide else f"{name}.yaml")
        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        configs.append(cfg_path)
    base = yaml.safe_load(open(os.path.join(REPO, "configs", "base.yaml")))
    base["project"] = "fake_project"
    base["wandb"] = True
    base["proposer"] = {"method": "tests.sweepfakes.FakeProposer", "n_hypotheses": 3}
    base["ranker"] = {"method": "NullRanker", "classify_threshold": 0.0}
    base["evaluator"] = {"method": "tests.sweepfakes.FakeEvaluator", "n_hypotheses": 5}
    base["data"]["max_full_dataset_samples"] = None
    arm = os.path.join(root, "arm_fake.yaml")
    with open(arm, "w") as f:
        yaml.safe_dump(base, f, sort_keys=False)
    return {"bench_root": os.path.join(root, "configs"), "arm": arm, "configs": configs, "n_pairs": n_pairs}


def flat_config(root: str, cfg_path: str, arm: str, index: int, root_seed: int = 20260822, sweep_name: str = "fake sweep", project: str = "fake_project") -> str:
    """A per-run config the way the sweep scripts write it (same keys: root_seed, comparison_count_for_rng, sweep_name,
    project, cfg_path, category)."""
    import pathlib
    data = yaml.safe_load(open(cfg_path))
    data["data"]["category"] = f"{pathlib.Path(cfg_path).parents[1].stem} - {pathlib.Path(cfg_path).parents[0].stem}"
    data.update({"project": project, "root_seed": root_seed, "comparison_count_for_rng": index, "sweep_name": sweep_name, "cfg_path": cfg_path})
    out_dir = os.path.join(root, "flat"); os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{pathlib.Path(cfg_path).stem}_{index}.yaml")
    with open(out, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return out
