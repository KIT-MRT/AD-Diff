# Sweep specs of the paper's experiments

Each file defines one sweep of the sweep driver (`docs/sweep_driver.md`): one approach (`base_config`, an arm under
`configs/arms/`) on one benchmark split or sub-split (`bench_root`), at one purity / concentration, for one seed
(`root_seed`). Together they are every sweep behind a number printed in the paper.

```bash
python sweeps/sweep_driver.py --sweep sweeps/specs/main_table/two_stage_image_based-annotation-seed1.yaml --store <store dir> ...
```

Paths are relative: the `bench_root` of a `kind: ad_datasets` spec is resolved against the benchmark config directory
(`config_dir` in `data_dir.json`, default `configs/`), that of a `kind: pairedimagesets` spec (web-scraped split)
against the repository root. File names (= `key`, the store directory) read `<approach>-<split>[-variant][-c<concentration>][-p<purity>]-seed<n>`:

| Split token | Benchmark split / sub-split |
|---|---|
| `web` | web-scraped split, 180 set-pairs |
| `clip` | CLIP-filtered split, 80 set-pairs |
| `annotation` | annotation-filtered split, base variant (279 set-pairs, up to 1,000 images per set) |
| `annotation-dilution` | annotation-filtered split, dilution variant (172 set-pairs); `-c0.01` / `-c0.001` = diluted |
| `annotation-multi` | multiple-differences sub-split (56 set-pairs; 45 at c = 0.001) |
| `*-no-difference` | set-pairs without a difference |
| `*-no-difference-comparison` | their matching set-pairs with a difference |
| `annotation-dilution-no-difference` | diluted set-pairs without a difference (only images of the dilution pool) |
| `*-null-mode` | a single-difference split run in null mode (the diluted set-pairs with a difference) |
| `-tight-crop`, `-red-box` | the N and CR patch variants of the image-context ablation |

Seeds 1, 2 and 3 are `root_seed` 20261118, 20261119 and 20261120.

| Directory | Paper |
|---|---|
| `main_table/` | main results table (also the C cells of the context ablation and the references of the selection ablation) |
| `concentration_purity/` | concentration and purity figure |
| `no_difference/` | set-pairs without a difference |
| `multi_difference/` | multiple differences |
| `selection_ablation/` | ablation of concept selection, ranking and naming |
| `context_ablation/` | ablation of the image context |
| `proprietary_models/` | proprietary models and more captions per set |
