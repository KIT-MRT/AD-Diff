# Approach configs ("arms")

Every file in this directory is a **complete** configuration of one approach. It replaces `configs/base.yaml`; it is not
merged on top of it. A benchmark config only supplies the data (`data:` block), so the same arm runs on every split:

```bash
python main.py --config <benchmark config> --base-config configs/arms/two_stage_image_based.yaml
python sweeps/sweep_driver.py --sweep sweeps/specs/main_table/two_stage_image_based-annotation-seed1.yaml ...
```

Without `--base-config`, `configs/base.yaml` is used; it holds the same settings as `two_stage_image_based.yaml`.

All approaches use **Qwen3.8-27B** as VLM and LLM, **SigLIP 2** (`google/siglip2-giant-opt-patch16-384`) as ranker
model and **gpt-oss-120b** as judge, except the arms in `proprietary_models/`. Every arm declares the difference modes
it implements (`difference_modes`: `single`, `null` for the no-difference sub-splits, `multi` for the
multiple-differences sub-split) and the mode-specific overrides (`proposer_modes`, `ranker_modes`).

## Main results (paper: main results table, concentration / purity figure, no-difference and multiple-differences tables)

| Paper row | File |
|---|---|
| Two-stage, image-based | `two_stage_image_based.yaml` |
| Two-stage, caption-based | `two_stage_caption_based.yaml` |
| Two-stage, feature-based | `two_stage_feature_based.yaml` |
| Single-stage, image-based | `single_stage_image_based.yaml` |
| Single-stage, caption-based | `single_stage_caption_based.yaml` |
| Single-stage, feature-based | `single_stage_feature_based.yaml` |
| Without subsampling, feature-based | `full_set_feature_based.yaml` |
| Without subsampling, ProtoSim | `protosim.yaml` (annotation- and CLIP-filtered splits), `protosim_web.yaml` (web-scraped split) |
| Without subsampling, HypotheSAEs (captions) | `hypothesaes_captions.yaml` |
| Without subsampling, HypotheSAEs (images) | `hypothesaes_images.yaml` |

`multi_difference/`: the two-stage image- and caption-based approaches on the multiple-differences sub-split without the
diversity re-ranking of the ranked list (the comparison for the re-ranking in the multiple-differences results).

## Ablations

`selection_ablation/` (paper: ablation of concept selection, ranking and naming), for HypotheSAEs on captions and on
images and for ProtoSim:

| Variant | Files |
|---|---|
| Fisher test, ranked by p | `*_fisher_test.yaml` |
| Lasso, ranked by p | `*_lasso_ranked_by_p.yaml` |
| Percentile-bin examples for naming | `*_percentile_bins.yaml` |
| Fidelity scoring of the names | `*_fidelity_scoring.yaml` |

The reference (logistic lasso, ranked by lasso weight) is the main-results arm of each approach.

`context_ablation/` (paper: ablation of the image context). The variants are

| Letter | Shown to the model | How |
|---|---|---|
| C | enlarged crop, centred, no box (default) | benchmark tree `pad0-5_color0-0-0` |
| N | tight crop of the bounding box | benchmark tree `patches_no_padding` |
| CR | enlarged crop with the object's red bounding box | benchmark tree `pad0-5_color0-0-0_bbox255-0-0_thickness5` |
| CC | enlarged crop + bounding-box coordinates in the prompt | `*_box_coordinates.yaml` |
| F | full camera frame + bounding-box coordinates in the prompt | `*_full_frame_coordinates.yaml` |
| FB | full camera frame with the bounding box painted in red | `*_full_frame_red_box.yaml` |

N, C and CR use the main-results arm on the corresponding benchmark tree; CC, F and FB select another patch variant of
the same sampled objects through a `views:` block. For the two-stage approaches the proposer sees C and the ranker's
input is varied (`*_ranker_tight_crop.yaml`, `*_ranker_red_box.yaml`, through `views.ranker`). The two-stage image-
and caption-based context arms (`*_long_prompt*.yaml`) use the longer hypothesis prompt and the model's default
presence penalty, as the context-ablation runs did; the main-results arms use the short prompt and presence penalty 0.

`proprietary_models/` (paper: proprietary models and more captions per set): the single-stage approaches with Claude
Sonnet 5.5 and Claude Haiku 5.5, and the single-stage caption-based approach with 340, 800 and 1,250 captions per set.
The Claude arms read their answers from the cache; `tools/claude_batch.py` plans, submits and imports the requests
through the Anthropic Message Batches API (set `ANTHROPIC_API_KEY`). The 800- and 1,250-caption Qwen3.8 arms need a
proposer server with static YaRN (the exact `--hf-overrides` are in the files).

## Serving requirements

- Feature-based arms (`*feature_based*.yaml`): the Qwen3.8 server must run with `--enable-mm-embeds`; the client
  process loads the Qwen3.8 vision tower (about 2 GB of GPU memory).
- HypotheSAEs on captions loads Qwen3-Embedding-8B in the client process (GPU); HypotheSAEs on images loads DINOv3
  ViT-L/16 with its dino.txt head (`torch.hub`, see `external/HypotheSAEs/ADDIFF.md`).
- ProtoSim needs our ProtoSim adapter (`external/ProtoSim`), which is not part of this release, and a trained
  prototype bank (`proposer.checkpoint`; training corpus: `tools/make_protosim_bank_corpus.py`).
- Every two-stage arm needs the SigLIP 2 server and, under the sweep driver, a second SigLIP 2 server that only embeds
  texts (`--clip-text-endpoints`, started with `--max-num-seqs 1`); see the main README.

## Writing a new arm

Copy the closest arm and change only what your approach needs; keep `difference_modes` to the modes your approach
implements. The keys are documented in `configs/base.yaml` and in the component classes (`components/proposer.py`,
`components/ranker.py`, `components/evaluator.py`).
