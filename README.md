# AD-Diff: Understanding Autonomous Driving Datasets by Describing Differences between Image Subsets in Natural Language

[![Apache](https://img.shields.io/badge/License-Apache--2.0-green)](https://opensource.org/license/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)

This repository provides the source code and the benchmark tooling for our paper
"Understanding Autonomous Driving Datasets by Describing Differences between Image Subsets in Natural Language"
(see [Citation](#citation)).

Note: The code in this repository is licensed under Apache-2.0. The datasets are subject to separate, more restrictive
terms (see [Dataset Terms and Conditions](#dataset-terms-and-conditions)).

## Abstract

Understanding the composition of large-scale autonomous driving datasets is essential for safety, robustness, and reliable operation across domains.
For example, domain shift between locations could lead to the operating environment being misaligned with the training data, resulting in potentially dangerous performance degradation.
Yet, existing data analysis pipelines largely rely on metadata, predefined labels, or manual inspection, which provide limited semantic insight or do not scale.
This paper studies *set difference captioning*: given two subsets of images, the goal is to produce a natural-language hypothesis describing differences between the target and reference set.
To study this task under realistic conditions, we introduce a new benchmark, AD-Diff Bench, with differences diluted to arbitrary sparsity, multiple differences per set-pair, and set-pairs without a difference.
We adapt the task to autonomous driving by focusing on object-centric patches derived from object detection, which simplifies aggregation and enables attribution of differences to specific object instances or categories.
We compare subsampling approaches, which propose difference hypotheses from subsamples of the sets with or without a ranking stage, with approaches without subsampling, for which we adapt ProtoSim and HypotheSAEs.
Subsampling approaches fail for sparse differences, whereas HypotheSAEs retains most of its accuracy when only 1 in 100 images shows the difference.
We use open-weight models in our experiments to support reproducibility and ease of deployment.
The proposed benchmark and analysis provide a step towards practical, human-interpretable dataset introspection for autonomous driving datasets.

<img src="data/teaser.png"></img>

## Installation

1. Clone with the submodules: `git clone --recursive https://github.com/KIT-MRT/AD-Diff.git`
   (or `git submodule update --init --recursive` in an existing clone).
2. In a Python 3.12 environment: `pip install -r requirements.txt`.
3. For the approaches that compute embeddings in the client process (feature-based approaches, HypotheSAEs, ProtoSim),
   additionally install `torch`, `torchvision` and `transformers` with CUDA support, and
   `pip install -e external/HypotheSAEs` for HypotheSAEs.
   For the Claude arms: `pip install anthropic`.
4. Model servers: [vLLM](https://vllm.ai/), see [Model servers](#model-servers).

## Model servers

All models are served through OpenAI-compatible vLLM endpoints. We ran them on nodes with 4 A100 GPUs (40 GB each);
adapt the GPU ids and the tensor-parallel sizes to your hardware. Each service takes about 90 % of the memory of its
GPUs by default; pass `--gpu-memory-utilization` to put several services on one GPU.

1. Qwen3.8-27B, the VLM and LLM of all approaches (vLLM v0.28.0):
   ```
   docker run --runtime nvidia --gpus '"device=0,1,2,3"' -v ~/.cache/huggingface:/root/.cache/huggingface \
       --env "HF_TOKEN=$HF_TOKEN" -p 8000:8000 --ipc=host vllm/vllm-openai:v0.28.0 \
       --model Qwen/Qwen3.8-27B --reasoning-parser qwen3 --max-model-len 262144 \
       --tensor-parallel-size 4 --limit-mm-per-prompt.video 0 --mm-processor-cache-gb 0 \
       --mm-encoder-tp-mode data --scheduling-policy priority
   ```
   The feature-based approaches additionally need `--enable-mm-embeds`. Requests to Qwen3.8 can take long: set
   `AD_DIFF_CLIENT_TIMEOUT=1800` (seconds per attempt) in the client environment.
2. gpt-oss-120b, the judge:
   ```
   docker run --runtime nvidia --gpus '"device=4,5"' -v ~/.cache/huggingface:/root/.cache/huggingface \
       --env "HF_TOKEN=$HF_TOKEN" -p 8001:8000 --ipc=host vllm/vllm-openai:gptoss \
       --model openai/gpt-oss-120b --tensor-parallel-size 2
   ```
3. SigLIP 2, the ranker (a vLLM v0.13.0 build with patches for SigLIP 2):
   ```
   docker run --runtime nvidia --gpus '"device=6"' -v ~/.cache/huggingface:/root/.cache/huggingface \
       -v <benchmark data root>:<benchmark data root> --env "HF_TOKEN=$HF_TOKEN" -p 8090:8090 --ipc=host \
       juliantruetsch/vllm-openai-v0.13.0-siglip2-patch --port 8090 \
       --allowed-local-media-path <benchmark data root> --model google/siglip2-giant-opt-patch16-384 \
       --runner pooling --data-parallel-size 1 --mm-processor-cache-gb 0 \
       --chat-template /usr/local/lib/python3.12/dist-packages/vllm/transformers_utils/chat_templates/template_basic.jinja
   ```
   Sweeps with the sweep driver need a second SigLIP 2 server for text requests (see [Sweeps](#sweeps)).

Host names and ports are set per service on `main.py` and the sweep scripts (`--vlm-hostname`, `--proposer-llm-hostname`,
`--eval-llm-hostname`, `--clip-hostname`; `host[:port]`, several replicas comma-separated).


## Benchmark data: AD-Diff Bench

AD-Diff Bench has three splits (web-scraped, annotation-filtered, CLIP-filtered), a multiple-differences sub-split
and set-pairs without a difference for every split; differences can be diluted to any concentration and set-pairs made
noisy with the purity parameter.

Download the archives from [here](https://www.mrt.kit.edu/ad-diff-bench/). By downloading, you agree to comply with the
copyright and license terms at the end of this readme. Unpack them at the root of a fresh clone of this repository:

| Archive | Size | Content |
|---|---|---|
| `AD-Diff_Bench-v0.8.1-ad-datasets.tar.gz` | 736 MB | `configs/` and `data/ad-datasets/` (manifests and index sets, no images) of the annotation- and CLIP-filtered splits |
| `AD-Diff_Bench-v0.8.1-patches-{kitti,nuimages,zod}.tar.gz` | 218 MB, 2.6 GB, 14.9 GB | the image patches of the default variant C (enlarged crop, centred, black fill, no box) |
| `AD-Diff_Bench-v0.8.1-image-checksums.tar.gz` | 293 MB | size and sha256 of every image of every variant the paper uses |
| `AD-Diff_Bench-v0.8.1-web-scraped.tar.gz` | 2.7 MB | the web-scraped split's URL lists and its set-pairs without a difference |

Together 18.7 GB (26.4 GB unpacked). Their sha256 (`sha256sum -c` on a file with these lines checks the downloads):
```
c1fc4a2c2ee11ad110823965a79d3932965620ae6e54b13f8f2495b8c99033b2  AD-Diff_Bench-v0.8.1-ad-datasets.tar.gz
a0332e040b2095e16694cfaff3efe6d274d8f4435b2f2457d839e13f5ec4e8e4  AD-Diff_Bench-v0.8.1-image-checksums.tar.gz
e5a5fe40e444caa2c1295b071f860bfd8d223fda2f53f07e4877a949014359cf  AD-Diff_Bench-v0.8.1-patches-kitti.tar.gz
a8a6781f1036de1ba5e7d537a0eee8caf7c45d4e3f8a2bd7a21e4e750e3134f5  AD-Diff_Bench-v0.8.1-patches-nuimages.tar.gz
93fe4cf4053d9862e773989fc2f5af59e927a0a92aef8d5384f9961b7cce256c  AD-Diff_Bench-v0.8.1-patches-zod.tar.gz
4c8b2e49b43f1d59d9a5c63329a1fcc51693e8f195571f0c9c171e398fb0458d  AD-Diff_Bench-v0.8.1-web-scraped.tar.gz
```

`data_dir.json` names the benchmark locations; with `null` values (the default) they are `data/ad-datasets` and
`configs/` of this repository. If you unpack the annotation- and CLIP-filtered splits elsewhere, set `ad_data_dir` and
`config_dir` to that location.

The paper uses AD-Diff Bench v0.8.1 (earlier versions: see
[Previous benchmark releases](#previous-benchmark-releases)). The code that constructed the benchmark is available on
request.

### Further patch variants and Waymo

Only the default variant C of KITTI, nuImages and ZOD is shipped as images. The other variants of the image-context
ablation (tight crop N, red-box crop CR, full camera frames) and all Waymo images are recreated from the original
datasets with `data/recreate_benchmark_variants.py`. The license of the Waymo Open Perception Dataset does not
permit publishing derived images, so the Waymo patches must be recreated in any case:
1. Download the [Waymo Open Perception dataset v2.0](https://waymo.com/open/download/).
2. `pip install pyarrow` (the tool reads the dataset's parquet files directly; the Waymo Open Dataset tools of
   `data/waymo-requirements.txt` are only needed for `data/extract_image_patches.py`).
3. Recreate the images, one run per dataset:
   ```
   python data/recreate_benchmark_variants.py --data-root data/ad-datasets --dataset waymo --raw-root <Waymo v2.0 perception folder> \
       --checksums AD-Diff_Bench-v0.8.1/checksums/images_waymo.tsv.gz
   ```
   and likewise `--dataset kitti|nuimages|zod` with the KITTI 2D object, nuImages or ZOD Frames folder for their N, CR and
   full-frame variants (see `--help`). `--verify-only --variants pad0-5_c0-0-0` checks the downloaded C images.

The images are byte-identical to ours when rendered with the same Pillow / libjpeg-turbo versions (Pillow 12.3.0 and pyarrow 27.0.0 for Waymo).

### Web-scraped split

German copyright law does not permit us to distribute a dataset of copyrighted images. We instead publish the list of
URLs from which you can download the images used in the evaluations in the paper. The archive unpacks to
`data/AD-Diff_Bench/{easy,medium,hard}.jsonl` (the set-pairs with their image URLs) and
`data/pairedimagesets/AD-Diff_Bench/{null_difference,null_comparison}/` (the set-pairs without a difference and their
matching set-pairs with a difference). Please note that the images to which the URLs in this dataset point are
copyrighted. This dataset is provided for non-commercial research purposes only and may not be shared or distributed.

#### Web-scraped images from the paper
1. `cd data/pairedimagesets/`
2. `python get_shiftbench.py download-from-urls-and-release`

This writes the images and the set-pair files to `data/pairedimagesets/AD-Diff_Bench/` and the image list to
`data/pairedimagesets/AD-Diff_Bench.csv`, which the arms read. URLs that no longer work leave a set with fewer than
100 images, so results on a re-downloaded split can differ from ours.

#### New web scrape
Any URL dataset suffers from link rot. We therefore recommend a *new* web scrape for images matching the set
descriptions of AD-Diff Bench:
1. `cd data/pairedimagesets/`
2. `python get_shiftbench.py crawl --crawl-mode=images --base-dir=webcrawl-new-images`
3. `python get_shiftbench.py release --base-dir=webcrawl-new-images --benchmark-name=New_AD-Diff_Bench`
4. `python get_shiftbench.py release-csv --benchmark-name=New_AD-Diff_Bench`

## Running the approaches

### One set-pair

```bash
python main.py --config <benchmark config> --base-config configs/arms/<arm>.yaml
```

`--config` is any config of the benchmark (or your own, see below), `--base-config` the approach (default
`configs/base.yaml` = the two-stage image-based approach). The prompt's description of how the patches were prepared
(`context_mode`) is inferred from the config path. Results are logged to wandb (set `wandb: false` in the config to
disable).

### Sweeps

The sweep driver (`sweeps/sweep_driver.py`, documented in `docs/sweep_driver.md`) runs one or more sweep specs: every
set-pair of a split for one approach, with persistent workers, a result store on disk (resumable) and publishing to
wandb. `sweeps/specs/` holds the specs of all of the paper's sweeps,
grouped by table (`sweeps/specs/README.md`):

```bash
python -u sweeps/sweep_driver.py --store results/store \
    --sweep sweeps/specs/main_table/two_stage_image_based-annotation-seed1.yaml \
    --vlm-endpoints localhost:8000 --llm-endpoints localhost:8001 \
    --clip-endpoints localhost:8090 --clip-text-endpoints localhost:8091 --workers 4
```

The driver's workers send their requests to the same servers at the same time. `--clip-text-endpoints` names a second
SigLIP 2 server that receives only text requests: start it with the SigLIP 2 command of [Model servers](#model-servers),
adding `--max-num-seqs 1` and setting both `-p` and `--port` to another port (8091 above). The driver needs it for every
approach that ranks with SigLIP 2, because when vLLM batches text requests together with image requests, some text
embeddings come back wrong.

Only the driver runs the set-pairs without a difference and the multiple-differences sub-split. For single-difference
sweeps, the simple sweep scripts also work:

```bash
python sweeps/sweep_ad_datasets.py --bench-root configs/metadata_filtered/splits_with_ground_truth/patches_with_padding/pad0-5_color0-0-0/concentration_1_0 \
    --base-config configs/arms/two_stage_image_based.yaml --run-name <name> [--concentration 0.01] [--purity 1.0]
python sweeps/sweep_pairedimagesets.py --bench-root data/pairedimagesets/AD-Diff_Bench --benchmark-name AD-Diff_Bench \
    --base-config configs/arms/two_stage_image_based.yaml --run-name <name>
```

Diluted runs use the dilution variant of the annotation-filtered split (`.../concentration_0_001`, 172 set-pairs);
the CLIP-filtered split is `configs/clip_filtered/patches_with_padding/pad0-5_color0-0-0_aligned`.

### Evaluation after the run

- `tools/aggregate_results.py`: Acc@1 / Acc@5 (single difference) or concept recall, R-concept-recall and average
  precision (multiple differences) per approach, averaged over seeds, with bootstrap confidence intervals over set-pairs.
- `tools/null_eval.py`: the no-difference decision of every approach with a statistical test, per test, correction and
  level (the paper reports α = 0.05 and 0.25).
- `tools/table_markers.py`: paired bootstrap tests between approaches over set-pairs, Holm-corrected.

### Caching

Every model request is cached by the content of the request (prompt, sampling parameters, referenced images with their
modification time and size, server identity). Without configuration the cache is a local
LMDB under `cache/`; a shared Valkey server can be used for multi-node runs (see `serve/cache_backends.py`). Disable
caching with `USE_CACHE = False` in `serve/global_vars.py`. Fill the caption cache ahead of caption-based runs with
`tools/precompute_captions.py`.

## Reproducing the paper

`sweeps/specs/` contains the paper's sweeps, grouped by table (`sweeps/specs/README.md`). Notes:
- The ProtoSim arms and sweeps need our ProtoSim adapter (`external/ProtoSim`), which is not part of this release, and
  trained prototype banks (training corpus: `tools/make_protosim_bank_corpus.py`); contact us if you need them.
- HypotheSAEs on images and ProtoSim load DINOv3 ViT-L/16 from a local checkout of
  [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) with its weights: set `AD_DIFF_DINOV3_DIR`.
- The Claude arms need the Anthropic Message Batches workflow of `tools/claude_batch.py` and an Anthropic API key.
- The 800- and 1,250-caption Qwen3.8 arms need a YaRN-extended proposer server (see the arm files).

## Benchmark your own approach

To benchmark your own approach on AD-Diff Bench, inherit from the classes in `components/proposer.py` and
`components/ranker.py`:
- Two-stage: inherit from `SamplingProposer`, override `get_hypotheses()`, and use `CLIPRanker` or your own `Ranker`.
- Single-stage: as above, with `ranker.method: NullRanker`.
- Approaches that see the complete sets: inherit from `Proposer` and override `propose()`; you get all images of both
  sets; use `NullRanker` if your proposer ranks its hypotheses itself.

Register your class in `main.py`, copy an arm under `configs/arms/` and set `proposer.method` (and `ranker.method`).
Declare the difference modes your approach supports with `difference_modes` (`single`, `null`, `multi`).

## Previous benchmark releases

AD-Diff Bench v0.1 was published with the first release of this repository (commit `9b77800`). v0.8.1 rebuilds its
annotation-filtered split from a class hierarchy shared by KITTI, nuImages, Waymo and ZOD, adds patch variants, a
multiple-differences sub-split and set-pairs without a difference, and stamps the data with its version
(`BENCHMARK.json`, checked against each config's `benchmark_version`); the web-scraped split is unchanged. Unpack
v0.8.1 into a fresh clone rather than over v0.1, whose configs differ, and state the benchmark version when you report
results.

## Dataset Terms and Conditions
These are the terms of `terms-of-use.txt` on the download page. You must adhere to the following conditions if you
download this dataset (AD-Diff Bench, version 0.8.1):

### Web-scraped split
This dataset split consists of web-scraped URLs pointing to mostly copyrighted images. All of these images were publicly available on the web at the time the dataset was created. However, the images remain copyrighted, and all rights belong to their respective owners.

Please note that you are not allowed to share or distribute the URLs or any images downloaded from them. DO NOT UPLOAD THIS DATA TO ANY PUBLICLY ACCESSIBLE WEBSITE (including GitHub).

This dataset is intended for non-commercial research purposes only and may only be downloaded and used for this purpose.

### Annotation-filtered and CLIP-filtered splits
Image patches, set definitions, manifests and checksums in these splits inherit their license from the dataset from which they were derived:
- [KITTI](https://www.cvlibs.net/datasets/kitti/) ((c) Andreas Geiger, Philip Lenz, Christoph Stiller, Raquel Urtasun) is published under the [Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License](https://creativecommons.org/licenses/by-nc-sa/3.0/). Non-commercial use only.
- [nuImages](https://www.nuscenes.org/nuimages) ((c) by Motional AD Inc.) is published under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 License](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en). Non-commercial use only.
- [Zenseact Open Dataset (ZOD)](https://zod.zenseact.com/) is the property of Zenseact AB ((c) 2023 Zenseact AB) and is licensed under the [Creative Commons Attribution-ShareAlike 4.0 License](https://creativecommons.org/licenses/by-sa/4.0/). The ZOD image patches and the ZOD object table of this dataset are distributed under the same license. It permits commercial use, requires attribution and requires that adaptations are shared under the same license. As required by Zenseact AB, we reproduce their notice in full:
  > For this dataset, Zenseact AB has taken all reasonable measures to remove all personally identifiable information, including faces and license plates. To the extent that you like to request the removal of specific images from the dataset, please contact privacy@zenseact.com.

  The ZOD patches of this dataset are cut from ZOD's anonymized ("blur") camera images.
- [Waymo Open Dataset](https://waymo.com/open/) ((c) Waymo LLC) is published under the [Waymo Dataset License Agreement for Non-Commercial Use (March 2025)](https://waymo.com/open/terms/). This dataset contains no Waymo images; its Waymo manifests and checksums are derived from the Waymo Open Dataset:
  > This dataset was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at [waymo.com/open/terms](https://waymo.com/open/terms), and your access and use of such work are governed by the terms and conditions therein.

A configuration, set definition or report row that refers to objects of one of these datasets is subject to that dataset's terms. Except for the ZOD parts, the annotation-filtered and CLIP-filtered splits allow non-commercial use only.

### Privacy Notice

**Web-scraped split:** This split does not contain image files, but only URLs that reference images which were publicly available on the internet at the time of data collection.
If you believe that this split references personal data relating to you (e.g., images depicting you or your identifiable personal property), you may request the removal of the corresponding references. We recommend that you first contact the original publisher or website operator hosting the content and request deletion at the source. Once the content is removed from the originating website, it will no longer be accessible via the URLs of this split.

**Annotation-filtered and CLIP-filtered splits:** These splits contain image patches cut from the camera images of KITTI, nuImages and ZOD; for Waymo they contain no images, only manifests and checksums.
If you believe that these splits contain personal data relating to you, you may request the removal of the corresponding image patches. For the ZOD image patches, you may also contact Zenseact AB at privacy@zenseact.com (see their notice above).

**All splits:** Notwithstanding the above, you may exercise your rights by contacting us directly at [truetsch@fzi.de](mailto:truetsch@fzi.de). Upon receipt of a valid request, we will assess it in accordance with applicable data protection laws, and, where appropriate, remove the relevant references or image patches from our systems without undue delay.

Please note that this dataset is intended solely for non-commercial research purposes, except for the ZOD parts as stated above.

## Citation

If you use this repo in your research, please cite it as follows:
```
@misc{AD-Diff,
  title={Understanding Autonomous Driving Datasets by Describing Differences between Image Subsets in Natural Language},
  author={Truetsch, Julian and Hauser, Felix and Stiller, Christoph and Bieder, Frank},
  year={2026},
  note={Under review}
}
```
