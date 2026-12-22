"""Pre-caption the benchmark: fill the VLM caption cache (role `vlm`) for every distinct image of the given benchmark trees,
set files or image lists with EXACTLY the request every caption-based arm sends (components.proposer.caption_dataset: one
caption population per VLM model and patch register), against one or many VLM servers, so the sweeps' caption arms start
warm.

    python tools/precompute_captions.py --bench-root <configs>/concentration_0_001 --bench-root <configs>/concentration_1_0 \\
        --vlm-hostname node1:8000,node2:8000 --inflight 512 --shard 0/4        # one process of four, all servers
    python tools/precompute_captions.py --bench-root ... --check-only                 # cached? (key presence, no server)
    python tools/precompute_captions.py --bench-root ... --check-only --revalidate --vlm-hostname h:8000   # ...valid for THIS server?
    python tools/precompute_captions.py --image-dir data/AD-Diff_Bench/easy --web --vlm-hostname h:8000   # the web split (full_image prompt)
    python tools/precompute_captions.py --bench-root <tree> ... --write-paths images.txt      # just list the distinct images

Inputs. --bench-root: ad_datasets config trees; every group1 / group2 / dilution set of every config, the register from the config
path (main.infer_context_mode_from_path), index sets expanded in the config's data.patch_variant. --set-file: index sets
(`*.idxset.json`, needs --patch-variant) or patch manifests, with --context-mode. --image-dir / --paths-file: plain images with
--context-mode; --web = not a benchmark patch (the `full_image` caption prompt, as the web split runs). Images are deduplicated
by resolved path and sorted; --shard i/n takes every n-th, so processes on several machines partition the work without overlap
(identical concurrent requests are served once anyway: the VLM cache claims a miss). The captioner block (model, prompt[,
max_tokens]) is --arm's -- any caption arm gives the same block, which is the point (caption_plan refuses a per-arm budget).

Hits later. The sweeps hit these entries only if their servers match the ones used here: same served model name, the same
`/v1/models` id / root / max_model_len, vLLM version, AD_DIFF_CACHE_SALT* strings and render probe (serve/utils_general.py
get_server_fingerprint); a mismatch DELETES an entry on first contact. So run this against servers launched exactly as the
sweep's will be.

Resumable. A cached image is skipped (key presence, read in bulk); --revalidate also re-sends entries the live server would reject
(version, fingerprint, image stats), which get_vlm_output then deletes and re-queries as a sweep would. `dropped` = runaway captions
cut at the budget: returned as "" and NOT cached (every sweep re-requests them). `errors` = a chunk whose requests failed after
get_vlm_output's three attempts: logged, counted, the run goes on and exits 1 at the end (a rerun sends the misses only).
Concurrency: --inflight requests at once over all endpoints (caption_dataset's threads per chunk call x parallel chunk calls;
round-robin over the endpoints per request); AD_DIFF_INFLIGHT_VLM, if set, gates this process as it gates a sweep worker.
Honours AD_DIFF_CACHE_* (e.g. a shared Valkey server). Read-only apart from the cache.
"""
import argparse
import glob
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

DEFAULT_ARM = os.path.join(REPO, "configs", "arms", "two_stage_caption_based.yaml")
PRESENCE_BATCH = 5000


def _data_dir():
    with open(os.path.join(REPO, "data_dir.json")) as f:
        d = json.load(f).get("ad_data_dir")
    return os.path.expanduser(d) if d else os.path.join(REPO, "data", "ad-datasets")


def _abs_data(p, data_dir):
    return p if os.path.isabs(p) else os.path.abspath(os.path.join(data_dir, p))


def load_captioner(arm_path: str) -> dict:
    """The arm's `captioner` block (model, prompt[, max_tokens]); configs/base.yaml's when the arm has none."""
    with open(arm_path) as f:
        cap = (yaml.safe_load(f) or {}).get("captioner")
    if not cap:
        with open(os.path.join(REPO, "configs", "base.yaml")) as f:
            cap = yaml.safe_load(f)["captioner"]
    return dict(cap)


def parse_shard(s):
    if not s:
        return 0, 1
    i, n = (int(x) for x in s.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise SystemExit(f"--shard {s}: want i/n with 0 <= i < n")
    return i, n


def collect(args) -> dict:
    """{(context_mode, is_benchmark_patch): sorted distinct resolved image paths of this shard}."""
    from components import index_sets as IS
    from components import patch_views as PV
    from serve.utils_general import fast_realpath
    data_dir = args.data_dir or _data_dir()
    groups, set_cache = {}, {}

    def expand_set(rel, patch_variant):
        p = _abs_data(rel, data_dir)
        k = (p, patch_variant if IS.is_index_set_rel(p) else None)
        if k not in set_cache:
            if IS.is_index_set_rel(p):
                if not patch_variant:
                    raise SystemExit(f"{p} is an index set, which names no images by itself: the config / --patch-variant must name the variant")
                ents = IS.entries(IS.load(p), patch_variant)
            else:
                with open(p) as f:
                    ents = json.load(f)["patches"]
            set_cache[k] = [_abs_data(e["patchpath"], data_dir) for e in ents]
        return set_cache[k]

    for root in args.bench_root or []:
        import main as M      # the repo's own register inference (reads data_dir.json: this clone's benchmark)
        ys = sorted(glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True))
        if not ys:
            raise SystemExit(f"no configs under {root}")
        for y in ys:
            with open(y) as f:
                d = yaml.safe_load(f)["data"]
            cm = M.infer_context_mode_from_path(y)
            if cm is None:
                raise SystemExit(f"{y}: the path encodes no patch register (not a benchmark tree); use --set-file / --paths-file with --context-mode")
            for _k, rel in PV.config_sets(d):      # every set, incl. a multi-difference config's sub-targets (data.group1_dirs)
                groups.setdefault((cm, True), []).extend(expand_set(rel, d.get("patch_variant")))
    plain = (args.context_mode or "no_context", not args.web)
    if (args.set_file or args.image_dir or args.paths_file) and not args.web and not args.context_mode:
        raise SystemExit("--set-file / --image-dir / --paths-file need --context-mode (the patch register decides the caption prompt), or --web")
    for fset in args.set_file or []:
        groups.setdefault(plain, []).extend(expand_set(fset, args.patch_variant))
    for d in args.image_dir or []:
        groups.setdefault(plain, []).extend(sorted(glob.glob(os.path.join(d, args.glob), recursive=True)))
    for pf in args.paths_file or []:
        with open(pf) as f:
            groups.setdefault(plain, []).extend(line.strip() for line in f if line.strip())
    if not groups:
        raise SystemExit("no input images: pass --bench-root / --set-file / --image-dir / --paths-file")
    for (cm, _bp) in groups:
        if cm in PV.COORDINATE_CONTEXT_MODES:
            raise SystemExit(f"register {cm}: a coordinate register captions with each image's box (CAPTION_BBOX_LABEL), which an "
                             f"index set does not carry; not supported by this tool")
    i, n = parse_shard(args.shard)
    out = {}
    for reg, paths in groups.items():
        uniq = sorted({fast_realpath(p) for p in paths})
        uniq = uniq[i::n]
        if args.limit:
            uniq = uniq[:args.limit]
        out[reg] = uniq
    return out


def presence(keys, cache):
    """value or None per key, in bulk."""
    from serve.cache_backends import bulk_get
    out = []
    for s in range(0, len(keys), PRESENCE_BATCH):
        out.extend(bulk_get(cache, keys[s:s + PRESENCE_BATCH]))
    return out


def live_server(hostname, model, caption_max_tokens):
    """(vllm_version, fingerprint) of the first endpoint, as a caption request would record them."""
    from serve.endpoints import parse_endpoints
    from serve.global_vars import VLLM_PORT
    from serve.utils_general import get_server_fingerprint, get_server_version
    from serve.utils_vlm import vlm_extra_args
    host, port = parse_endpoints(hostname, VLLM_PORT)[0]
    kw = vlm_extra_args(model, False, True, caption_max_tokens).get("extra_body", {}).get("chat_template_kwargs")
    return get_server_version(host, port), get_server_fingerprint(host, port, model, "vlm", kw)


def classify(paths, keys, values, live):
    """(cached, stale, to_send): present and valid / present but the live server would reject it / absent. Without `live`,
    presence alone counts as cached (a pending marker counts as present)."""
    import serve.utils_vlm as V
    from serve.utils_general import image_stats_match
    cached, stale, to_send = [], [], []
    for p, k, v in zip(paths, keys, values):
        if v is None:
            to_send.append(p)
            continue
        if live is None or V._is_pending(v):
            cached.append(p)
            continue
        try:
            e = json.loads(v)
            ok = bool(e.get("content")) and e.get("vllm_version") == live[0] and e.get("server_fingerprint") == live[1] \
                and image_stats_match(e.get("image_stats"), [p])
        except (ValueError, TypeError, OSError):
            ok = False
        (cached if ok else stale).append(p)
    return cached, stale, to_send


def run_group(reg, paths, captioner, args, log=print) -> dict:
    import components.proposer as KP
    import serve.utils_vlm as V
    cm, is_bp = reg
    plan = KP.caption_plan(captioner, cm, is_bp)
    label = f"{cm}{'' if is_bp else '/full_image'}"
    log(f"[{label}] {len(paths)} images | model {plan['model']} | max_tokens {plan['caption_max_tokens']} | prompt {plan['prompt'][:90]!r}")
    res = dict(register=label, images=len(paths), cached_before=0, stale=0, sent=0, captioned=0, dropped=0, errors=0, seconds=0.0)
    if args.dry_run or not paths:
        return res
    keys = [V.vlm_request_key(**KP.caption_request({"path": p}, plan)) for p in paths]
    live = live_server(args.vlm_hostname, plan["model"], plan["caption_max_tokens"]) if (args.revalidate and args.vlm_hostname) else None
    cached, stale, to_send = classify(paths, keys, presence(keys, V.vlm_cache), live)
    res.update(cached_before=len(cached), stale=len(stale))
    to_send = stale + to_send
    log(f"[{label}] cached {len(cached)}" + (f" | stale for this server {len(stale)}" if live else "") + f" | to send {len(to_send)}")
    if args.check_only or not to_send:
        return res
    if not args.vlm_hostname:
        raise SystemExit("--vlm-hostname is required to caption")
    chunks = [to_send[s:s + args.chunk] for s in range(0, len(to_send), args.chunk)]
    parallel = max(1, math.ceil(args.inflight / KP.CAPTION_MAX_WORKERS))
    log(f"[{label}] {len(chunks)} chunks of <= {args.chunk} | {parallel} chunk calls x {KP.CAPTION_MAX_WORKERS} threads in flight | "
        f"endpoints {args.vlm_hostname}" + (f" | AD_DIFF_INFLIGHT_VLM={os.environ['AD_DIFF_INFLIGHT_VLM']} gates this process" if os.environ.get("AD_DIFF_INFLIGHT_VLM") else ""))
    t0 = time.time()
    done = 0

    def work(chunk):
        items = [{"path": p} for p in chunk]
        KP.caption_dataset(items, captioner, cm, args.vlm_hostname, is_bp)
        return len(items), sum(1 for it in items if not it["caption"])

    with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="chunk") as pool:
        futs = {pool.submit(work, c): c for c in chunks}
        for fut in as_completed(futs):
            chunk = futs[fut]
            try:
                n, n_drop = fut.result()
                res["captioned"] += n - n_drop
                res["dropped"] += n_drop
            except Exception as e:  # noqa: BLE001 -- counted and reported; the rerun sends the misses again
                logging.error(f"[{label}] chunk of {len(chunk)} failed: {type(e).__name__}: {e}")
                res["errors"] += len(chunk)
            done += len(chunk)
            res["sent"] = done
            dt = time.time() - t0
            eta = (len(to_send) - done) / (done / dt) if done and dt > 0 else float("nan")
            log(f"[{label}] {done}/{len(to_send)} | captioned {res['captioned']} dropped {res['dropped']} errors {res['errors']} | "
                f"{dt:.0f}s {done / dt:.1f} img/s | ETA {eta / 60:.0f} min", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-root", action="append", help="ad_datasets config tree(s): every set of every config, register from the path")
    ap.add_argument("--set-file", action="append", help="index set(s) / manifest(s), data-root relative or absolute (with --context-mode)")
    ap.add_argument("--patch-variant", default=None, help="for --set-file index sets (e.g. pad0-5_c0-0-0)")
    ap.add_argument("--image-dir", action="append")
    ap.add_argument("--glob", default="**/*.jpg")
    ap.add_argument("--paths-file", action="append")
    ap.add_argument("--context-mode", default=None, help="the patch register of --set-file / --image-dir / --paths-file images")
    ap.add_argument("--web", action="store_true", help="the images are not benchmark patches: the full_image caption prompt (the web split)")
    ap.add_argument("--arm", default=DEFAULT_ARM, help="the arm whose captioner block (model, prompt[, max_tokens]) is used; any caption arm is the same")
    ap.add_argument("--vlm-hostname", default=None, help="host[:port][,host[:port]...]: every VLM server to use, round-robin per request")
    ap.add_argument("--inflight", type=int, default=128, help="caption requests in flight over all endpoints")
    ap.add_argument("--chunk", type=int, default=256, help="images per caption_dataset call (progress granularity)")
    ap.add_argument("--shard", default=None, help="i/n: this process takes every n-th image (sorted), for several processes / nodes")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--check-only", action="store_true", help="count cached / missing; send nothing")
    ap.add_argument("--revalidate", action="store_true", help="with --vlm-hostname: a present entry the live server would reject counts as missing")
    ap.add_argument("--dry-run", action="store_true", help="enumerate and print the counts per register; touch no cache")
    ap.add_argument("--write-paths", default=None, metavar="FILE", help="write the distinct resolved images (all registers, this shard) one per line and exit (usable as --paths-file)")
    args = ap.parse_args(argv)
    from serve.global_vars import USE_CACHE
    if not USE_CACHE and not (args.dry_run or args.write_paths):
        raise SystemExit("USE_CACHE is off: nothing to warm (captions would not be stored)")
    captioner = load_captioner(args.arm)
    groups = collect(args)
    if args.write_paths:
        paths = sorted({p for v in groups.values() for p in v})
        with open(args.write_paths, "w") as f:
            f.write("".join(p + "\n" for p in paths))
        print(f"wrote {len(paths)} paths to {args.write_paths} (" + " ".join(f"{cm}{'' if bp else '/full_image'}={len(v)}" for (cm, bp), v in groups.items()) + ")")
        return 0
    print(f"captioner {json.dumps(captioner, sort_keys=True)} | shard {args.shard or '0/1'} | "
          + " ".join(f"{cm}{'' if bp else '/full_image'}={len(v)}" for (cm, bp), v in groups.items()), flush=True)
    results = [run_group(reg, paths, captioner, args) for reg, paths in groups.items()]
    tot = {k: sum(r[k] for r in results) for k in ("images", "cached_before", "stale", "sent", "captioned", "dropped", "errors", "seconds")}
    for r in results + [dict(tot, register="ALL")]:
        rate = f"{r['captioned'] / r['seconds']:.1f}" if r["seconds"] else "n/a"
        print(f"=== PRECAPTION SUMMARY register={r['register']} images={r['images']} cached_before={r['cached_before']} stale={r['stale']} "
              f"sent={r['sent']} captioned={r['captioned']} dropped={r['dropped']} errors={r['errors']} seconds={r['seconds']} captions_per_s={rate}", flush=True)
    return 1 if tot["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
