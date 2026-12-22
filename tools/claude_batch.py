#!/usr/bin/env python
"""Plan, count, submit, fetch and import the Claude requests of the Claude single-stage arms (serve/utils_claude.py).

The Claude answers are produced through the Message Batches API (half the price of the Messages API) and imported into the
cache, from which the sweep reads them; the sweep itself never calls the API.

    plan     python tools/claude_batch.py plan --spec S.yaml [S2.yaml ...] --out DIR [--indices 0,5,9] [--vlm-hostname H]
             Runs each config through the sweep worker's own path (sweep_enum flattening, main.prepare_run, seed_rngs,
             load_data, propose) with AD_DIFF_CLAUDE_PLAN set, so every Claude request is written exactly as the sweep
             will send it. Writes DIR/<sweep key>/<index>.json (one request per config: the arms run one round); configs
             already planned are skipped, so an interrupted plan can be rerun. Needs the data and the cache. The caption
             arms need the Qwen3.8 captioner server (--vlm-hostname): cached captions are validated against it, and
             captions missing from the cache are computed through it, as in a sweep.
    count    ... count --out DIR [--workers 4]
             count_tokens on every planned request (free); DIR/counts.json; prints input tokens and Batch-price cost per
             sweep.
    submit   ... submit --out DIR --sweeps K1 K2 --max-usd X
             Refuses unless every request is counted and the worst case (counted input + max_tokens of output, Batch
             prices) is at most X; skips requests already in the ledger; batches of at most 100,000 requests / 200 MB;
             DIR/batches.jsonl.
    fetch    ... fetch --out DIR   status of every batch, results of ended ones in DIR/results/.
    import   ... import --out DIR [--sweeps K1 ...] [--allow-extra-items]
             Writes each answer under its request key (role llm, first-write-wins) if it ended with end_turn and is a list
             of 1..5 '* ' bullets; reports every other result and exits 1 if there was one. --allow-extra-items (default
             off): a list of MORE than 5 bullets (every line still a bullet) is imported as it is and listed (EXTRA ITEMS);
             the judge reads the first 5 of it.
count, submit and fetch need network access to the Anthropic API and an API key, which the Anthropic SDK reads from the
environment (ANTHROPIC_API_KEY); the tool never prints it. plan and import need no API access.
Prices (Batch API, as of 2026-11): Claude Sonnet 5.5 $1 / MTok input, $5 / MTok output at any prompt length; Claude Haiku 5.5
$0.05 / $0.25 for a prompt up to 100,000 tokens and $0.25 / $1.25 for a longer one (the whole request at the higher price).
"""
import argparse
import glob
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
PRICE = {"claude-sonnet-5-5": ((None, 1.0, 5.0),),                        # Batch API $ per MTok: (prompt tokens up to, input, output)
         "claude-haiku-5-5": ((100_000, 0.05, 0.25), (None, 0.25, 1.25))}


def price(model, input_tokens):
    """(input $/MTok, output $/MTok) of a request of `model` with `input_tokens` prompt tokens (Batch API)."""
    for limit, pi, po in PRICE[model]:
        if limit is None or input_tokens <= limit:
            return pi, po
    raise AssertionError(model)


def request_usd(model, input_tokens, output_tokens):
    pi, po = price(model, input_tokens)
    return input_tokens / 1e6 * pi + output_tokens / 1e6 * po
MAX_BATCH_BYTES = 200 * 1024 * 1024
MAX_BATCH_REQUESTS = 100_000
MAX_ITEMS = 5                                 # every Claude arm asks for 5 concepts
HOSTS = {"clip_hostname": "localhost", "vlm_hostname": "localhost", "proposer_llm_hostname": "localhost", "eval_llm_hostname": "localhost"}


def _records(out, sweeps=None):
    recs = {}
    for f in sorted(glob.glob(os.path.join(out, "*", "[0-9][0-9][0-9][0-9].json"))):
        key = os.path.basename(os.path.dirname(f))
        if sweeps and key not in sweeps:
            continue
        r = json.load(open(f))
        if r.get("cached"):
            continue
        recs[r["custom_id"]] = dict(r, sweep=key)
    return recs


def _client():
    """The API client; the Anthropic SDK reads the API key from the environment (ANTHROPIC_API_KEY)."""
    import anthropic
    return anthropic.Anthropic(max_retries=6)


def _remove_plan_dir(pdir):
    for f in glob.glob(os.path.join(pdir, "*")):
        os.remove(f)
    os.rmdir(pdir)


def cmd_plan(a):
    import main as M
    import sweeps.sweep_enum as E
    import serve.utils_claude as UC
    want = {int(x) for x in a.indices.split(",")} if a.indices else None
    flat_root = tempfile.mkdtemp(prefix="claude-plan-flat-", dir=a.out)
    for spec_path in a.spec:
        spec = E.SweepSpec.load(spec_path)
        key = E.sweep_key(spec)
        enum = E.enumerate_configs(spec)
        sel = set(E.selected_indices(spec, len(enum["entries"])))
        sweep_name = E.new_sweep_name(spec)
        kdir = os.path.join(a.out, key)
        os.makedirs(kdir, exist_ok=True)
        n = 0
        for e in enum["entries"]:
            i = e["index"]
            if i not in sel or (want is not None and i not in want):
                continue
            target = os.path.join(kdir, f"{i:04d}.json")
            if os.path.exists(target):
                continue
            cfg_file = E.write_flat_config(spec, sweep_name, e, enum["info"], root=os.path.join(flat_root, key))
            pdir = tempfile.mkdtemp(prefix=f"{i:04d}-", dir=kdir)
            os.environ[UC.PLAN_ENV] = pdir
            try:
                args, _ = M.prepare_run(cfg_file, spec.base_config, dict(HOSTS, vlm_hostname=a.vlm_hostname), context_mode=spec.context_mode,
                                        ignore_missing_images=bool(spec.ignore_missing_images))
                args["wandb"] = False
                M.seed_rngs(args)
                d1, d2, _gn = M.load_data(args)
                hyps, d1, d2 = M.propose(args, d1, d2)
            except BaseException:
                _remove_plan_dir(pdir)     # nothing is written for this config; a rerun plans it again
                raise
            finally:
                del os.environ[UC.PLAN_ENV]
            lines = [l for f in glob.glob(os.path.join(pdir, "requests-*.jsonl")) for l in open(f) if l.strip()]
            if len(lines) > 1:
                raise SystemExit(f"{key} config {i}: {len(lines)} Claude requests; the Claude arms run one round (one request)")
            rec = json.loads(lines[0]) if lines else {"cached": True, "hypotheses": hyps}
            rec.update(index=i, cfg_path=e["cfg_path"], n_images=[len(d1), len(d2)])
            with open(target + ".tmp", "w") as fh:
                json.dump(rec, fh)
            os.replace(target + ".tmp", target)
            _remove_plan_dir(pdir)
            n += 1
        print(f"plan {key}: {n} config(s) planned under {kdir}")


def _count_one(client, rec):
    p = rec["params"]
    kw = {k: p[k] for k in ("system", "thinking", "output_config") if k in p}
    return rec["custom_id"], client.messages.count_tokens(model=p["model"], messages=p["messages"], **kw).input_tokens


def _counts(out):
    f = os.path.join(out, "counts.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def cmd_count(a):
    recs = _records(a.out)
    counts = _counts(a.out)
    todo = [r for cid, r in recs.items() if cid not in counts]
    client = _client()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (cid, n) in enumerate(pool.map(lambda r: _count_one(client, r), todo)):
            counts[cid] = n
            if (i + 1) % 50 == 0:
                json.dump(counts, open(os.path.join(a.out, "counts.json"), "w"))
    json.dump(counts, open(os.path.join(a.out, "counts.json"), "w"))
    _cost_table(recs, counts)


def _cost_table(recs, counts):
    by = {}
    for cid, r in recs.items():
        s = by.setdefault(r["sweep"], {"n": 0, "in": 0, "out_max": 0, "counted": 0, "usd_in": 0.0, "usd_out": 0.0})
        s["n"] += 1
        s["out_max"] += r["params"]["max_tokens"]
        if cid in counts:
            s["counted"] += 1
            s["in"] += counts[cid]
            pi, po = price(r["params"]["model"], counts[cid])
            s["usd_in"] += counts[cid] / 1e6 * pi
            s["usd_out"] += r["params"]["max_tokens"] / 1e6 * po
    print("| sweep | requests | counted | input tokens | mean / request | input $ (Batch) | output $ worst case |")
    print("|---|---|---|---|---|---|---|")
    tot_in = tot_out = 0.0
    for k, s in sorted(by.items()):
        usd_in, usd_out = s["usd_in"], s["usd_out"]
        tot_in += usd_in
        tot_out += usd_out
        print(f"| {k} | {s['n']} | {s['counted']} | {s['in']:,} | {s['in'] // max(1, s['counted']):,} | ${usd_in:.2f} | ${usd_out:.2f} |")
    print(f"total input ${tot_in:.2f}; output at most ${tot_out:.2f} (max_tokens on every request)")


def cmd_submit(a):
    recs = _records(a.out, set(a.sweeps))
    if {r["sweep"] for r in recs.values()} != set(a.sweeps):
        raise SystemExit(f"no planned requests for {sorted(set(a.sweeps) - {r['sweep'] for r in recs.values()})}")
    counts = _counts(a.out)
    missing = [cid for cid in recs if cid not in counts]
    if missing:
        raise SystemExit(f"{len(missing)} request(s) not counted yet; run count first")
    ledger = os.path.join(a.out, "batches.jsonl")
    done = {cid for l in (open(ledger) if os.path.exists(ledger) else []) for cid in json.loads(l)["custom_ids"]}
    todo = [r for cid, r in recs.items() if cid not in done]
    worst = sum(request_usd(r["params"]["model"], counts[r["custom_id"]], r["params"]["max_tokens"]) for r in todo)
    print(f"{len(todo)} request(s) to submit ({len(recs) - len(todo)} already submitted); worst case ${worst:.2f} at Batch prices")
    if worst > a.max_usd:
        raise SystemExit(f"worst case ${worst:.2f} exceeds --max-usd {a.max_usd}; nothing submitted")
    from anthropic.types.messages.batch_create_params import Request
    client = _client()
    chunk, size = [], 0
    def flush():
        nonlocal chunk, size
        if not chunk:
            return
        b = client.messages.batches.create(requests=[Request(custom_id=r["custom_id"], params=r["params"]) for r in chunk])
        with open(ledger, "a") as fh:
            fh.write(json.dumps({"batch_id": b.id, "custom_ids": [r["custom_id"] for r in chunk],
                                 "sweeps": sorted({r["sweep"] for r in chunk}), "created_at": str(b.created_at)}) + "\n")
        print(f"submitted batch {b.id}: {len(chunk)} request(s)")
        chunk, size = [], 0
    for r in todo:
        n = len(json.dumps(r["params"]))
        if chunk and (size + n > MAX_BATCH_BYTES or len(chunk) >= MAX_BATCH_REQUESTS):
            flush()
        chunk.append(r)
        size += n
    flush()


def cmd_fetch(a):
    client = _client()
    ledger = os.path.join(a.out, "batches.jsonl")
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    tot = {"in": 0, "out": 0, "usd": 0.0}
    for line in open(ledger):
        bid = json.loads(line)["batch_id"]
        res = os.path.join(a.out, "results", f"{bid}.jsonl")
        b = client.messages.batches.retrieve(bid)
        print(f"{bid}: {b.processing_status} {b.request_counts}")
        if b.processing_status != "ended" or os.path.exists(res):
            continue
        with open(res + ".tmp", "w") as fh:
            for r in client.messages.batches.results(bid):
                d = {"custom_id": r.custom_id, "type": r.result.type}
                if r.result.type == "succeeded":
                    d["message"] = r.result.message.to_dict()
                else:
                    d["detail"] = r.result.to_dict()
                fh.write(json.dumps(d) + "\n")
        os.replace(res + ".tmp", res)
    for f in glob.glob(os.path.join(a.out, "results", "*.jsonl")):
        for l in open(f):
            m = json.loads(l).get("message") or {}
            u = m.get("usage") or {}
            tot["in"] += u.get("input_tokens", 0)
            tot["out"] += u.get("output_tokens", 0)
            if m:
                tot["usd"] += request_usd(m.get("model"), u.get("input_tokens", 0), u.get("output_tokens", 0))
    print(f"fetched so far: {tot['in']:,} input, {tot['out']:,} output tokens = ${tot['usd']:.2f} at Batch prices")


def cmd_import(a):
    import serve.utils_claude as UC
    from serve.utils_llm import llm_cache
    recs = _records(a.out, set(a.sweeps) if a.sweeps else None)
    put = refused = extra = 0
    for f in sorted(glob.glob(os.path.join(a.out, "results", "*.jsonl"))):
        bid = os.path.basename(f)[:-6]
        for l in open(f):
            d = json.loads(l)
            rec = recs.get(d["custom_id"])
            if rec is None:
                continue
            msg = d.get("message") or {}
            why = None
            if d["type"] != "succeeded":
                why = f"result {d['type']}"
            elif msg.get("stop_reason") != "end_turn":
                why = f"stop_reason {msg.get('stop_reason')}"
            else:
                text = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")
                try:
                    items = UC.validate_answer(text, MAX_ITEMS, allow_extra_items=a.allow_extra_items)
                    if len(items) > MAX_ITEMS:
                        extra += 1
                        print(f"EXTRA ITEMS {rec['sweep']} config {rec['index']} ({d['custom_id']}): {len(items)} bullets, "
                              f"imported as they are (the judge reads the first {MAX_ITEMS})")
                except ValueError as e:
                    why = str(e)
            if why:
                refused += 1
                print(f"NOT IMPORTED {rec['sweep']} config {rec['index']} ({d['custom_id']}): {why}")
                continue
            llm_cache.put_if_absent(rec["key"], UC.cache_entry(rec, msg, bid))
            put += 1
    print(f"import: {put} answer(s) written (first-write-wins), {extra} of them with more than {MAX_ITEMS} bullets, {refused} refused")
    if refused:
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--spec", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--indices")
    p.add_argument("--vlm-hostname", default="localhost",
                   help="the Qwen3.8 captioner server(s), host[:port][,host[:port]...] (default localhost, port AD_DIFF_VLLM_PORT "
                        "or 8000): caption arms validate cached captions against it and compute missing ones through it")
    for name in ("count", "submit", "fetch"):
        q = sub.add_parser(name); q.add_argument("--out", required=True)
        if name == "count":
            q.add_argument("--workers", type=int, default=4)
        if name == "submit":
            q.add_argument("--sweeps", nargs="+", required=True); q.add_argument("--max-usd", type=float, required=True)
    q = sub.add_parser("import"); q.add_argument("--out", required=True); q.add_argument("--sweeps", nargs="*")
    q.add_argument("--allow-extra-items", action="store_true",
                   help="import a list of more than 5 '* ' bullets as it is (default: refuse it, exit 1)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    {"plan": cmd_plan, "count": cmd_count, "submit": cmd_submit, "fetch": cmd_fetch, "import": cmd_import}[a.cmd](a)


if __name__ == "__main__":
    main()
