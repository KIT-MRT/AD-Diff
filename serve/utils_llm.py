# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import json
import logging
import os
import re
import time
from typing import List

import lmdb

from serve.global_vars import LLM_CACHE_FILE, VLLM_PORT, USE_CACHE
from serve.endpoints import resolve_endpoint, server_slot
from serve.utils_general import get_from_cache, save_to_cache, delete_from_cache, get_openai_client, get_server_version, get_server_fingerprint, open_cache, check_server_identity
from serve.cache_backends import claim_leased, end_claim, store_claimed   # claims are short leases renewed while the claimant works
from serve.llm_sampling_params import llm_sampling_params

logging.basicConfig(level=logging.INFO)

if USE_CACHE:
    llm_cache = open_cache("llm", LLM_CACHE_FILE)

# ---- a cache miss is CLAIMED once across workers ----------------------------------------------------------------------------
# The in-flight claim of serve/utils_vlm.py on the llm role. Arms that share their proposals send IDENTICAL judge requests at
# about the same time; without a claim each would draw its own sampled verdict and first-write-wins would keep one of them at
# random, so the arms' verdicts on identical hypotheses would be independent draws and a logged verdict not necessarily the
# cached one. A miss writes a pending marker under the key (SET NX with expiry on Valkey, put-if-absent on LMDB) and calls the
# server only if the claim succeeded; a worker that finds the marker polls for the value instead, claims again when the marker
# is gone (the claimant stored nothing and released it: every exit without a stored value releases -- a transport failure, a
# truncated answer, leaked harmony markup, an answer outside from_choices, any exception) and calls the server itself only
# after outwaiting a marker twice (its claimant died without releasing; the answer then replaces the stale marker). Keys and
# stored values do not depend on the claim; nothing changes with the cache off, with a degraded Valkey (claim = True) or with
# a cache object that has no claim (test doubles). Within one config the judge's in-flight requests are different hypotheses,
# i.e. different keys: claims collide only between arms judging the same hypothesis at once.
LLM_PENDING_KEY = "__pending__"
LLM_CLAIM_TTL_S = 1800        # the longest a claimant holds a marker (its MAX HOLD; the marker is a CLAIM_LEASE_S lease renewed until then)
LLM_CLAIM_WAIT_S = 1800.0     # how long a waiter outwaits a marker before calling the server itself (a claimant killed mid-request)
LLM_CLAIM_POLL_CAP_S = 1.0    # the waiter's poll backs off 0.2 s x 1.5 up to this cap (judge generations take seconds, so a
                              # waiter's tail stays below a second)
_PENDING = object()           # _get_cached_llm_output: "another worker is answering this very request"


def _pending_marker() -> str:
    return json.dumps({LLM_PENDING_KEY: True, "by": f"{os.uname().nodename}:{os.getpid()}", "t": time.time()})


def _is_pending(raw) -> bool:
    if raw is None or LLM_PENDING_KEY not in raw:
        return False
    try:
        return bool(json.loads(raw).get(LLM_PENDING_KEY))
    except (json.JSONDecodeError, AttributeError):
        return False


class TruncatedLLMOutputError(RuntimeError):
    """The server stopped before finishing (finish_reason != "stop") -- the text path's twin of
    serve.utils_vlm.TruncatedVLMOutputError. Same contract: a RuntimeError subclass; its own name so
    the retry loop below can refuse to retry it and log readers can tell it from a transport fault;
    never cached, because save_to_cache is first-write-wins and a cut hypothesis list cached once
    would be replayed forever.
    """


# What to do when the LLM stops because it hit max_tokens: "raise" (default, the repo's fail-fast
# policy) or "partial" (return the text that arrived, for a caller that only consumes a prefix of
# it, like the VLM path's `truncated_list_keep_first`). No "drop": nothing on this path consumes a
# caption whole. Client-side handling only -- not part of the request payload, so no cache key moves.
_TRUNCATION_MODES = ("raise", "partial")


# ---- leaked harmony markup -----------------------------------------------------------------------
# gpt-oss speaks the harmony format and vLLM normally parses it, but occasionally returns the WHOLE
# envelope as message.content. Observed (gpt-oss-120b, vLLM 0.25.1, the judge with from_choices):
#     '<|start|>assistant<|channel|>final 0<|return|>'
#     '<|start|>assistant<|channel|>final 1<|return|>'
# Note the absence of any <|message|> token in the real samples -- a bare space between `final` and
# the digit -- which is why that token is OPTIONAL in the pattern.
#
# The guard exists because of the CACHE, not because of the transient. save_to_cache is
# first-write-wins under a deterministic key, so one such response cached once would be replayed for
# that request forever. It keys on harmony markup only; a from_choices answer that is simply not in
# the choice set is handled separately (see the note at the save_to_cache call).
_HARMONY_SPECIAL_TOKEN = re.compile(r"<\|[a-z_]+\|>")
_HARMONY_SEGMENT = re.compile(
    r"<\|channel\|>\s*(?P<channel>[A-Za-z_]+)\s*(?:<\|message\|>)?\s*(?P<body>.*?)\s*"
    r"(?=<\|(?:return|end|start|channel)\|>|$)",
    re.DOTALL,
)


def _looks_like_harmony_markup(text) -> bool:
    """True when `text` still carries harmony special tokens (i.e. it was never parsed).

    Deliberately narrower than `<|...|>`: the body must be lowercase-plus-underscore with no spaces,
    digits or capitals, so ordinary prose containing angle brackets -- `"x <| y |> z"` -- is not
    flagged. A caption that genuinely contained `<|foo|>` would be refused caching, not mangled.
    """
    return bool(text) and bool(_HARMONY_SPECIAL_TOKEN.search(text))


def _answer_in_choices(response, from_choices) -> bool:
    """True when a constrained call's answer really is one of its choices.

    Compared on the stripped string, because a server that honours the constraint can still add
    surrounding whitespace, and that is not the failure this guards against. Deliberately NOT
    case-insensitive and NOT fuzzy: `from_choices` is an exact-match contract, and a matcher that
    accepted "Yes." or "yes" would cache an answer the caller's own parser may still reject --
    reintroducing the poisoning this exists to prevent, just more rarely.
    """
    if not from_choices:
        return True
    return response is not None and response.strip() in {str(c) for c in from_choices}


def unwrap_leaked_harmony(content):
    """The `final` channel's text when a whole harmony envelope arrived as the content, else `content`.

    Conservative on purpose: does nothing unless the text actually contains a `<|channel|>` marker,
    and returns the original unchanged if no `final` channel is present or if what it extracted is
    empty or still carries markup -- those cases are caught by the do-not-cache guard rather than
    silently turned into a plausible-looking answer. `analysis` channels are dropped, matching what
    the server does when it parses correctly.
    """
    if not content or "<|channel|>" not in content:
        return content
    finals = [m.group("body") for m in _HARMONY_SEGMENT.finditer(content)
              if m.group("channel") == "final"]
    unwrapped = "\n".join(body.strip() for body in finals if body.strip()).strip()
    if not unwrapped or _looks_like_harmony_markup(unwrapped):
        return content
    return unwrapped


def _get_cached_llm_output(key: str, vllm_version: str, fingerprint: str):
    """(content, reasoning) of a valid entry; None on a miss (an invalid entry is deleted first); _PENDING while another worker
    holds the key -- a reader never deletes a marker, its claimant replaces or releases it."""
    cached_value = get_from_cache(key, llm_cache)
    if cached_value is None:
        return None
    if _is_pending(cached_value):
        return _PENDING
    return _validate_llm_entry(key, cached_value, vllm_version, fingerprint)


def _validate_llm_entry(key: str, cached_value: str, vllm_version: str, fingerprint: str) -> tuple[str, str] | None:
    try:
        cached = json.loads(cached_value)
        content, reasoning, cached_version = cached["content"], cached["reasoning"], cached["vllm_version"]
        cached_fingerprint = cached["server_fingerprint"]
    except (json.JSONDecodeError, KeyError, TypeError):
        # Entry was written under an older value schema (the key format didn't change, only what's
        # stored under it did) -- treat as a miss rather than crashing on a caching-layer
        # implementation detail. Deleted so the re-query below can actually repopulate it; see
        # delete_from_cache().
        logging.warning("LLM cache entry uses an outdated/incompatible format -- treating as a miss.")
        delete_from_cache(key, llm_cache)
        return None
    check_server_identity("LLM", cached_version, vllm_version, cached_fingerprint, fingerprint)   # an unidentified server never invalidates an entry
    if cached_version != vllm_version:
        # A cache hit on identical request content doesn't guarantee an identical response if the
        # server itself changed underneath it (e.g. a decoding bug fixed between vLLM versions).
        logging.warning(
            f"LLM cache entry was cached under vLLM version {cached_version!r}, but the server is now "
            f"running {vllm_version!r} -- treating as a miss and re-querying."
        )
        delete_from_cache(key, llm_cache)
        return None
    if cached_fingerprint != fingerprint:
        # Same vLLM version, but the server now renders this request differently or resolves
        # different sampling defaults for it -- see get_server_fingerprint().
        logging.warning(
            f"LLM cache entry was cached under a different server fingerprint ({cached_fingerprint} "
            f"!= {fingerprint}): the chat template, tokenizer, or the sampling defaults the server "
            f"fills in for unset parameters have changed -- treating as a miss and re-querying."
        )
        delete_from_cache(key, llm_cache)
        return None
    if _looks_like_harmony_markup(content):
        # Poison written before the guard below existed: an entry whose content is a whole unparsed
        # harmony envelope. first-write-wins means it can never be overwritten in place, so without
        # this the request is permanently unanswerable and the failure survives every rerun looking
        # like a fresh one. Delete and report a miss, so the poison self-heals on contact.
        logging.warning(
            f"LLM cache entry contains unparsed harmony markup ({content[:120]!r}) -- a serialization "
            f"defect cached before this was guarded. Deleting and re-querying."
        )
        delete_from_cache(key, llm_cache)
        return None
    if cached.get("finish_reason") not in (None, "stop"):
        # Defensive: the write path below never caches a truncated generation, so this only fires
        # on an entry written by something else. Entries from before the guard carry no
        # finish_reason at all (None) and are accepted as before -- a cut list cached back then
        # cannot be told from a healthy one.
        logging.warning(
            f"LLM cache entry records finish_reason={cached.get('finish_reason')!r}, i.e. a truncated "
            f"generation -- treating as a miss, deleting and re-querying."
        )
        delete_from_cache(key, llm_cache)
        return None
    return content, reasoning


def _wait_for_claimant(key: str, vllm_version: str, fingerprint: str) -> tuple[str, str] | None:
    """The answer another worker is producing for this key, or None when its marker is gone (released: it stored nothing),
    when the value it stored is not valid for us, or after LLM_CLAIM_WAIT_S (a claimant that died without releasing)."""
    t0 = time.time()
    deadline, delay = t0 + LLM_CLAIM_WAIT_S, 0.2
    while time.time() < deadline:
        time.sleep(delay)
        delay = min(delay * 1.5, LLM_CLAIM_POLL_CAP_S)
        raw = get_from_cache(key, llm_cache)
        if raw is None:
            logging.info(f"LLM cache: the worker answering this request released its claim after {time.time() - t0:.0f} s; calling the server here")
            return None
        if _is_pending(raw):
            continue
        got = _validate_llm_entry(key, raw, vllm_version, fingerprint)
        if got is not None:
            logging.info(f"LLM cache: used another worker's answer after waiting {time.time() - t0:.1f} s")
        return got
    logging.warning(f"LLM cache: waited {LLM_CLAIM_WAIT_S:.0f} s for another worker's answer to this request; calling the server here")
    return None


def _store_llm_output(key: str, value: str, claimed: bool, takeover: bool, marker) -> None:
    """The answer under the key, first-write-wins. A claimant first removes its OWN marker (checked: on Valkey an
    expired marker may have been re-claimed by another worker, whose marker then stays and whose answer wins); a takeover removes
    whatever pending marker is there (its claimant is dead; on LMDB a marker never expires)."""
    if claimed or takeover:
        raw = get_from_cache(key, llm_cache)
        if raw is not None and (_is_pending(raw) if takeover else raw == marker):
            store_claimed(llm_cache, key, raw, value)   # marker -> value atomically, the key never empty
            return
    save_to_cache(key, value, llm_cache)


def _release_claim(key: str, marker: str) -> None:
    """A claimant that stores nothing (a failed request, a truncated answer, an unparseable or unconstrained answer, an
    exception) frees the key for the waiters."""
    try:
        if get_from_cache(key, llm_cache) == marker:
            delete_from_cache(key, llm_cache)
    except Exception as e:      # never mask the exception that brought us here
        logging.warning(f"LLM cache: could not release the pending marker: {e}")


def get_llm_output(prompt: str, model: str, vllm_hostname: str, think: bool = False, greedy = False, from_choices = None, system_prompt = None, use_cache: bool = True,
                   on_truncation: str = "raise", max_tokens: int | None = None, structured_output=None,
                   presence_penalty: float | None = None) -> tuple[str, str]:
    # presence_penalty: an arm's proposer.presence_penalty in place of the model entry's, on greedy and sampled calls alike
    # (serve.utils_vlm.presence_penalty_override validates it). None leaves the payload, and so the cache key, unchanged.
    # structured_output: an arm's proposer.structured_output, the SAME spec and regex as the image path
    # (serve.utils_vlm.structured_output_regex: e.g. {bullets: 5} = exactly five "* " lines), for the caption
    # single-stage arm's list. None leaves the payload, and so the cache key, unchanged.
    if on_truncation not in _TRUNCATION_MODES:
        raise ValueError(f"on_truncation must be one of {_TRUNCATION_MODES}, got {on_truncation!r}")
    if structured_output is not None and from_choices:
        raise ValueError("structured_output and from_choices both constrain the answer; pass one")
    if presence_penalty is not None:
        from serve.utils_vlm import presence_penalty_override   # (lazy, as structured_output_regex below)
        presence_penalty = presence_penalty_override(presence_penalty)   # a bad value raises here, not inside the retry loop
    # Always route to the local, OpenAI-compatible vLLM server, even for model names (e.g.
    # "gpt-3.5-turbo", "gpt-4") that meant "call the OpenAI API" in the upstream VisDiff code: no call
    # through this function reaches a proprietary API (Claude arms go through serve/utils_claude.py).
    vllm_hostname, port = resolve_endpoint(vllm_hostname, VLLM_PORT)   # `host[:port][,host[:port]...]`: one replica per call
    client = get_openai_client(os.getenv("OPENAI_API_KEY", "42"), f"http://{vllm_hostname}:{port}/v1")
    # Skipped entirely when caching is off (USE_CACHE=False, e.g. prompt/feature dev) so that mode
    # doesn't pick up a hard dependency on /version being reachable.
    # use_cache: a per-call opt-out of reading and writing the cache, on top of the global USE_CACHE
    # switch (the judge, for example, uses the cache only on its first attempt and asks the server
    # directly when it retries).
    cache_enabled = USE_CACHE and use_cache
    vllm_version = get_server_version(vllm_hostname, port) if cache_enabled else None
    system_messages = [{"role": "system", "content": system_prompt}] if system_prompt is not None else []
    if "gpt-oss" in model.lower():
        messages=[]
        if think:
            assert llm_sampling_params['gpt-oss']['thinking']['reasoning_effort'] in ["low", "medium", "high", None], "Invalid reasoning effort level."
            if llm_sampling_params['gpt-oss']['thinking']['reasoning_effort'] is not None:
                messages.append({"role": "system", "content": f"Reasoning: {llm_sampling_params['gpt-oss']['thinking']['reasoning_effort']}."})
        messages.extend(system_messages)
        messages.append({"role": "user", "content": prompt})
    else:
        messages = system_messages + [
        {"role": "user", "content": prompt}
        ]

    claimed = takeover = False      # this call holds the key's pending marker / replaces a dead claimant's
    marker = None
    stored = False
    try:
        for _ in range(3):
            try:
                # Model-name dispatch below only recognizes locally-served model families; an
                # unrecognized name (e.g. a stale "gpt-3.5-turbo"/"gpt-4"/"vicuna" default carried over
                # from a baseline's own upstream code, now meaningless since those routed to pre-1.0
                # openai SDK calls that no longer exist on openai>=1.80) raises a clear ValueError below
                # instead of silently misrouting or crashing on a removed API.
                assert not ("thinking" in model.lower() and not think or "instruct" in model.lower() and think), "Instruct models cannot think, thinking models must think."
                # Same "qwen3" vs "qwen3-vl" substring trap already found and fixed in get_vlm_output
                # (serve/utils_vlm.py) -- "qwen3-vl" contains "qwen3" as a substring, so it must be
                # checked first or a text-only call routed through this (non-image) function with a
                # Qwen3-VL model name (e.g. LLMProposer's get_differences(), or any get_llm_output call
                # with unspecified greedy/think) silently gets Qwen3-0.6B-tuned sampling params instead
                # of its own (currently default-params) entry.
                if "qwen3-vl" in model.lower():
                    llm_param_set = llm_sampling_params["qwen3-vl"]
                elif "qwen3.8" in model.lower():
                    # before the generic "qwen3" entry, which would hand a Qwen3.8 text call Qwen3-0.6B's 256-token budget
                    llm_param_set = llm_sampling_params["qwen3.8"]
                elif "qwen3" in model.lower():
                    llm_param_set = llm_sampling_params["qwen3"]
                elif "deepseek" in model.lower():
                    llm_param_set = llm_sampling_params["deepseek"]
                elif "gpt-oss" in model.lower():
                    llm_param_set = llm_sampling_params["gpt-oss"]
                elif "glm" in model.lower():
                    llm_param_set = llm_sampling_params["glm"]
                else:
                    raise ValueError(f"Model {model} not supported.")
                llm_param_set = llm_param_set["thinking" if think else "non_thinking"]
                if greedy and not think:
                    extra_args = dict(
                        max_tokens=llm_param_set["max_tokens"] if llm_param_set else 2048,
                        temperature=0.,
                        top_p=0.1,
                        extra_body={
                            "top_k": 1,
                            "chat_template_kwargs": {"enable_thinking": False},
                    },
                    )
                    # An entry's presence penalty rides on greedy calls too, as in vlm_extra_args. Greedy decoding is still
                    # deterministic -- argmax over the PENALISED logits -- and the penalty is what curbs Qwen3.8's runaways.
                    # Only entries that define one are affected (qwen3.8: 1.5); Qwen3-VL's empty entry and gpt-oss send none.
                    if llm_param_set and llm_param_set.get("presence_penalty") is not None:
                        extra_args["presence_penalty"] = llm_param_set["presence_penalty"]
                elif not greedy:
                    if llm_param_set: # explicit params
                        extra_args = dict(
                            max_tokens=llm_param_set["max_tokens"],
                            temperature=llm_param_set["temperature"],
                            top_p=llm_param_set["top_p"],
                            extra_body={
                                "top_k": llm_param_set["top_k"],
                                "chat_template_kwargs": {"enable_thinking": think},
                            },
                        )
                        if llm_param_set.get("presence_penalty") is not None:
                            extra_args["presence_penalty"] = llm_param_set["presence_penalty"]
                    else: # default params -- e.g. "qwen3-vl"'s entry, left empty deliberately
                        extra_args = dict(
                            max_tokens=81920 if think else 2048,
                            extra_body={
                                "chat_template_kwargs": {"enable_thinking": think},
                            },
                        )
                else:
                    raise ValueError("Invalid combination of greedy and think parameters, you shouldn't think greedily, it results in nonsense.")
                if from_choices is not None and len(from_choices) > 0:
                    if len(from_choices) == 1:
                        logging.warning("Only one choice provided, not much to choose from.")
                    # Send BOTH keys, because different vLLM builds each know only one of them.
                    # Measured with a prompt that invites prose plus choices ("0","1","2"):
                    #
                    #   gpt-oss    vLLM 0.10.2   structured_outputs -> free prose (absent from its
                    #     (judge)                  request schema; the server ignores the field)
                    #                            guided_choice      -> constrained
                    #                            both               -> constrained
                    #   Qwen3-VL   vLLM 0.11.0   both keys present in the schema, NEITHER constrains
                    #
                    # Sending both is safe: each build ignores the key it does not know, and 0.11.0
                    # accepts guided_choice without error. Where neither key binds, the answer is checked
                    # against the choices before it is cached (see the note at the save_to_cache call).
                    extra_args["extra_body"]["structured_outputs"] = {"choice": list(from_choices)}
                    extra_args["extra_body"]["guided_choice"] = list(from_choices)

                if structured_output is not None:
                    from serve.utils_vlm import structured_output_regex
                    extra_args.setdefault("extra_body", {})["structured_outputs"] = {"regex": structured_output_regex(structured_output)}
                # A caller's completion budget overrides the entry's. None leaves the payload, and so the cache key, unchanged.
                if max_tokens is not None:
                    extra_args["max_tokens"] = int(max_tokens)
                if presence_penalty is not None:
                    extra_args["presence_penalty"] = presence_penalty   # validated above, before any attempt
                create_kwargs = dict(model=model, messages=messages, **extra_args)
                # Cache key is the actual request payload -- computed here, right before the call, from
                # whatever create_kwargs ends up being, rather than a hand-picked list of this function's
                # own parameters. A hand-picked list silently misses any parameter (existing or future)
                # that affects the request but isn't added to the list by hand; keying on the payload
                # itself structurally can't miss one, since it's the same dict actually sent to the API.
                key = json.dumps(create_kwargs, sort_keys=True)
                if cache_enabled and not (claimed or takeover):
                    # (A retry after a transport fault that already holds the key skips the lookup: it would find its OWN marker
                    # and wait for itself. The key and the fingerprint are the same on every attempt.)
                    # Probe the same chat-template branch this request will actually take, so the
                    # fingerprint reflects how the server renders *this* call and not just its default.
                    fingerprint = get_server_fingerprint(
                        vllm_hostname, port, model, "llm",
                        extra_args.get("extra_body", {}).get("chat_template_kwargs"),
                    )
                    cached = _get_cached_llm_output(key, vllm_version, fingerprint)
                    if cached is _PENDING:
                        # another worker is answering this very request; use its answer rather than sampling a second one
                        cached = _wait_for_claimant(key, vllm_version, fingerprint)
                    if cached is None and getattr(llm_cache, "claim", None) is not None:
                        # Claim the miss. A worker that loses the claim waits for the claimant's answer; it claims again when
                        # the claimant released the key (it stored nothing), and calls the server itself only after outwaiting a
                        # marker twice (its claimant died without releasing; the answer then replaces the stale marker).
                        marker = _pending_marker()
                        for _claim_try in range(2):
                            if claim_leased(llm_cache, key, marker, LLM_CLAIM_TTL_S):   # a renewed lease, held at most LLM_CLAIM_TTL_S
                                claimed = True
                                break
                            cached = _wait_for_claimant(key, vllm_version, fingerprint)
                            if cached is not None:
                                break
                        else:
                            takeover = True
                            logging.warning(f"LLM cache: a pending marker outlived two waits of {LLM_CLAIM_WAIT_S:.0f} s (its claimant is gone); "
                                            f"calling the server here and replacing it")
                    if cached is not None:
                        logging.debug(f"LLM Cache Hit")
                        return cached

                with server_slot("llm"):
                    completion = client.chat.completions.create(**create_kwargs)

                choice = completion.choices[0]
                raw_response = choice.message.content
                reasoning = choice.message.reasoning_content if hasattr(choice.message, 'reasoning_content') else ""
                # None on servers that do not report it, so absence is not truncation (as in get_vlm_output).
                finish_reason = getattr(choice, "finish_reason", None)
                response = unwrap_leaked_harmony(raw_response)
                if response != raw_response:
                    logging.warning(
                        f"UNWRAPPED LEAKED HARMONY MARKUP from a {model} response: the server returned the "
                        f"whole envelope as content ({raw_response[:160]!r}) instead of the final channel's "
                        f"text ({response[:80]!r}). Caching the unwrapped text."
                    )
                # TRUNCATION GUARD, the text path's copy of get_vlm_output's: a
                # generation that hit max_tokens is a runaway, not a long answer -- every list this path
                # is asked for fits in a few hundred tokens against budgets of 2048 and up -- and it is
                # never cached, never retried (a runaway is a property of the request, and a retry costs
                # another full generation) and, by default, raised. HEAD and TAIL go into the message:
                # the tail is where a runaway degenerates, and under "partial" this line is the record.
                truncated = finish_reason is not None and finish_reason != "stop"
                if truncated:
                    head = (response or "")[:220].replace("\n", " / ")
                    tail = (response or "")[-220:].replace("\n", " / ")
                    where = (f"finish_reason={finish_reason!r}, "
                             f"{'None' if response is None else f'{len(response)} chars'} of content, "
                             f"{len(reasoning or '')} chars of reasoning, "
                             f"max_tokens={extra_args.get('max_tokens')}) for model {model}")
                    if on_truncation == "partial" and response:
                        logging.warning(
                            f"TOLERATED TRUNCATED LLM OUTPUT (mode=partial, {where}. Using the partial "
                            f"text and NOT caching it. HEAD: {head!r} TAIL: {tail!r}"
                        )
                        return response, reasoning
                    raise TruncatedLLMOutputError(
                        f"LLM output unusable ({where}. HEAD: {head!r} TAIL: {tail!r} "
                        f"finish_reason='length' means the generation hit max_tokens before finishing "
                        f"(None = the server's default, max_model_len minus the prompt) -- raise max_tokens, "
                        f"shorten the prompt, or fix the runaway. NOT cached, so a rerun re-queries rather "
                        f"than replaying this failure. Not retried."
                    )
                if cache_enabled:
                    if _looks_like_harmony_markup(response):
                        # Unwrapping did not settle it, so what this is cannot be said. Never cache that:
                        # first-write-wins would make one malfunctioning response permanent for this
                        # request. Returned unchanged so the CALLER's validation (the judge's
                        # UnparseableJudgeAnswerError) decides what it means; a rerun re-queries.
                        logging.warning(
                            f"NOT CACHING a {model} response that still carries harmony markup after "
                            f"unwrapping ({response[:160]!r}). A rerun will re-query rather than replay it."
                        )
                    elif from_choices and not _answer_in_choices(response, from_choices):
                        # A CONSTRAINED call whose answer is not one of the choices: the constraint was
                        # asked for and not honoured (e.g. NEITHER key binds on vLLM 0.11.0). So this is
                        # free prose, and caching it would make one unconstrained reply permanent for that
                        # request under first-write-wins.
                        #
                        # It is RETURNED unchanged, deliberately: the caller's own validation decides
                        # what it means, so LLMEvaluator still raises UnparseableJudgeAnswerError and no
                        # unparseable answer is ever silently scored. Only the CACHING is refused, so a
                        # rerun re-queries instead of replaying the same bad answer forever.
                        logging.warning(
                            f"NOT CACHING a {model} response to a from_choices call whose answer is not "
                            f"one of {list(from_choices)!r}: {response[:160]!r}. The server did not honour "
                            f"the constraint; a rerun will re-query rather than replay this."
                        )
                    else:
                        # Cache content and reasoning together so a cache hit returns the same reasoning
                        # the original call produced.
                        _store_llm_output(key, json.dumps({"content": response, "reasoning": reasoning, "finish_reason": finish_reason, "vllm_version": vllm_version, "server_fingerprint": fingerprint}),
                                          claimed, takeover, marker)      # the claimant replaces its own marker
                        stored = True
                return response, reasoning

            except TruncatedLLMOutputError:
                raise
            except Exception as e:
                logging.error(f"LLM Error: {e}")
                last_exception = e
                continue
        else:
            raise last_exception
    finally:
        if claimed and not stored:
            _release_claim(key, marker)      # every exit that stored nothing frees the key for the waiters
        if claimed:
            end_claim(llm_cache, key, marker)   # stop renewing; a marker a skipped write left behind lapses within a lease


def prompt_differences(captions1: List[str], captions2: List[str]) -> str:
    caption1_concat = "\n".join(
        [f"Image {i + 1}: {caption}" for i, caption in enumerate(captions1)]
    )
    caption2_concat = "\n".join(
        [f"Image {i + 1}: {caption}" for i, caption in enumerate(captions2)]
    )
    prompt = f"""Here are two groups of images:

Group 1:
```
{caption1_concat}
```

Group 2:
```
{caption2_concat}
```

What are the differences between the two groups of images?
Think carefully and summarize each difference in JSON format, such as:
```
{{"difference": several words, "rationale": group 1... while group 2...}}
```
Output JSON only. Do not include any other information.
"""
    return prompt


def get_differences(captions1: List[str], captions2: List[str], model: str, vllm_hostname: str) -> str:
    prompt = prompt_differences(captions1, captions2)
    differences, _ = get_llm_output(prompt, model, vllm_hostname)
    try:
        differences = json.loads(differences)
    except Exception as e:
        logging.error(f"Difference Error: {e}")
        raise e
    return differences
