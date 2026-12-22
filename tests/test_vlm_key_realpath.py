"""The VLM cache key references images by their resolved path, so another data root (e.g. another benchmark version's
tree) that reaches the same files keeps every entry; entries under the older key spelling (the path as given) are read
through the legacy key and copied forward.
Run: python tests/test_vlm_key_realpath.py   (CPU only, seconds: in-memory cache, stubbed VLM client, no server)
"""
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
TMP = tempfile.mkdtemp(prefix="adiff-vlmkey-")
# serve.utils_vlm opens the vlm cache at import: a throwaway LMDB delta here; every call below goes to an in-memory
# FakeCache swapped in before the first request
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(TMP, "delta")
for _v in ("AD_DIFF_CACHE_SALT", "AD_DIFF_CACHE_SALT_VLM"):
    os.environ.pop(_v, None)

from PIL import Image  # noqa: E402

from serve import cache_backends as cb  # noqa: E402
from serve import utils_vlm as uv  # noqa: E402
from serve.utils_general import fast_realpath, get_context_prompt  # noqa: E402

FAILS, N = [], [0]


def check(name, cond):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


class FakeCache:
    """The backend contract: first-write-wins, bulk read, miss-as-None."""

    def __init__(self):
        self.d = {}

    def get(self, key):
        return self.d.get(cb.hash_key(key))

    def get_many(self, keys):
        return [self.d.get(cb.hash_key(k)) for k in keys]

    def put_if_absent(self, key, value):
        self.d.setdefault(cb.hash_key(key), value)

    def delete(self, key):
        self.d.pop(cb.hash_key(key), None)


# ---- two versioned data roots that reach one image tree through a symlink -----------------------------------------
real_imgs = os.path.join(TMP, "extracted_patches", "kitti", "train", "Car", "images")
os.makedirs(real_imgs)
root_v01 = os.path.join(TMP, "v0.1", "ad-datasets"); os.makedirs(os.path.join(root_v01, "metadata_filtered", "kitti"))
root_v081 = os.path.join(TMP, "v0.8.1", "ad-datasets"); os.makedirs(os.path.join(root_v081, "metadata_filtered", "kitti"))
for r in (root_v01, root_v081):
    os.symlink("../../extracted_patches", os.path.join(r, "extracted_patches"))
rel = []
for i in range(3):
    name = f"kitti_train_Car_{i:06d}.jpg"
    Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(os.path.join(real_imgs, name))
    rel.append(f"extracted_patches/kitti/train/Car/images/{name}")
manifest = {"patches": [{"patchpath": p, "object_index": i} for i, p in enumerate(rel)]}
for r in (root_v01, root_v081):
    json.dump(manifest, open(os.path.join(r, "metadata_filtered", "kitti", "subset.json"), "w"))
old_paths = [os.path.abspath(os.path.join(root_v01, p)) for p in rel]      # how a v0.1 run spelled them
new_paths = [os.path.abspath(os.path.join(root_v081, p)) for p in rel]      # how a v0.8.1 run spells them
real_paths = [fast_realpath(p) for p in old_paths]
check("fixture: the v0.1 and v0.8.1 spellings differ and resolve to the same files",
      old_paths != new_paths and [fast_realpath(p) for p in new_paths] == real_paths and all(os.path.exists(p) for p in real_paths))

MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
PROMPT = get_context_prompt("CAPTIONING_PROMPT", "red_bbox", True)

# ---- 1. the key ----------------------------------------------------------------------------------------------------------
k_old_spelling = uv.vlm_cache_key([old_paths[0]], PROMPT, MODEL, greedy=True, max_tokens=8192)
k_new_spelling = uv.vlm_cache_key([new_paths[0]], PROMPT, MODEL, greedy=True, max_tokens=8192)
k_real = uv.vlm_cache_key([real_paths[0]], PROMPT, MODEL, greedy=True, max_tokens=8192)
check("key: the v0.1 spelling, the v0.8.1 spelling and the real path give ONE key (resolved path)", k_old_spelling == k_new_spelling == k_real and real_paths[0] in k_real and old_paths[0] not in k_real)
k_legacy = uv.vlm_cache_key([old_paths[0]], PROMPT, MODEL, greedy=True, max_tokens=8192, key_path=uv.LEGACY_KEY_PATH)
check("key: LEGACY_KEY_PATH reproduces the older key (the path as given)", k_legacy != k_real and old_paths[0] in k_legacy)
k_edge = uv.vlm_cache_key([old_paths[0]], PROMPT, MODEL, greedy=True, max_tokens=8192, max_image_edge=512)
check("key: max_image_edge still suffixes the (resolved) reference", f"{real_paths[0]}#max_image_edge=512" in k_edge and k_edge != k_real)
kw = json.loads(k_real)
check("key: the payload fields are the request's (model, greedy sampling, the budget, non-thinking)",
      kw["model"] == MODEL and kw["max_tokens"] == 8192 and kw["temperature"] == 0.0 and kw["top_p"] == 0.1
      and kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 1} and kw["messages"][0]["content"][0]["text"] == PROMPT)
check("key: vlm_extra_args default budget is 2048 non-thinking / 81920 thinking", uv.vlm_extra_args(MODEL)["max_tokens"] == 2048 and uv.vlm_extra_args(MODEL, thinking=True)["max_tokens"] == 81920)

# ---- 2. get_vlm_output writes under the resolved key, hits under another spelling, reads a legacy entry and copies it -----
fake = FakeCache()
uv.vlm_cache = fake
uv.get_server_version = lambda host, port: "0.11.0"
uv.get_server_fingerprint = lambda *a, **k: "fp-test"
calls = []


class _Msg:
    def __init__(self, text):
        self.content, self.reasoning_content = text, ""


class _Choice:
    def __init__(self, text):
        self.message, self.finish_reason = _Msg(text), "stop"


class _Completion:
    def __init__(self, text):
        self.choices = [_Choice(text)]


class _Client:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                calls.append(kw)
                return _Completion("a caption")


uv.get_openai_client = lambda *a, **k: _Client()
out = uv.get_vlm_output(old_paths[1], PROMPT, MODEL, "localhost", greedy=True, max_tokens=8192)
k1 = uv.vlm_cache_key([old_paths[1]], PROMPT, MODEL, greedy=True, max_tokens=8192)
entry = json.loads(fake.get(k1) or "{}")
check("write: a request spelled v0.1-style is cached under the resolved key, image_stats keyed by the resolved path",
      out == "a caption" and len(calls) == 1 and entry.get("content") == "a caption" and list(entry.get("image_stats", {}).keys()) == [real_paths[1]])
out2 = uv.get_vlm_output(new_paths[1], PROMPT, MODEL, "localhost", greedy=True, max_tokens=8192)
check("read: the same image spelled v0.8.1-style hits (no request)", out2 == "a caption" and len(calls) == 1)
# an entry under the older key: keyed by the v0.1 spelling, stats under the v0.1 spelling
legacy = uv.vlm_cache_key([old_paths[2]], PROMPT, MODEL, greedy=True, max_tokens=8192, key_path=uv.LEGACY_KEY_PATH)
fake.put_if_absent(legacy, json.dumps({"content": "legacy caption", "reasoning": "", "finish_reason": "stop",
                                       "image_stats": {old_paths[2]: [os.stat(old_paths[2]).st_mtime_ns, os.stat(old_paths[2]).st_size]},
                                       "vllm_version": "0.11.0", "server_fingerprint": "fp-test"}))
out3 = uv.get_vlm_output(old_paths[2], PROMPT, MODEL, "localhost", greedy=True, max_tokens=8192)
k2 = uv.vlm_cache_key([old_paths[2]], PROMPT, MODEL, greedy=True, max_tokens=8192)
copied = json.loads(fake.get(k2) or "{}")
check("legacy fallback: an older-key entry is served without a request and copied forward under the resolved key with resolved stats",
      out3 == "legacy caption" and len(calls) == 1 and copied.get("content") == "legacy caption" and list(copied.get("image_stats", {})) == [real_paths[2]])
check("legacy fallback: the legacy entry itself stays", fake.get(legacy) is not None)
out4 = uv.get_vlm_output(new_paths[2], PROMPT, MODEL, "localhost", greedy=True, max_tokens=8192)
check("after the copy: the v0.8.1 spelling of that image hits on the first lookup", out4 == "legacy caption" and len(calls) == 1)

if FAILS:
    print(f"\nFAILED: {len(FAILS)} of {N[0]} checks")
    sys.exit(1)
print(f"\nOK {N[0]} checks passed")
