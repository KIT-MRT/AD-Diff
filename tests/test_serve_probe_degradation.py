"""Every metadata probe behind get_server_fingerprint must degrade on timeout, not raise.

Run: python tests/test_serve_probe_degradation.py   (CPU only, no server: httpx is faked)

get_server_fingerprint calls THREE 10 s metadata probes -- GET /version, GET /v1/models,
POST /v1/chat/completions/render -- once per config, before any generation request. Any one of them
raising on a network timeout would abort the whole sweep from inside get_vlm_output. So the property
to test is not "this probe is guarded" but "the fingerprint survives when EVERY probe fails", which
makes a probe added later fail this test rather than a sweep.

What must still raise: an HTTP error status (a 500 is a broken server, not network weather) and a
model the server does not serve (that would fail on the first real request anyway -- fail fast).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

import serve.utils_general as ug  # noqa: E402

FAILURES, CHECKS = [], 0


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(msg)
    print(("  ok   " if cond else "  FAIL ") + msg)


def _clear():
    ug._server_versions.clear()
    ug._model_infos.clear()
    ug._render_probes.clear()
    ug._server_fingerprints.clear()


class _Resp:
    def __init__(self, status=200, payload=None):
        self.status_code, self._payload = status, payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=self)

    def json(self):
        return self._payload


def main():
    real_get, real_post = ug.httpx.get, ug.httpx.post
    try:
        # --- 1. every probe times out -> fingerprint still returns -------------------------------
        _clear()
        boom = lambda *a, **k: (_ for _ in ()).throw(httpx.ReadTimeout("timed out"))   # noqa: E731
        ug.httpx.get, ug.httpx.post = boom, boom
        try:
            fp = ug.get_server_fingerprint("h", "1", "m", "vlm")
            check(isinstance(fp, str) and len(fp) > 0,
                  f"get_server_fingerprint survives ALL probes timing out (got {fp!r})")
        except Exception as e:                                             # noqa: BLE001
            check(False, f"get_server_fingerprint RAISED when every probe timed out: {e!r}")

        _clear()
        check(ug.get_server_version("h", "1") == ug.VERSION_UNAVAILABLE,
              "/version timeout -> VERSION_UNAVAILABLE")
        check(ug.get_model_info("h", "1", "m") == ug.MODEL_INFO_UNAVAILABLE,
              "/v1/models timeout -> MODEL_INFO_UNAVAILABLE")
        check(ug.get_model_info("h", "1", "m").get("max_model_len") is None,
              "the sentinel is a dict, so a caller's .get('max_model_len') does not AttributeError")

        # ConnectError and RemoteProtocolError travel the same path as a timeout.
        for exc in (httpx.ConnectError("refused"), httpx.RemoteProtocolError("truncated")):
            _clear()
            ug.httpx.get = lambda *a, e=exc, **k: (_ for _ in ()).throw(e)
            check(ug.get_model_info("h", "1", "m") == ug.MODEL_INFO_UNAVAILABLE,
                  f"/v1/models {type(exc).__name__} -> MODEL_INFO_UNAVAILABLE")

        # --- 2. what must STILL raise -------------------------------------------------------------
        _clear()
        ug.httpx.get = lambda *a, **k: _Resp(500)
        try:
            ug.get_model_info("h", "1", "m")
            check(False, "an HTTP 500 from /v1/models must RAISE, but it was swallowed")
        except httpx.HTTPStatusError:
            check(True, "HTTP 500 from /v1/models still raises (broken server, not network)")

        _clear()
        ug.httpx.get = lambda *a, **k: _Resp(200, {"data": [{"id": "other-model"}]})
        try:
            ug.get_model_info("h", "1", "m")
            check(False, "a model the server does not serve must RAISE, but it was swallowed")
        except ValueError as e:
            check("does not serve" in str(e), f"unserved model still raises ValueError ({e})")

        # --- 3. a healthy server is unaffected ----------------------------------------------------
        _clear()
        ug.httpx.get = lambda url, **k: (_Resp(200, {"version": "0.11.0"}) if url.endswith("/version")
                                         else _Resp(200, {"data": [{"id": "m", "root": "m",
                                                                    "max_model_len": 128000}]}))
        check(ug.get_server_version("h", "1") == "0.11.0", "healthy /version returns the version")
        info = ug.get_model_info("h", "1", "m")
        check(info == {"id": "m", "root": "m", "max_model_len": 128000},
              f"healthy /v1/models returns the allowlisted fields (got {info})")
    finally:
        ug.httpx.get, ug.httpx.post = real_get, real_post
        _clear()

    print(f"\n{CHECKS - len(FAILURES)}/{CHECKS} checks passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
