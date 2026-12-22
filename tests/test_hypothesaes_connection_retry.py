"""HypotheSAEs' get_completion retries a transport fault (openai.APIConnectionError) instead of raising it on the first
attempt. The client runs with max_retries=0; without the retry one dropped connection to the VLM server would leave a
neuron without an interpretation, and the adapter (rightly) refuses the reduced candidate pool, failing the config.

Run: PYTHONPATH=external/HypotheSAEs python tests/test_hypothesaes_connection_retry.py   (CPU only, no server: the client is
a fake)
What must hold:
  * one connection error, then an answer: the answer is returned, after a 1 s wait (not `timeout` seconds);
  * connection errors on every attempt: the last one is raised, after max_retries calls (3);
  * a timeout keeps its old wait (`timeout` seconds) -- the APITimeoutError branch is unchanged;
  * any other error is not retried (one call, raised);
  * the interpreter (NeuronInterpreter._get_interpretation_openai) gets the interpretation, not None, after one
    connection error.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "external", "HypotheSAEs"))
import httpx  # noqa: E402
import openai  # noqa: E402
import hypothesaes.llm_api as LA  # noqa: E402
import hypothesaes.interpret_neurons as IN  # noqa: E402

assert os.path.realpath(LA.__file__).startswith(os.path.realpath(REPO)), \
    f"hypothesaes imported from {LA.__file__}, not this clone (put external/HypotheSAEs on PYTHONPATH)"
PASSED = []
REQ = httpx.Request("POST", "http://node0:8000/v1/responses")


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


class Resp:
    def __init__(self, text):
        self.output_text = text


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.responses = self

    def create(self, **kw):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return Resp(item)


SLEEPS = []
LA.time.sleep = SLEEPS.append


def run(script, **kw):
    fake = FakeClient(script)
    LA.get_client = lambda *a, **k: fake
    SLEEPS.clear()
    try:
        return fake, LA.get_completion(prompt="name this neuron", model="Qwen/Qwen3.8-27B", **kw), None
    except Exception as e:  # noqa: BLE001
        return fake, None, e


fake, out, err = run([openai.APIConnectionError(request=REQ), "a red pole"])
check("one connection error, then the answer: returned after 2 calls, one 1 s wait",
      out == "a red pole" and err is None and fake.calls == 2 and SLEEPS == [1.0])
fake, out, err = run([openai.APIConnectionError(request=REQ), "a red pole"], timeout=600.0)
check("...the connection wait does not scale with the request timeout", out == "a red pole" and SLEEPS == [1.0])
fake, out, err = run([openai.APIConnectionError(request=REQ)] * 3)
check("connection errors on every attempt: raised after max_retries (3) calls, waits 1 s, 2 s",
      isinstance(err, openai.APIConnectionError) and fake.calls == 3 and SLEEPS == [1.0, 2.0])
fake, out, err = run([openai.APITimeoutError(request=REQ), "x"], timeout=5.0)
check("a timeout keeps its old branch and wait (timeout seconds)", out == "x" and SLEEPS == [5.0] and fake.calls == 2)
fake, out, err = run([ValueError("bad request shape"), "x"])
check("any other error is not retried", isinstance(err, ValueError) and fake.calls == 1 and SLEEPS == [])

fake = FakeClient([openai.APIConnectionError(request=REQ), '- "a red pole with a white band"'])
LA.get_client = lambda *a, **k: fake
interp = IN.NeuronInterpreter.__new__(IN.NeuronInterpreter)
interp.interpreter_model = "Qwen/Qwen3.8-27B"
check("the interpreter gets the interpretation after one connection error, not None",
      interp._get_interpretation_openai("prompt", llm_kwargs={}) == "a red pole with a white band" and fake.calls == 2)
print(f"OK {len(PASSED)} checks passed")
