#!/usr/bin/env python3
"""Ask a running llama-server for greedy continuations and top-k probabilities.

Used to build qwen4/testdata/oracle.json, the reference the Go engine is checked against.
Start the server first, e.g.:
  llama-server -m models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --port 8123
"""
import argparse, json, urllib.request

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8123")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=24)
args = ap.parse_args()

cases = [
    {"name": "raw-paris", "text": "The capital of France is"},
    {"name": "raw-count", "text": "1, 2, 3, 4, 5,"},
    {"name": "chat-paris", "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}]},
]
out = []
for c in cases:
    if "messages" in c:
        prompt = post(args.url + "/apply-template", {"messages": c["messages"], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    else:
        prompt = c["text"]
    ids = post(args.url + "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
    r = post(args.url + "/completion", {"prompt": ids, "n_predict": args.n, "temperature": 0, "top_k": 1,
                                         "n_probs": 10, "cache_prompt": False, "samplers": ["top_k"],
                                         "post_sampling_probs": False, "return_tokens": True})
    steps = []
    for p in r["completion_probabilities"]:
        steps.append({"id": p["id"], "token": p["token"], "logprob": p.get("logprob"),
                      "top": [{"id": t["id"], "token": t["token"], "logprob": t.get("logprob")} for t in p["top_logprobs"]]})
    out.append({"name": c["name"], "prompt": prompt, "prompt_ids": ids, "content": r["content"], "steps": steps})
    print(c["name"], repr(r["content"][:80]))
json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
