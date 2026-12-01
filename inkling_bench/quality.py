"""Small teacher-forced C4 diagnostic, not a substitute for task evaluation."""
import hashlib
import json
import math
import urllib.request


def score_prompts(url, config, prompts):
    records = []
    for prompt in prompts:
        ids = prompt["input_ids"]
        payload = dict(model=config["model"], prompt=ids, max_tokens=1,
                       temperature=0, echo=True, logprobs=1)
        req = urllib.request.Request(url + "/v1/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=config["request_timeout_s"]) as response:
            data = json.load(response)
        if data["usage"]["prompt_tokens"] != len(ids):
            raise ValueError("Quality probe prompt-token mismatch")
        logprobs = data["choices"][0]["logprobs"]["token_logprobs"]
        if len(logprobs) < len(ids):
            raise ValueError("Backend did not return echoed prompt log probabilities")
        tail = logprobs[len(ids) - 256:len(ids)]
        if any(x is None or not math.isfinite(x) for x in tail):
            raise ValueError("Invalid prompt log probabilities")
        records.append(dict(sample_id=prompt["sample_id"], input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            mean_tail_nll=-sum(tail)/len(tail), tail_logprobs=tail))
    return {"description": "Teacher-forced log probabilities over final 256 input tokens of 8 C4 prompts",
            "records": records, "mean_tail_nll": sum(r["mean_tail_nll"] for r in records)/len(records)}
