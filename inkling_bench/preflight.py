"""Resolve public artifacts without downloading model weights or allocating GPUs."""
import json
import argparse
from pathlib import Path
import urllib.request


def fetch(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60) as response:
        return json.load(response), dict(response.headers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", default="vllm/vllm-openai")
    parser.add_argument("--tag", default="nightly")
    parser.add_argument("--output", default="results/preflight.json")
    args = parser.parse_args()
    model, _ = fetch("https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini")
    dataset, _ = fetch("https://huggingface.co/api/datasets/allenai/c4")
    auth, _ = fetch(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{args.repository}:pull")
    registry_headers = {
        "Authorization": "Bearer " + auth["token"],
        "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"}
    registry = f"https://registry-1.docker.io/v2/{args.repository}"
    manifest, headers = fetch(f"{registry}/manifests/{args.tag}", registry_headers)
    digest = next(value for key, value in headers.items() if key.lower() == "docker-content-digest")
    result = {"image": args.repository + "@" + digest, "model_revision": model["sha"],
              "dataset_revision": dataset["sha"]}
    if "manifests" in manifest:
        amd64 = next(m for m in manifest["manifests"] if m.get("platform", {}).get("architecture") == "amd64")
        manifest, _ = fetch(registry + "/manifests/" + amd64["digest"], registry_headers)
    image_config, _ = fetch(registry + "/blobs/" + manifest["config"]["digest"], registry_headers)
    result["image_config"] = image_config.get("config", {})
    destination = Path(args.output)
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
