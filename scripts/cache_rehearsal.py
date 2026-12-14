"""Seed empty snapshots from a read-only HF hub mount and verify offline inference."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=Path)
    parser.add_argument("--ollama",action="store_true")
    args=parser.parse_args()
    root=Path("/app/model-cache")
    if os.geteuid()!=10001 or os.environ["HF_HOME"]!=str(root) or not os.access(root,os.R_OK|os.W_OK|os.X_OK):
        raise SystemExit("Unexpected cache permissions or runtime identity")
    if any(os.environ[k]!="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")):
        raise SystemExit("Offline flags missing")
    digests={}
    for model,var in [("cross-encoder--nli-MiniLM2-L6-H768","NLI_REVISION"),
                      ("sentence-transformers--all-MiniLM-L6-v2","EMBEDDING_REVISION")]:
        revision=os.environ[var]
        if not re.fullmatch("[0-9a-f]{40}",revision):
            raise SystemExit("Pin both models")
        relative=Path("models--"+model)/"snapshots"/revision
        path=root/"hub"/relative
        if args.seed:
            shutil.copytree(args.seed/relative,path)
        digest=hashlib.sha256()
        for file in sorted(path.rglob("*")):
            if file.is_file():
                digest.update(file.relative_to(path).as_posix().encode())
                with file.open("rb") as reader:
                    digest.update(hashlib.file_digest(reader,"sha256").digest())
        if not (path/"config.json").is_file():
            raise SystemExit("Snapshot missing")
        digests[revision]=digest.hexdigest()
    print(json.dumps(digests),flush=True)
    if args.ollama:
        import requests

        response=requests.get(os.environ["OLLAMA_HOST"].rstrip("/")+"/api/tags",timeout=8)
        response.raise_for_status()
        if not any(m["name"]=="qwen2.5:3b" and m["digest"]=="357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b" for m in response.json()["models"]):
            raise SystemExit("Ollama model digest mismatch")
    from evalarena.evaluation.hallucination_detector import HallucinationDetector
    from evalarena.evaluation.semantic_evaluator import SemanticEvaluator

    claim="Rain falls in winter."
    if HallucinationDetector().load().verify_claim(claim,claim)["status"]!="Supported":
        raise RuntimeError("NLI failed")
    if SemanticEvaluator(device="cpu").load().similarity(claim,claim)<0.99:
        raise RuntimeError("Embedding failed")
    print("Offline verification passed")


if __name__=="__main__":
    main()
