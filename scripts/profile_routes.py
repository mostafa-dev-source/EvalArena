"""Rotate live verification routes on development claims without replay or extraction."""
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import psutil
import torch

from evalarena.benchmarking.reliability import latency
from evalarena.evaluation.grounding import telemetry
from evalarena.evaluation.hallucination_detector import HallucinationDetector
from evalarena.evaluation.hybrid_detector import HybridHallucinationDetector
from evalarena.evaluation.llm_claim_verifier import LLMClaimVerifier
from evalarena.rag.generator import OllamaGenerator


def main():
    torch.set_num_threads(2)
    process=psutil.Process()
    cases=json.loads(Path("datasets/evaluation_v1/dev.json").read_bytes())
    claims=[(c["text"],d["evidence"]) for d in cases for c in d["claims"]][:10]
    nli=HallucinationDetector().load()
    verifier=LLMClaimVerifier(OllamaGenerator("qwen2.5:3b",base_url="http://127.0.0.1:11434",timeout=60).generate)
    routes=["nli","llm","full","selective","adaptive"]
    nli.verify_claim(*claims[0])
    verifier.verify_claim(*claims[0])
    rows=[]
    for i,pair in enumerate(claims):
        offset=i%len(routes)
        for route in routes[offset:]+routes[:offset]:
            detector=HybridHallucinationDetector(None,nli,verifier,routing=route)
            stats:Counter[str]=Counter()
            token=telemetry.set(stats)
            cpu=sum(process.cpu_times()[:2])
            start=perf_counter()
            try:
                status=detector.verify_claim(*pair)["final_status"]
            except (OSError,ValueError,RuntimeError) as exc:
                status=type(exc).__name__
            finally:
                telemetry.reset(token)
            rows.append(dict(route=route,index=i,seconds=perf_counter()-start,
                   cpu_seconds=sum(process.cpu_times()[:2])-cpu,rss=process.memory_info().rss,
                   status=status,counts=stats))
    summary={}
    for route in routes:
        subset=[x for x in rows if x["route"]==route]
        summary[route]=dict(timing=latency([x["seconds"] for x in subset]),
           cpu_seconds=sum(x["cpu_seconds"] for x in subset),max_sampled_rss=max(x["rss"] for x in subset),
           calls=sum(x["counts"]["llm_calls"] for x in subset))
    with Path("reports/evaluation_v2/routes.json").open("x",encoding="utf8") as out:
        json.dump(dict(summary=summary,rows=rows),out,indent=2,allow_nan=False)
    print(summary)


if __name__=="__main__":
    main()
