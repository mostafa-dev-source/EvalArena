# Score precision against the reference and coverage of its required facts separately.
from collections.abc import Callable

from evalarena.evaluation.claim_extractor import ClaimExtractor
from evalarena.evaluation.grounding import bounded, injected, key, unsafe_support


def reference_alignment(answer:str,reference:str,extractor:ClaimExtractor,verify:Callable,*,extraction:dict|None=None)->dict:
    """The reference defines the rubric. No retrieval passages, relevance or external knowledge."""
    for value in (answer,reference):
        if injected(bounded(value,8000)):
            raise ValueError("Untrusted reference evaluation input")
    predicted=extraction if extraction is not None else extractor.extract_report(answer)
    if not predicted["complete"]:
        return {
            "evaluation_state": "unavailable",
            "reason": "Incomplete answer extraction",
            "correctness": None,
            "reference_accuracy": None,
            "completeness": None,
            "answer_labels": ["Unverified"],
            "reference_labels": ["Unverified"],
            "uncertain": True,
        }
    expected=predicted if answer==reference else extractor.extract_report(reference)
    if not expected["complete"] or not expected["claims"]:
        return {
            "evaluation_state": "unavailable",
            "reason": "Incomplete reference extraction",
            "correctness": None,
            "reference_accuracy": None,
            "completeness": None,
            "answer_labels": ["Unverified"],
            "reference_labels": ["Unverified"],
            "uncertain": True,
        }
    actual=[c["claim"] for c in predicted["claims"]]
    required=[c["claim"] for c in expected["claims"]]
    if max(len(actual),len(required))>16:
        raise ValueError("Reference comparison budget exceeded")

    def assess(targets:list[str],premises:list[str])->list[str]:
        if not premises:
            return ["Unverified"]*len(targets)
        evidence="\n".join(premises)
        decisions=[]
        for target in targets:
            if len(premises)==1 and key(premises[0])==key(target):
                decisions.append("Supported")
                continue
            result=verify(target,evidence)
            label=result["status"]
            if label not in ("Supported","Contradicted","Unverified"):
                raise ValueError("Invalid reference verdict")
            if label=="Supported" and (result.get("conflict") or unsafe_support(target,result["evidence"])):
                label="Unverified"
            decisions.append(label)
        return decisions

    precision=assess(actual,required)
    coverage=assess(required,actual)
    accuracy=precision.count("Supported")/len(actual) if actual else 0.0
    completeness=coverage.count("Supported")/len(required)
    return {"evaluation_state":"evaluated","correctness":min(accuracy,completeness),"reference_accuracy":accuracy,
            "completeness":completeness,"answer_labels":precision,"reference_labels":coverage,
            "uncertain":"Unverified" in precision+coverage}
