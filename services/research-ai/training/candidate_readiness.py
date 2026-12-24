"""CPU-only candidate gate; audit actual prior training files, not regenerated rows."""
from pathlib import Path
from training.reviewed_curriculum import BUNDLE_NAME, Bundle, read_json, verify_candidate, sha
from training.audit_prior_training import compare_prior, prior_rows

def verify_readiness(sft_path, *, prior_sft=None, prior_dpo=None, fresh_base=False):
    manifest=verify_candidate(sft_path,expected_file="sft_train.jsonl")
    if fresh_base and (prior_sft or prior_dpo):
        raise ValueError("Choose fresh-base declaration or prior training audit")
    if not fresh_base and not prior_sft:
        raise ValueError("Provide actual prior SFT (and DPO if used), or explicitly declare a fresh base run")
    root=Path(sft_path).parent
    bundle=Bundle.model_validate(read_json(root/BUNDLE_NAME))
    scans=[]
    for item in (prior_sft,prior_dpo):
        if item:
            path=Path(item)
            report=compare_prior(bundle,prior_rows(path))
            scans.append({"sha256":sha(path.read_bytes()),**report})
            if report["eval_cases_with_matches"]:
                raise ValueError("Prior training overlap detected; quarantine affected evaluation cases")
    return {"candidate_training_eligible":manifest["candidate_training_eligible"],
            "bundle_sha256":sha((root/BUNDLE_NAME).read_bytes()),"prior_training_scans":scans,
            "fresh_base_declared":fresh_base,"training_consumption_verified":False,
            "semantic_independence_proven":False,"release_gate_passed":False}
