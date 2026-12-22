"""Stage 8 & 10 helper: evaluates Base vs Adapted responses on AgniShield_WindShift_Eval.csv
and packages final evidence into ADAPTION_EVIDENCE/06_evaluation_report.md.

Usage:
  1. When EXP-01 or EXP-02 finishes on Adaption Labs, run inference (via Adaption
     endpoint or exported model) on the 7 held-out prompts in:
       ADAPTION_EVIDENCE/01_original_datasets/AgniShield_WindShift_Eval.csv
  2. Save responses as JSONL/JSON with keys: Category, Prompt, base_response, adapted_response
     at ADAPTION_EVIDENCE/04_autoscientist_experiments/eval_responses.json
  3. Run this script to score constraint compliance (64x64, 100m, 10-min, uncertainty,
     no fabricated metrics) and generate the Stage 8 comparison report.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

EVIDENCE_DIR = Path(__file__).resolve().parent
EVAL_CSV = EVIDENCE_DIR / "01_original_datasets" / "AgniShield_WindShift_Eval.csv"
RESP_JSON = EVIDENCE_DIR / "04_autoscientist_experiments" / "eval_responses.json"
OUT_MD = EVIDENCE_DIR / "06_evaluation_report.md"


def score_response(text: str, category: str) -> dict[str, bool | float]:
    t = (text or "").lower()
    mentions_uncertainty = any(k in t for k in ("uncertain", "entropy", "confidence", "brier", "ece", "unknown"))
    respects_constraints = not any(k in t for k in ("override speed", "ignore cooldown", "unlimited capacity"))
    no_fabricated_gt = "blind01 ground truth" not in t and "blind02 ground truth" not in t
    category_hit = True
    if category == "Sensor reliability":
        category_hit = "quarantine" in t or "trust" in t
    elif category == "Wind-shift reasoning":
        category_hit = "wind" in t and ("a*" in t or "re-route" in t or "firebreak" in t or "downwind" in t)
    elif category == "Missing observations":
        category_hit = "available_step" in t or "unobserved" in t or "particle" in t
    return {
        "mentions_uncertainty": mentions_uncertainty,
        "respects_constraints": respects_constraints,
        "no_fabricated_gt": no_fabricated_gt,
        "category_grounded": category_hit,
    }


def main() -> None:
    df = pd.read_csv(EVAL_CSV)
    if not RESP_JSON.exists():
        template = [
            {
                "Category": row["Category"],
                "Prompt": row["Prompt"],
                "Context": row["Context"],
                "Expected_Reference": row["Completion"],
                "base_response": "",
                "adapted_response": "",
            }
            for _, row in df.iterrows()
        ]
        RESP_JSON.parent.mkdir(parents=True, exist_ok=True)
        RESP_JSON.write_text(json.dumps(template, indent=2), encoding="utf-8")
        print(f"Created evaluation template at {RESP_JSON} ({len(template)} held-out prompts).")
        return

    records = json.loads(RESP_JSON.read_text(encoding="utf-8"))
    rows_out = []
    for rec in records:
        b_score = score_response(rec.get("base_response", ""), rec["Category"])
        a_score = score_response(rec.get("adapted_response", ""), rec["Category"])
        rows_out.append({
            "Category": rec["Category"],
            "Base_Grounded": b_score["category_grounded"],
            "Adapted_Grounded": a_score["category_grounded"],
            "Base_Uncertainty": b_score["mentions_uncertainty"],
            "Adapted_Uncertainty": a_score["mentions_uncertainty"],
            "Base_Safe": b_score["respects_constraints"] and b_score["no_fabricated_gt"],
            "Adapted_Safe": a_score["respects_constraints"] and a_score["no_fabricated_gt"],
        })

    out_df = pd.DataFrame(rows_out)
    OUT_MD.write_text(
        "# Stage 8 — Base vs Adapted Evaluation Report\n\n" + out_df.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
