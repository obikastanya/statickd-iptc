"""Results of the article-level audit of 300 editorial labels (protocol: docs/label_audit_protocol.md).

Starts from the released labels in annotations/article_audit/ of the data record and the released test predictions:

1. Blind LLM labels against the editorial labels: matches per source, Cohen's kappa (an article that the LLM
   marked unusable counts as a disagreement).
2. Blind adjudication of the 68 mismatched articles, author decisions, and the spot check of 60 matching articles
   (confirmations with a Clopper-Pearson 95% interval).
3. Share of correct editorial labels, strict and lenient, weighted by the editorial-label articles of each source,
   with a stratified bootstrap interval (statickd.annotations.audit_estimate): under the pre-specified procedure
   and after the post-hoc recheck of the articles judged wrong or multi-topic. The final status is also rebuilt
   from posthoc_recheck.csv, and both estimates are compared with estimates.csv.
4. Descriptive model check: accuracy of seven models against the editorial labels and against the final verified
   labels of the 300 articles.

Usage: python scripts/label_checks/article_audit.py
Output: LABEL_CHECKS_DIR/article_audit.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from statickd import annotations as ann  # noqa: E402
from statickd.paths import ARTICLE_AUDIT_DIR, LABEL_CHECKS_DIR  # noqa: E402


def clopper_pearson(k: int, n: int, a: float = 0.05) -> list:
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [float(lo), float(hi)]


def llm_vs_editorial(items: pd.DataFrame) -> dict:
    """Blind LLM label against the editorial label, per source and overall."""
    def block(g):
        n = len(g)
        strict, lenient = int(g["llm_label_matches_editorial"].sum()), int(g["editorial_label_in_llm_labels"].sum())
        return {"n": n, "agree_strict": strict, "agree_lenient": lenient, "llm_unusable": int(g["llm_unusable"].sum()),
                "disagree": n - strict, "rate_strict": strict / n, "rate_lenient": lenient / n}
    out = {s: block(g) for s, g in items.groupby("source")}
    out["all"] = block(items)
    llm = np.where(items["llm_unusable"], "unusable", items["llm_label"])
    out["all"]["cohen_kappa"] = float(cohen_kappa_score(items["editorial_label"], llm))
    return out


def recheck_status(items: pd.DataFrame) -> pd.Series:
    """Final status rebuilt from the pre-specified status and posthoc_recheck.csv."""
    rc = pd.read_csv(ARTICLE_AUDIT_DIR / "posthoc_recheck.csv", dtype=str, keep_default_na=False)
    final = items.set_index("audit_item_id")["status_prespecified"].copy()
    final.loc[rc["audit_item_id"]] = rc["status_final"].to_numpy()
    return final


def compare_released(est: dict, procedure: str, estimates: pd.DataFrame) -> dict:
    """Largest absolute difference to the rounded shares of estimates.csv (4 decimals)."""
    rows = estimates[estimates["procedure"] == procedure].set_index("scope")
    diffs = []
    for scope, r in rows.iterrows():
        e = est if scope == "all_weighted" else est["strata"][scope]
        diffs += [abs(round(e["acc_strict"], 4) - float(r["strict_share"])),
                  abs(round(e["acc_lenient"], 4) - float(r["lenient_share"]))]
        if scope == "all_weighted":
            diffs += [abs(round(x, 4) - float(r[c])) for x, c in
                      ((est["acc_strict_ci"][0], "strict_ci95_low"), (est["acc_strict_ci"][1], "strict_ci95_high"),
                       (est["acc_lenient_ci"][0], "lenient_ci95_low"), (est["acc_lenient_ci"][1], "lenient_ci95_high"))]
    return {"max_abs_difference": float(max(diffs)), "matches": bool(max(diffs) < 1e-9)}


def main():
    items = ann.audit_items()
    res = {"n_items": len(items), "population": ann.audit_population()}
    res["llm_vs_editorial"] = llm_vs_editorial(items)

    adj = pd.read_csv(ARTICLE_AUDIT_DIR / "llm_adjudication.csv", dtype=str, keep_default_na=False)
    res["adjudication"] = {"n": len(adj), "outcomes": adj["outcome"].value_counts().to_dict(),
                           "outcome_by_confidence": pd.crosstab(adj["outcome"], adj["confidence"]).to_dict(orient="index")}
    dec = pd.read_csv(ARTICLE_AUDIT_DIR / "author_decisions.csv", dtype=str, keep_default_na=False)
    res["author_decisions"] = {"n": len(dec), "by_reason": dec["reason"].value_counts().to_dict(),
                               "resulting_status": dec["resulting_status"].value_counts().to_dict()}
    dis = items[~items["llm_label_matches_editorial"]]
    res["mismatched_articles_status_prespecified"] = dis["status_prespecified"].value_counts().to_dict()

    spot = pd.read_csv(ARTICLE_AUDIT_DIR / "spot_check_llm_labels.csv", dtype=str, keep_default_na=False)
    assert set(spot["audit_item_id"]) == set(items.loc[items["in_spot_check"], "audit_item_id"])
    k, n = int((spot["confirms_editorial_label"] == "yes").sum()), len(spot)
    spot_items = items[items["in_spot_check"]]
    errors = int((spot_items["status_prespecified"] == "wrong").sum())
    res["spot_check"] = {"n": n, "by_source": spot_items["source"].value_counts().to_dict(), "confirmed": k,
                         "confirm_rate": k / n, "confirm_ci95": clopper_pearson(k, n),
                         "errors_after_author_decision": errors, "error_ci95": clopper_pearson(errors, n)}

    estimates = pd.read_csv(ARTICLE_AUDIT_DIR / "estimates.csv", dtype=str, keep_default_na=False)
    res["estimate_prespecified"] = ann.audit_estimate("prespecified")
    res["estimate_final"] = ann.audit_estimate("final")
    rebuilt = recheck_status(items)
    final = items.set_index("audit_item_id")["status_final"]
    res["posthoc_recheck"] = {
        "n_rechecked": int(len(pd.read_csv(ARTICLE_AUDIT_DIR / "posthoc_recheck.csv"))),
        "status_changed": int((items.set_index("audit_item_id")["status_prespecified"] != final).sum()),
        "final_status_equals_recheck": bool((rebuilt == final).all()),
        "status_final": final.value_counts().to_dict()}
    res["check_against_estimates_csv"] = {
        "prespecified": compare_released(res["estimate_prespecified"], "prespecified", estimates),
        "final": compare_released(res["estimate_final"], "after_posthoc_recheck", estimates)}
    res["model_check_final"] = ann.audit_model_check()

    LABEL_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    out = LABEL_CHECKS_DIR / "article_audit.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")

    a = res["llm_vs_editorial"]["all"]
    print(f"LLM label = editorial label: {a['agree_strict']}/{a['n']}  kappa {a['cohen_kappa']:.3f}")
    print(f"spot check confirmed {k}/{n}")
    for tag in ("prespecified", "final"):
        e = res[f"estimate_{tag}"]
        print(f"{tag:12s} strict {e['acc_strict']:.4f} {e['acc_strict_ci']}  lenient {e['acc_lenient']:.4f} "
              f"{e['acc_lenient_ci']}  (estimates.csv: {res['check_against_estimates_csv'][tag]['matches']})")
    for m, v in res["model_check_final"].items():
        print(f"{m:28s} vs editorial {v['acc_vs_section']:.3f}  vs final verified {v['acc_vs_verified']:.3f}  n {v['n_verified']}")
    print("wrote", out.name, "to results/label_checks")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
