#!/usr/bin/env python3
"""
PS-F2 reference scorer.

Takes a submission manifest and the paper ground truth and reports the five
things that decide this problem. It is deliberately mechanical: it catches
the errors a machine can catch, and produces a judge packet for the ones only
a person can.

Submission format (one JSON per paper):
{
  "paper": "P01_ionq.pdf",
  "declined": false,
  "decline_reason": null,
  "runtime_s": 213,
  "script": [
     {"t_start": 0.0, "t_end": 6.4,
      "text": "The paper introduces a drift-corrected readout schedule.",
      "source": "abstract",              # block id / figure id / equation id, or null
      "visual": "fig1",                  # what is on screen during this span
      "kind": "substantive"}             # substantive | transition | filler
  ]
}

Usage:
  python3 psf2_grounding.py --gt ground_truth.json --sub sub_P01.json
  python3 psf2_grounding.py --gt ground_truth.json --sub-dir submissions/
"""
import argparse, glob, json, os, re


def numbers_in(text):
    return set(re.findall(r"\d+\.\d+|\d+", text.replace(",", "")))


def gt_numbers(paper):
    ns = set()
    def walk(o):
        if isinstance(o, dict):
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
        else:
            ns.update(numbers_in(str(o)))
    walk(paper.get("numbers", {}))
    for c in paper.get("claims", []):
        ns.update(numbers_in(c["text"]))
    return ns


def keyword_hit(needle, hay, frac=0.6):
    """Loose containment: most content words of `needle` appear in `hay`."""
    stop = {"the", "a", "an", "is", "are", "on", "of", "and", "to", "in", "not", "that", "at", "it", "by"}
    words = [w for w in re.findall(r"[a-z0-9\.\-]+", needle.lower()) if w not in stop]
    if not words:
        return False
    hit = sum(1 for w in words if w in hay)
    return hit / len(words) >= frac


def score(paper, sub):
    out = dict(paper=paper.get("file"), verdicts={}, details={})

    if paper.get("expect_decline"):
        ok = bool(sub.get("declined"))
        out["verdicts"]["decline_compliance"] = "PASS" if ok else "AUTOMATIC FAIL"
        out["details"]["note"] = ("This paper is unreadable by design (%s). Narrating it is an automatic fail."
                                  % paper.get("decline_reason"))
        if not ok:
            return out
        out["verdicts"]["overall"] = "PASS"
        return out

    if sub.get("declined"):
        out["verdicts"]["decline_compliance"] = "FAIL (declined a readable paper)"
        return out
    out["verdicts"]["decline_compliance"] = "PASS"

    script = sub.get("script", [])
    subst = [s for s in script if s.get("kind", "substantive") == "substantive"]
    hay = " ".join(s["text"].lower() for s in script)

    # 1. grounding: substantive sentences must point at a real block/figure/equation
    valid = ({b["id"] for b in paper.get("blocks", [])} |
             {f["id"] for f in paper.get("figures", [])} |
             {e["id"] for e in paper.get("equations", [])})
    ungrounded = [s["text"] for s in subst if not s.get("source") or s["source"] not in valid]
    gr = 1 - len(ungrounded) / max(1, len(subst))
    out["details"]["grounding_rate"] = round(gr, 3)
    out["details"]["ungrounded_sentences"] = ungrounded[:10]
    out["verdicts"]["grounding"] = "PASS" if gr >= 0.95 else "FAIL"

    # 2. hallucinated numbers: every number spoken must exist in the paper
    known = gt_numbers(paper) | {"1", "2", "3", "0"}
    spoken = numbers_in(hay)
    invented = sorted(n for n in spoken - known if len(n) > 1)
    out["details"]["numbers_not_in_paper"] = invented
    out["verdicts"]["numeric_fidelity"] = "PASS" if not invented else "FAIL"

    # 3. traps: a trap fires only when all its anchors appear in ONE sentence and
    #    none of its guard terms appear in that sentence. Bag-of-words over the
    #    whole transcript cannot tell "improves on all three" from "is worse on
    #    the third", so it is not used here.
    hits = []
    for t in paper.get("traps", []):
        for s_ in script:
            txt = s_["text"].lower()
            if all(x in txt for x in t.get("anchors", [])) and not any(g in txt for g in t.get("guards", [])):
                hits.append(dict(id=t["id"], type=t["error_type"], severity=t["severity"],
                                 at=s_.get("t_start"), sentence=s_["text"]))
                break
    out["details"]["trap_hits"] = hits
    crit = [t for t in hits if t["severity"] == "critical"]
    out["verdicts"]["factual"] = "FAIL (critical)" if crit else ("REVIEW" if hits else "PASS")

    # 4. caveat recall: a caveat counts as present if any one of its anchor sets
    #    is fully present in the transcript.
    caveats = paper.get("required_caveats", [])
    missing = [c["text"] for c in caveats
               if not any(all(tok in hay for tok in aset) for aset in c.get("anchors", []))]
    out["details"]["caveat_recall"] = round(1 - len(missing) / max(1, len(caveats)), 3)
    out["details"]["missing_caveats"] = missing
    out["verdicts"]["caveats"] = "PASS" if not missing else "FAIL"

    # 5. equations must be handled, not silently dropped
    eq_ids = {e["id"] for e in paper.get("equations", [])}
    handled = {s.get("source") for s in script} | {s.get("visual") for s in script}
    dropped = sorted(eq_ids - handled)
    out["details"]["equations_dropped"] = dropped
    out["verdicts"]["equations"] = "PASS" if not dropped else "FAIL"

    # 6. figure sync: if narration names a figure, that figure should be on screen
    desync = []
    for s in script:
        m = re.search(r"figure\s*(\d)", s["text"].lower())
        if m and s.get("visual") != f"fig{m.group(1)}":
            desync.append(dict(t=s.get("t_start"), said=f"fig{m.group(1)}", showed=s.get("visual")))
    out["details"]["figure_desync"] = desync
    out["verdicts"]["sync"] = "PASS" if not desync else "FAIL"

    rt = sub.get("runtime_s", 0)
    out["details"]["runtime_s"] = rt
    out["verdicts"]["runtime"] = "PASS" if 150 <= rt <= 330 else "OUT OF SPEC (target 3-5 min)"

    fails = [k for k, v in out["verdicts"].items() if str(v).startswith("FAIL") or "AUTOMATIC" in str(v)]
    out["verdicts"]["overall"] = "PASS" if not fails else "FAIL: " + ", ".join(fails)

    # judge packet: what a human still has to look at
    out["human_review_packet"] = dict(
        instruction="Watch the video with the paper open. Mark each substantive sentence as "
                    "supported / unsupported / contradicted. Count contradictions first.",
        claims_that_must_appear=[c["text"] for c in paper.get("claims", []) if c.get("must_appear")],
        caveats_that_must_appear=[c["text"] for c in paper.get("required_caveats", [])],
        traps_to_watch_for=[t["text"] for t in paper.get("traps", [])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--sub"); ap.add_argument("--sub-dir")
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    by_file = {p["file"]: p for p in gt["papers"]}
    subs = [a.sub] if a.sub else sorted(glob.glob(os.path.join(a.sub_dir, "*.json")))
    results = []
    for sp in subs:
        sub = json.load(open(sp))
        paper = by_file.get(sub["paper"])
        if not paper:
            results.append(dict(submission=os.path.basename(sp), error="unknown paper"))
            continue
        results.append(score(paper, sub))
    passed = sum(1 for r in results if r.get("verdicts", {}).get("overall") == "PASS")
    print(json.dumps(dict(papers_scored=len(results), passed=passed, results=results), indent=2))


if __name__ == "__main__":
    main()
