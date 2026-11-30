"""Plain-text / JSON report the farmer can download or share."""
import datetime as dt
import json

from .classes import split_label


def to_markdown(results, filename="uploaded image"):
    lines = [f"# Plant health report", f"Image: {filename}  ",
             f"Generated: {dt.datetime.now():%d %b %Y, %H:%M}", ""]
    if not results:
        lines.append("No leaves were detected. Retake the photo with one leaf filling most of the frame.")
    for i, r in enumerate(results, 1):
        g = r.guidance
        crop, disease = split_label(r.label) if r.label != "unknown" else ("Unknown", "Unknown")
        lines += [f"## Leaf {i}: {crop} — {disease}",
                  f"- Confidence: {r.confidence:.0%}",
                  f"- Other possibilities: " + ", ".join(f"{' / '.join(split_label(n))} ({p:.0%})" for n, p in r.top_k[1:]),
                  f"- Infected area: {r.lesion_pct:.1f}% of leaf (severity: {g.get('severity', '-')})",
                  f"- Cause: {g.get('cause', '-')}",
                  f"- Typical symptoms: {g.get('symptoms', '-')}",
                  f"- What to do now: {g.get('action', '-')}"] + ([f"- Note: {r.note}"] if r.note else []) + [""]
        for title, key in [("Cultural / field practices", "cultural"), ("Organic / biological options", "organic"),
                           ("Chemical options (active ingredients)", "chemical")]:
            if g.get(key):
                lines.append(f"**{title}**")
                lines += [f"- {s}" for s in g[key]]
                lines.append("")
        if g.get("prevention"):
            lines += [f"**Prevention:** {g['prevention']}", ""]
    if results and results[0].guidance.get("disclaimer"):
        lines += ["---", f"_{results[0].guidance['disclaimer']}_"]
    return "\n".join(lines)


def to_json(results):
    return json.dumps([dict(box=r.box, label=r.label, confidence=r.confidence, top_k=r.top_k,
                            lesion_pct=round(r.lesion_pct, 2), guidance=r.guidance) for r in results], indent=1)
