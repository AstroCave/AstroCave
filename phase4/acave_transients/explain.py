"""Two local models agree on the words, negotiating the correct answer back and forth.

The measurements and the verdict come from code (whynot.py); this only puts them in plain sentences, and two local
models (Ollama on this computer) must agree that the sentences say what the numbers say:
  1. the DRAFTER (fast: Nemotron 3.5 Lightning) writes 2-4 sentences from the facts alone;
  2. the REVIEWER (careful: Qwen3.8 27B, the most accurate in testing) checks every claim against the facts and answers
     AGREE, or lists what is wrong;
  3. on a list, the drafter rewrites with it; at most ROUNDS rounds;
  4. code then checks that every number in the final text is one of the facts' numbers (no invented figure).
Agreement + the number check: "checked by both models". Otherwise the text is shown with the disagreement and the
plain verdict stays the answer. Models are the user's choice (rig.json "explain_models": {"draft", "review"});
nothing leaves this computer.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

OLLAMA = "http://127.0.0.1:11434/api/chat"
DRAFT, REVIEW = "nemotron-3.5-lightning:30b-a3b-q8_0", "qwen3.8:27b-q8_0"
ROUNDS = 3
TIMEOUT_S = 900

SYS_DRAFT = ("You explain an astronomy measurement to an amateur astronomer in 2-4 plain sentences. Use ONLY the facts "
             "given (JSON). Do not add any number that is not in the facts. Do not guess causes the facts do not support. "
             "Start with the verdict in your own words. Name every asteroid or variable star the facts name. Say the "
             "exact reason the verdict gives (which test, its number, what it needed). Never generalise beyond these "
             "facts: no words like usually, routinely, typically, commonly, often, generally.")
SYS_REVIEW = ("You check a short explanation against the facts (JSON) it was written from. Every claim and every number "
              "must follow from the facts; it must name the asteroid or variable star the facts name and give the exact "
              "reason in the verdict; it must not generalise beyond the facts. Answer with exactly one line 'AGREE' if it "
              "is correct and complete enough, or 'DISAGREE:' followed by a short list of what is wrong or missing.")
GENERALISING = ("usually", "routinely", "typically", "commonly", "often", "generally", "normally", "as expected")
KEEP = ("target", "night", "verdict", "sn_at_point", "night_depth_G", "night_frames", "asteroids", "variables",
        "detector_replay", "in_sources", "in_faint_list", "inside_frame", "night_searched")


def brief(facts: dict) -> dict:
    """Only what the explanation is about (the whole record misleads small models: an early wording
    called the night's left-out counts proof that "similar results are routinely processed this way")."""
    out = {k: facts[k] for k in KEEP if k in facts}
    out["asteroids"] = [a for a in out.get("asteroids") or [] if a.get("arcsec", 99) < 30]
    out["variables"] = [v for v in out.get("variables") or [] if v.get("arcsec", 99) < 30]
    return out


def problems(text: str, facts: dict) -> list[str]:
    """What code finds wrong with a wording: numbers not in the facts, a named object left out, generalising words."""
    out = []
    bad_n = numbers_ok(text, facts)
    if bad_n:
        out.append(f"these numbers are not in the facts: {', '.join(bad_n)}")
    low = text.lower()
    for o in (facts.get("asteroids") or []) + (facts.get("variables") or []):
        name = str(o.get("name", ""))
        core = name.split(")")[-1].strip() if ")" in name else name
        if core and core.lower() not in low:
            out.append(f"it does not name {name}")
    g = [w for w in GENERALISING if w in low]
    if g:
        out.append(f"it generalises beyond the facts ({', '.join(g)}): say only what these measurements show")
    return out


def models() -> tuple[str, str]:
    try:
        m = json.loads((Path.home() / "ACave-dev" / "rig.json").read_text()).get("explain_models") or {}
        return m.get("draft") or DRAFT, m.get("review") or REVIEW
    except (OSError, ValueError):
        return DRAFT, REVIEW


def chat(model: str, system: str, user: str, ask=None) -> str:
    if ask is not None:
        return ask(model, system, user)
    body = {"model": model, "stream": False, "options": {"temperature": 0.2},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:   # noqa: S310 - this computer's own Ollama
        txt = json.loads(r.read()).get("message", {}).get("content", "")
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()


def _numbers(text: str) -> set[str]:
    return {n.lstrip("+") for n in re.findall(r"[-+]?\d+(?:\.\d+)?", text)}


def numbers_ok(text: str, facts: dict) -> list[str]:
    """Numbers in the text that are not in the facts (dates and nights count as theirs)."""
    allowed = _numbers(json.dumps({k: v for k, v in facts.items() if not k.startswith("_")}, default=str))
    return sorted(n for n in _numbers(text) if n not in allowed and n not in {str(i) for i in range(0, 11)})


def negotiate(facts: dict, ask=None, say=lambda *_: None) -> dict:
    """{"text", "agreed": bool, "rounds", "how", "disagreement"}; never raises (no models: the verdict alone)."""
    draft_m, review_m = models()
    facts = brief(facts)
    data = json.dumps(facts, default=str)
    try:
        text = chat(draft_m, SYS_DRAFT, f"Facts:\n{data}", ask)
        last = ""
        for rnd in range(1, ROUNDS + 1):
            say(f"explanation: round {rnd}, {review_m} checking {draft_m}'s words")
            review = chat(review_m, SYS_REVIEW, f"Facts:\n{data}\n\nExplanation:\n{text}", ask)
            bad_n = problems(text, facts)
            if review.upper().startswith("AGREE") and not bad_n:
                return {"text": text, "agreed": True, "rounds": rnd,
                        "how": f"written by {draft_m}, checked by {review_m} ({rnd} round{'s' if rnd > 1 else ''}); "
                               "every number is one of the measurements, every named object is in it, nothing generalised"}
            last = review if not review.upper().startswith("AGREE") else ""
            if bad_n:
                last = (last + "\n" if last else "DISAGREE: ") + "; ".join(bad_n)
            text = chat(draft_m, SYS_DRAFT, f"Facts:\n{data}\n\nYour last explanation:\n{text}\n\nThe reviewer says:\n"
                                            f"{last}\n\nWrite it again, fixing these.", ask)
        return {"text": text, "agreed": False, "rounds": ROUNDS, "disagreement": last,
                "how": f"{draft_m} and {review_m} did not agree in {ROUNDS} rounds: the verdict above is the answer"}
    except Exception as e:  # noqa: BLE001 - no local models: the verdict stands alone
        return {"text": "", "agreed": False, "rounds": 0, "how": f"no explanation in words (local models: {str(e)[:120]})"}
