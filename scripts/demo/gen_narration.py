"""Generate English narration for the CHOREO AAAI'27 demo video via edge-tts.

Writes one mp3 per section plus a timings JSON with sentence-level offsets
(used for subtitle sync and for sizing the figure-driven sections).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import edge_tts

OUT = Path("outputs/aaai_demo/narration")
OUT.mkdir(parents=True, exist_ok=True)

VOICE = "en-US-ChristopherNeural"
RATE = "+0%"

NARRATION = {
    "teaser": [
        "CHOREO enables continuous execution of heterogeneous humanoid skills.",
        "Given one language instruction, the robot walks, squats, turns, kicks, and waves, with no stops in between.",
    ],
    "motivation": [
        "Humanoid skills are learned from motion capture, reinforcement learning, and generative models.",
        "But different trajectories, interfaces, and controllers keep them isolated.",
        "Can these pretrained capabilities be accumulated, reused, and composed, without retraining?",
    ],
    "overview": [
        "CHOREO represents every humanoid skill as a trajectory.",
        "An LLM planner decomposes the instruction into a normalized skill sequence.",
        "Heterogeneous sources are converted offline into a shared SkillMotion library.",
        "Each skill is bound to its most suitable tracker, and consecutive skills are connected by adaptive transitions.",
        "The result is continuous execution on the Unitree G1.",
    ],
    "skillmotion": [
        "Every skill is materialized, canonicalized, and annotated into a unified SkillMotion: a trajectory with joint states, root pose, foot contact, semantics, and boundaries.",
        "Different skills now share one representation.",
    ],
    "tracker": [
        "Different trackers have complementary strengths.",
        "CHOREO validates every candidate offline, and selects the most suitable tracker for each SkillMotion.",
        "On eight-action sequences, CHOREO reaches 57.9 percent success, while the best fixed tracker reaches only 33.3 percent.",
    ],
    "transition": [
        "To connect two skills, CHOREO blends compatible boundaries with cubic Hermite interpolation.",
        "When the boundary gap is large, it retrieves a bridge motion, and blends both new boundaries.",
        "Across long sequences, this adaptive strategy clearly outperforms every fixed transition baseline.",
    ],
    "longhorizon": [
        "One instruction.",
        "Five heterogeneous skills, from reinforcement learning, motion capture, and a diffusion model, executed continuously on the Unitree G1.",
    ],
    "conclusion": [
        "CHOREO. Every humanoid skill as a trajectory.",
    ],
}


async def gen_section(name: str, sentences: list[str]):
    text = " ".join(sentences)
    comm = edge_tts.Communicate(text, VOICE, rate=RATE, boundary="sentence")
    audio = bytearray()
    cues = []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
        elif chunk["type"] == "SentenceBoundary":
            cues.append({
                "offset": chunk["offset"] / 10_000_000,
                "duration": chunk["duration"] / 10_000_000,
                "text": chunk["text"],
            })
    mp3 = OUT / f"{name}.mp3"
    mp3.write_bytes(bytes(audio))
    return {"section": name, "mp3": str(mp3), "sentences": sentences, "cues": cues}


async def main():
    results = []
    for name, sentences in NARRATION.items():
        r = await gen_section(name, sentences)
        results.append(r)
        total = max((c["offset"] + c["duration"] for c in r["cues"]), default=0)
        print(f"{name}: {len(r['cues'])} cues, audio ~{total:.2f}s")
        for c in r["cues"]:
            print(f"   {c['offset']:6.2f} +{c['duration']:5.2f}  {c['text'][:70]}")
    (OUT / "timings.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", OUT / "timings.json")


if __name__ == "__main__":
    asyncio.run(main())
