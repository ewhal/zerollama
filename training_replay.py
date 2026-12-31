"""Bounded, deterministic rehearsal for the experimental SLEEP recipe (no ML imports)."""
from __future__ import annotations

import random


def mix_replay(examples: list[dict], replay: list[dict], *, limit: int, seed: int) -> list[dict]:
    if not examples or not 2 <= limit <= 512:
        raise ValueError("examples required; replay limit must be 2..512")
    # A corrected source supersedes all its old examples, even if wording changed.
    replaced = {e["source_id"] for e in examples}
    old = [e for e in replay if e["source_id"] not in replaced]
    rng = random.Random(seed)

    def unique(rows):
        seen, out = set(), []
        for e in rows:
            key = (e["prompt"], e["response"])
            if key not in seen:
                seen.add(key)
                out.append(dict(e))
        rng.shuffle(out)
        return out

    new, old = unique(examples), unique(old)
    # Allocate roughly half to each, filling unused quota from the other pool.
    n_new = min(len(new), (limit + 1) // 2 if old else limit)
    n_old = min(len(old), limit - n_new)
    n_new = min(len(new), limit - n_old)
    rows = new[:n_new] + old[:n_old]
    rng.shuffle(rows)
    return rows


def retention_key(text):
    return " ".join(text.split()).casefold()


def mix_retention(examples, replay, retention, *, limit, seed):
    """Reserve a bounded quarter-sized quota for an explicit development pool.

    Empty retention preserves the original replay selection exactly. Retention
    records are never added to the knowledge journal or synthesized from probes.
    """
    facts = mix_replay(examples, replay, limit=limit, seed=seed)
    if not retention:
        return facts
    if not isinstance(retention, list) or len(retention) > 128 or limit < 4:
        raise ValueError("retention_examples requires 1..128 records and max_examples >= 4")
    sources = {e["source_id"] for e in examples + replay}
    prompts = {retention_key(e["prompt"]) for e in examples + replay}
    pool = []
    for row in retention:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip()
                                            for k in ("source_id", "prompt", "response")):
            raise ValueError("retention examples require source_id, prompt and response")
        if len(row["source_id"].encode()) > 256 or len(row["prompt"].encode()) + len(row["response"].encode()) > 32768:
            raise ValueError("retention example exceeds text limits")
        source, prompt = row["source_id"], retention_key(row["prompt"])
        if source in sources or prompt in prompts:
            raise ValueError("retention sources/prompts must be unique and disjoint from knowledge/replay")
        sources.add(source)
        prompts.add(prompt)
        pool.append(dict(row))
    # Floor(actual facts / 3) yields at most ~25% retention in an underfull
    # dataset; at capacity reserve floor(limit / 4). Tiny pools retain one row.
    count = min(len(pool), max(1, len(facts) // 3), limit // 4)
    rng = random.Random(seed)
    rng.shuffle(pool)
    facts = mix_replay(examples, replay, limit=limit - count, seed=seed)
    rows = facts + pool[:count]
    rng.shuffle(rows)
    return rows
