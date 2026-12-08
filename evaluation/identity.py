"""Identity consistency of floor-plane tracks on the labelled subjects (Review Phase 2 Step 7, D-066). Evaluation only.

For each labelled subject of the answer key (worker_A, person_B, ...): of the n labelled events the scorer matched to
a prediction, how many share one global id ("k of n"), and which global ids hold more than one subject. The answer
key is read, never used to set anything. The scorer matches by time and camera, not by identity, so a match can be
the wrong person; this report is where that shows (D-066: G5 holds person_B and person_C).

Counts, never percentages. An event whose predicted track has no global id (not a person track, or never projected
on the floor) is counted as "no global id", not dropped.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping


def identity_consistency(matches: Iterable[tuple[str, str | None]], subjects: Mapping[str, list[str]],
                         gid_of: Mapping[str, str]) -> dict:
    """matches: (label event id, predicted track id or None) for each matched label. subjects: label event id ->
    subject ids in the key. gid_of: local track id ("Camera_0001:10") -> global id ("G3")."""
    per: dict[str, list[str | None]] = defaultdict(list)
    holders: dict[str, set[str]] = defaultdict(set)
    for label_id, track in matches:
        gid = gid_of.get(track) if track else None
        for subject in subjects.get(label_id, []):
            per[subject].append(gid)
            if gid is not None:
                holders[gid].add(subject)
    rows = []
    for subject in sorted(per):
        gids = per[subject]
        counted = Counter(g for g in gids if g is not None)
        top, k = (counted.most_common(1)[0] if counted else (None, 0))
        rows.append({"subject": subject, "events_matched": len(gids), "k_in_one_global_id": k, "most_common_gid": top,
                     "global_ids": sorted(counted, key=_gid_order), "no_global_id": sum(g is None for g in gids)})
    shared = {g: sorted(s) for g, s in sorted(holders.items(), key=lambda kv: _gid_order(kv[0])) if len(s) > 1}
    return {"subjects": rows, "global_ids_with_several_subjects": shared,
            "identity_status": "tentative", "note": "the scorer matches by time and camera, not identity"}


def _gid_order(g: str) -> int:
    return int(g[1:]) if g[1:].isdigit() else 10**9


def text(result: dict) -> str:
    lines = ["identity on labelled subjects (floor-plane tracks, tentative; evaluation only):"]
    for r in result["subjects"]:
        extra = f"; {r['no_global_id']} without a global id" if r["no_global_id"] else ""
        where = f" ({r['most_common_gid']})" if r["most_common_gid"] else ""
        lines.append(f"  {r['subject']}: {r['k_in_one_global_id']} of {r['events_matched']} matched events in one "
                     f"global id{where}; global ids {', '.join(r['global_ids']) or 'none'}{extra}")
    shared = result["global_ids_with_several_subjects"]
    lines.append("  global ids holding several subjects: "
                 + (", ".join(f"{g} ({' + '.join(s)})" for g, s in shared.items()) if shared else "none"))
    return "\n".join(lines)
