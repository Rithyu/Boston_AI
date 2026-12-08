"""k of n identity consistency on labelled subjects (evaluation/identity.py, D-066)."""
from evaluation.identity import identity_consistency, text

SUBJECTS = {"a1": ["worker_A"], "a2": ["worker_A"], "a3": ["worker_A"], "b1": ["person_B"], "c1": ["person_C"],
            "c2": ["person_C"]}
GID = {"Camera_0000:1": "G3", "Camera_0001:4": "G3", "Camera_0002:7": "G10", "Camera_0002:9": "G5",
       "Camera_0003:2": "G5"}


def test_k_of_n_counts_the_largest_share_in_one_global_id():
    r = identity_consistency([("a1", "Camera_0000:1"), ("a2", "Camera_0001:4"), ("a3", "Camera_0002:7")], SUBJECTS, GID)
    (row,) = r["subjects"]
    assert (row["subject"], row["k_in_one_global_id"], row["events_matched"]) == ("worker_A", 2, 3)
    assert row["most_common_gid"] == "G3" and row["global_ids"] == ["G3", "G10"]  # numeric order, not text order
    assert r["identity_status"] == "tentative"


def test_a_global_id_with_two_subjects_is_reported():
    r = identity_consistency([("b1", "Camera_0002:9"), ("c1", "Camera_0003:2")], SUBJECTS, GID)
    assert r["global_ids_with_several_subjects"] == {"G5": ["person_B", "person_C"]}
    assert "G5 (person_B + person_C)" in text(r)


def test_events_without_a_global_id_are_counted_not_dropped():
    r = identity_consistency([("c1", None), ("c2", "Camera_9999:1")], SUBJECTS, GID)
    (row,) = r["subjects"]
    assert (row["events_matched"], row["no_global_id"], row["k_in_one_global_id"], row["most_common_gid"]) == (2, 2, 0, None)
    assert "2 without a global id" in text(r)


def test_labels_outside_the_key_are_ignored():
    assert identity_consistency([("zz", "Camera_0000:1")], SUBJECTS, GID)["subjects"] == []
