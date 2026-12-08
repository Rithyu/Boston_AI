"""The detector vocabulary file (D-065)."""

import pytest

from infrastructure.detector_vocab import load_vocabulary


def test_the_vocabulary_file_names_the_approved_classes():
    assert load_vocabulary() == ["person", "stack of boxes", "pallet", "forklift", "mobile robot"]


@pytest.mark.parametrize("text", ["classes: []", "classes: [person, person]", "classes: [person, '']", "{}"])
def test_a_bad_vocabulary_file_is_refused(tmp_path, text):
    p = tmp_path / "v.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_vocabulary(p)
