from phonoweave.compare_sessions import compare


def test_flipped_pairs_are_reported() -> None:
    left = {
        "la": {"onset": "l", "final": "a", "connection": "l", "tail": "a"},
        "lu": {"onset": "l", "final": "u", "connection": "lw", "tail": "u"},
        "lan": {"onset": "l", "final": "an", "connection": "l", "tail": "an"},
    }
    right = {**left, "lu": {**left["lu"], "connection": "l"}}
    rows = {row["name"]: row for row in compare(left, right)}
    assert rows["l"]["flips"] == [("a", "u"), ("an", "u")]
    assert rows["VC"]["flips"] == []
