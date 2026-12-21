import json

from roadmap_predictor import ledger


def test_hash_chain_detects_edits(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append([{"id": "a", "claim": "X ships Y", "probability": 0.4},
                   {"id": "b", "claim": "X ships Z", "probability": 0.3}], path)
    ok, _ = ledger.verify(path)
    assert ok
    lines = path.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["probability"] = 0.9                      # rewrite history
    lines[0] = json.dumps(rec, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")
    ok, msg = ledger.verify(path)
    assert not ok and "changed" in msg


def test_deleting_a_record_breaks_chain(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append([{"id": str(i), "claim": "c"} for i in range(3)], path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    ok, msg = ledger.verify(path)
    assert not ok and "chain" in msg
