from pathlib import Path
import csv, hashlib, json
import numpy as np
ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6714 and len({r["id"] for r in rows}) == 6714
    return {r["id"]: r for r in rows}

# Verify supplied files before computation.
manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
for name, info in manifest["inputs"].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == info["sha256"], name
reference = read("CHAMP80_GQ20_EXPLORATORY_submission.csv")
ids = list(reference)  # Use only IDs/order here; reference answers are checked AFTER prediction.

def probabilities(name):
    rows = read(name)
    assert set(rows) == set(ids), name
    p = np.array([[float(rows[i]["p_" + c]) for c in "abcd"] for i in ids], dtype=np.float64)
    assert np.isfinite(p).all() and (p >= 0).all()
    assert np.allclose(p.sum(axis=1), 1, atol=1e-5)
    return p / p.sum(axis=1, keepdims=True)

old_g = probabilities("old_gemma_probabilities.csv")
old_q = probabilities("old_qwen_probabilities.csv")
new_g = probabilities("new_gemma_mean5_probabilities.csv")
new_q = probabilities("new_qwen_mean5_probabilities.csv")
# Keep original operation order. Equivalent weights: .48, .32, .10, .10.
p = .8 * (.6 * old_g + .4 * old_q) + .2 * (.5 * new_g + .5 * new_q)
answers = np.array(list("abcd"))[p.argmax(axis=1)]  # Exact ties choose a, then b, c, d.
output = ROOT / "reproduced_submission.csv"
with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "answer"])
    writer.writerows(zip(ids, answers))
mismatches = sum(reference[i]["answer"] != answer for i, answer in zip(ids, answers))
assert mismatches == 0, f"Answer mismatches: {mismatches}"
report = dict(rows=len(ids), answer_mismatches=mismatches,
              byte_identical=output.read_bytes() == (ROOT / "CHAMP80_GQ20_EXPLORATORY_submission.csv").read_bytes(),
              sha256=hashlib.sha256(output.read_bytes()).hexdigest(), numpy_version=np.__version__)
(ROOT / "reproduction_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print(output)
