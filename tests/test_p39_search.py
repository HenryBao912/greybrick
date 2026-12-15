"""The search loop of experiments/p39_flip.py against a brute-force answer, on random made-up errors. No image, no FLIP.

It covers: the first match, the two tolerances, the best score inside the equal-download band (also when a better mix
comes after the first match), a material with no match, mixes left early, and a second start at a random line.
"""
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p39_flip as p  # noqa: E402


def test_search_agrees_with_brute_force():
    rnd = random.Random(7)
    stats = {"trials": 0, "match": 0, "no match": 0, "match in band": 0, "left early": 0, "restarts": 0, "better after first": 0}
    for trial in range(1500):
        n, cases = rnd.randint(1, 40), rnd.choice([1, 5])
        bpp = 4.0
        down = np.array(sorted(rnd.choice([rnd.uniform(1, 12), rnd.uniform(3.8, 4.1), 4.04, 4.0]) for _ in range(n)))
        psnr = np.array([rnd.uniform(20, 40) for _ in range(n)])
        order = np.lexsort((-psnr, down))
        target = rnd.uniform(0.05, 0.12)
        errs = [[max(0.0, rnd.gauss(rnd.choice([0.2, 0.1, target, target + 0.0005, 0.06]), 0.02)) for _ in range(cases)] for _ in range(n)]
        budget = bpp * p.EQUAL_BAND
        def errors_of(i, stop):
            out = []
            for e in errs[i]:
                out.append(e)
                if sum(out) > stop:
                    break
            return out
        rows = []
        p.search(order, down, budget, errors_of, target, cases, [], rows.append)
        # a restart at a random line must give the same lines
        k = rnd.randint(0, len(rows) - 1)
        again = [dict(r) for r in rows[:k]]
        for r in again: r.pop("end", None)
        if again == rows[:k]:                       # (a cut line with "end" cannot be a stopped search)
            p.search(order, down, budget, errors_of, target, cases, again, again.append)
            assert again == rows, (trial, "restart")
            stats["restarts"] += 1
        got = p.figures_of(target, bpp, rows, cases, float(down.max()))
        # brute force
        score = [sum(e) / cases for e in errs]
        seq = [int(i) for i in order]
        first = next((i for i in seq if score[i] <= target), None)
        assert got["match"] == (first is not None), trial
        if first is not None:
            assert got["first"]["mix"] == first and abs(got["figure"] - down[first] / bpp) < 1e-12, trial
        else:
            assert abs(got["figure"] - down.max() / bpp) < 1e-12, trial
        for tol in p.TOLERANCES:
            hit = next((i for i in seq if score[i] <= target + tol), None)
            want = None if hit is None else down[hit] / bpp
            assert (got["by_tolerance"][tol] is None) == (want is None) and (want is None or abs(got["by_tolerance"][tol] - want) < 1e-12), (trial, tol)
        inside = [score[i] for i in seq if down[i] <= budget]
        assert (got["equal"] is None) == (not inside) and (not inside or abs(got["equal"] - min(inside)) < 1e-12), (trial, "equal", got["equal"], inside)
        assert rows[-1]["end"] == ("match" if first is not None else "no match") and all("end" not in r for r in rows[:-1])
        stats["trials"] += 1; stats["match" if first is not None else "no match"] += 1
        stats["match in band"] += first is not None and down[first] <= budget
        stats["left early"] += sum(len(r["errors"]) < cases for r in rows)
        stats["better after first"] += first is not None and down[first] <= budget and min(inside) < score[first] - 1e-15
    assert stats["no match"] > 50 and stats["better after first"] > 300 and stats["left early"] > 1000 and stats["restarts"] == stats["trials"]


if __name__ == "__main__":
    test_search_agrees_with_brute_force()
    print("ok")
