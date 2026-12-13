"""
        python nnls2add_check.py                  wfg4, d = 10, m = 5
        python nnls2add_check.py --problem wfg7 --max-eval 60000

      highs    L1 (least absolute deviation) with an L1 penalty on the interaction masses,
               monotonicity as explicit constraints, solved by HiGHS.
      NNLS     nonnegative least squares in the [Ms | Mp | Mt] reparametrisation over the
               design [x_i | min | max], where theta >= 0 already implies monotonicity.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, SRC)

import numpy as np
import pandas as pd

import core.choquetreg as creg
from core.models import ChoquetModel
from core.tests import WFG
from core.utils import evaluate

ALGOS = ("highs", "NNLS")      # the LP first, then the one Fit2add recommends


def solve(algo, args):
    "one ChoquetModel.solve() with choquetreg.fit pinned to `algo`, timing every fit it makes"
    calls = []
    plain = creg.fit

    def timed(Xy, p, **kwargs):
        t0 = time.perf_counter()
        v = plain(Xy, p, **{**kwargs, "algo": algo})
        calls.append((time.perf_counter() - t0, len(Xy)))
        return v

    model = ChoquetModel(problem = WFG(name = args.problem, n_dim = args.n_dim,
                                       n_obj = args.n_obj),
                         method = 2, solver = args.solver, random_state = args.seed,
                         max_iter = args.max_iter, max_eval = args.max_eval)
    creg.fit = timed
    try:
        model.solve()
    finally:
        creg.fit = plain                    # a check must not leave the module patched
    return model, np.asarray(calls, dtype = float).reshape(-1, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = __doc__,
                                     formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problem", default = "wfg4")
    parser.add_argument("--n-dim", type = int, default = 10)
    parser.add_argument("--n-obj", type = int, default = 5)
    parser.add_argument("--solver", default = "SLSQP")
    parser.add_argument("--max-iter", type = int, default = 50)
    parser.add_argument("--max-eval", type = int, default = 20_000)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    print(f"{args.problem} d = {args.n_dim} m = {args.n_obj} | {args.solver} | "
          f"seed {args.seed} | {args.max_eval} evaluations, {args.max_iter} iterations\n")

    models, fits = {}, {}
    for algo in ALGOS:
        models[algo], fits[algo] = solve(algo, args)
        print(f"  {algo:6} {models[algo].wallclock_time:7.1f}s", flush = True)

    t = evaluate(list(models.values()))         # one shared reference box, as lab.ipynb does
    t.index = pd.Index(ALGOS, name = "algo")
    t["fits"] = [len(fits[a]) for a in ALGOS]
    t["fit_s"] = [fits[a][:, 0].sum() for a in ALGOS]
    t["fit_pct"] = 100 * t.fit_s / t.wallclock_time
    t["max_K"] = [int(fits[a][:, 1].max()) if len(fits[a]) else 0 for a in ALGOS]

    pd.set_option("display.width", 220)
    print("\n" + t.to_string(float_format = lambda v: f"{v:.2f}"))
    print(f"\nNNLS over highs: {t.wallclock_time.highs / t.wallclock_time.NNLS:.1f}x wallclock, "
          f"{t.fit_s.highs / max(t.fit_s.NNLS, 1e-9):.0f}x in the fits, "
          f"hypervolume {t.hypervolume.NNLS / t.hypervolume.highs:.4f} of the LP's")
