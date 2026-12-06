"""
    One configuration of the benchmark - one model, one problem, one seed, one solver.

        python run_experiment.py --conf job.conf --count       how many tasks the grid expands to
        python run_experiment.py --conf job.conf --list        the task list, each line led by its index
        python run_experiment.py --conf job.conf --index 7     run task 7 and write its result
        python run_experiment.py --conf job.conf --index 7 --live   ... and trace it as it goes

    A task writes results/<model>_<problem>_d<n_dim>_m<n_obj>_s<seed>_<solver>.{csv,npz}, under --live
    the matching logs/trace_<...>.log - what each iteration learnt and the evaluations it made.
"""
import argparse, inspect, io, contextlib, os, re, sys, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))   # the library lives in src/core

import numpy as np
import pandas as pd
from core import models

MODELS = {"baseline": "LinearModel", "cas": "ChoquetModel", "las": "LipschitzModel"}


def read_conf(path):
    conf, key = {}, None
    with open(path) as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" in line:
                key, value = (part.strip() for part in line.split("=", 1))
                conf[key] = []
            elif key is None:
                raise SystemExit(f"{path}: a value before any key: {line}")
            else:
                value = line
            conf[key] += [v.strip() for v in value.split(",") if v.strip()]
    return conf


def combos(conf):
    """
        combo_<name> = A, B, C in the conf is one ExtendedProblem joining those problems in that
        order, and combo_<name>_order = 2, 0, 3 keeps and reorders its objectives. A part may be
        an aggregation, agg_<name>.
    """
    return {k: v for k, v in conf.items() if k.startswith("combo_") and not k.endswith("_order")}


def aggs(conf):
    """
        agg_<name> = Function(p), A, B in the conf is that aggregation function (agg.py) of the
        objectives of A, B, ... - one objective, so it is used as a part of a combination.
    """
    return {k: v for k, v in conf.items() if k.startswith("agg_") and not k.endswith("_weights")}


def leaves(name, conf):
    "the problem classes behind a name, through the combinations and aggregations it is made of"
    if name in combos(conf):
        parts = combos(conf)[name]
    elif name in aggs(conf):
        parts = aggs(conf)[name][1:]        # past the function
    else:
        return [name]
    return [leaf for part in parts for leaf in leaves(part, conf)]


def takes_n_obj(name, conf):
    "whether the grid chooses this problem's objectives - true of DTLZ, false of a combination"
    from core import tests
    return (name not in combos(conf)
            and "n_obj" in inspect.signature(getattr(tests, name)).parameters)


def build_problem(name, n_dim, n_obj, conf):
    "one problem instance: a combination, one the grid sizes in both spaces, or n_dim alone"
    from core import tests

    parts = combos(conf).get(name)
    if parts is None:
        build = getattr(tests, name)
        return build(n_dim = n_dim, n_obj = n_obj) if takes_n_obj(name, conf) else build(n_dim = n_dim)

    return tests.ExtendedProblem(problems = [build_part(part, n_dim, conf) for part in parts],
                                 order = [int(v) for v in conf.get(name + "_order", [])] or None)


def build_part(part, n_dim, conf):
    "a part of a combination or an aggregation: an aggregation, or a problem that takes this n_dim"
    from core import tests

    if part in aggs(conf):
        return build_agg(part, n_dim, conf)
    cls = getattr(tests, part)      # a part fixing its own size goes in bare
    return cls if getattr(cls, "N_VAR", None) else cls(n_dim = n_dim)


def build_agg(name, n_dim, conf):
    """
        The function of agg_<name> is written Function, Function(p) or Function(p).dual:
            p       lambda_param of SchweizerSklar and Frank
            p       r of QAM, the weighted power mean: g(t) = t^r, or log(t) if r = 0, 1 by default (p. 48)
            .dual   the t-conorm, N-dual of the t-norm with N(t) = 1 - t
    """
    from core import agg

    spec, *parts = aggs(conf)[name]
    match = re.fullmatch(r"(\w+)(?:\((.+)\))?(\.dual)?", spec.replace(" ", ""))
    if match is None:
        raise SystemExit(f"{name}: cannot read the function {spec!r}")
    cls, param = getattr(agg, match[1]), None if match[2] is None else float(match[2])
    problems = [build_part(part, n_dim, conf) for part in parts]

    if cls is agg.QAM:
        r = 1.0 if param is None else param
        gen, inv_gen = (np.log, np.exp) if r == 0 else (lambda t: t ** r, lambda s: s ** (1 / r))
        w = conf.get(name + "_weights")
        func = cls(problems, gen = gen, inv_gen = inv_gen, w_vec = [float(v) for v in w] if w else None)
    else:
        func = cls(problems) if param is None else cls(problems, param)
    return func.dual() if match[3] else func


def tasks(conf):
    """
        Every (model, problem, n_dim, n_obj, seed, solver) the grid covers,
        in the order the conf lists the problems.

        - Problems with fixed n_dim: may take dec_dims in conf, but ignore during evaluations
        - Problems with fixed n_obj: ignore obj_dims in conf
    """
    from core import tests          # for the sizes the problem classes fix themselves

    dec_dims, obj_dims = ([int(v) for v in conf[k]] for k in ("dec_dims", "obj_dims"))
    seeds, solvers = [int(v) for v in conf["seeds"]], conf["solvers"]

    out = []
    for problem in conf["problems"] + list(combos(conf)):
        if problem in aggs(conf):
            raise SystemExit(f"{problem} is one objective: use it in a combination, e.g. combo_<name> = ZDT2, {problem}")
        sizes = [getattr(getattr(tests, p), "N_VAR", None) for p in leaves(problem, conf)]
        fixed = max(sizes) if all(sizes) else None
        chosen = takes_n_obj(problem, conf)
        for n_dim in ([fixed] if fixed else dec_dims):
            # a combination's objectives are its parts' put together, so they are counted by building it
            for n_obj in (obj_dims if chosen else [build_problem(problem, n_dim, None, conf).n_obj]):
                if chosen and n_dim <= n_obj:
                    continue
                out += [(model, problem, n_dim, n_obj, seed, solver)
                        for model in conf["models"] for seed in seeds for solver in solvers]
    return out


def stem(task):
    # the model goes first and the solver last, so benchmark.py matches a run to its cell by dropping both
    return "{}_{}_d{}_m{}_s{}_{}".format(*task)


def finite(A):
    "rows free of nan/inf - an unbounded problem can return either"
    A = np.atleast_2d(A)
    return A[np.all(np.isfinite(A), 1)]


def run(task, conf, results_dir, logs_dir = None, trace_rows = 50, live = False):
    model_key, problem_name, n_dim, n_obj, seed, solver = task
    max_iter = int(conf["max_iter"][0])
    max_eval = int(conf["max_eval"][0])

    problem = build_problem(problem_name, n_dim, n_obj, conf)
    extra = (dict(method = int(conf["cas_method"][0])) if model_key == "cas" else
             dict(type = conf["las_type"][0]) if model_key == "las" else {})
    model = getattr(models, MODELS[model_key])(
        problem = problem, max_iter = max_iter, max_eval = max_eval, random_state = seed,
        solver = solver, **extra)

    row = dict(model = model_key, problem = problem_name, n_dim = n_dim, n_obj = n_obj, seed = seed,
               solver = solver, max_iter = max_iter, max_eval = max_eval, status = "ok")
    if problem.n_obj != n_obj:
        row["status"] = f"n_obj mismatch: grid says {n_obj}, {problem_name} builds {problem.n_obj}"

    # logs/trace_<model>_<problem>_d<n_dim>_m<n_obj>_s<seed>.log
    trace_path = None if logs_dir is None or not live else os.path.join(
        logs_dir, "trace_" + stem(task) + ".log")
    callback = None
    if trace_path is not None:
        from core.utils import live_trace
        callback = live_trace(trace_path, trace_rows or None)

    try:
        with contextlib.redirect_stdout(io.StringIO()):      # the solvers print; keep the log clean
            model.solve(callback)
    except Exception as exc:
        row["status"] = f"{type(exc).__name__}: {exc}"[:200]
        traceback.print_exc()

    row["wallclock"] = round(model.wallclock_time, 4)        # solve() times itself, failures too
    if trace_path is not None and os.path.exists(trace_path):
        row["trace"] = trace_path
    row["n_func_eval"], row["n_iter"] = int(model.num_func_eval), int(model.iteration)

    wide = lambda A, width: np.empty((0, width)) if A is None or not len(A) else np.asarray(A)
    PF = finite(wide(model.PF, model.PF_dim))
    row["archive"] = len(PF)

    # written for every task, failures included, so the directory of npz IS the sweep
    np.savez_compressed(os.path.join(results_dir, stem(task) + ".npz"),
                        PF = PF, PS = wide(model.PS, model.PS_dim),
                        obj_hist = finite(wide(model.obj_hist, model.PF_dim)),
                        iter_hist = model.iter_hist, w_hist = wide(model.w_hist, model.PF_dim),
                        scal_hist = np.asarray(model.scal_hist, dtype = float),
                        **row)

    return row


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--conf", default = os.path.join(HERE, "job.conf"))
    parser.add_argument("--results", default = None, help = "defaults to the results_dir in the conf")
    parser.add_argument("--index", type = int, help = "which task to run (0 based)")
    parser.add_argument("--count", action = "store_true", help = "print how many tasks there are")
    parser.add_argument("--list", action = "store_true",
                        help = "print every task, one per line, led by its 0 based index")
    parser.add_argument("--live", action = "store_true",
                        help = "trace the run into logs/trace_<task>.log while it goes")
    parser.add_argument("--trace-rows", type = int, default = 0,
                        help = "points listed per iteration in the trace log; 0 writes all of them")
    args = parser.parse_args()

    conf = read_conf(args.conf)
    grid = tasks(conf)
    results_dir = args.results or os.path.join(HERE, conf.get("results_dir", ["results"])[0])

    if args.count:
        print(len(grid))
    elif args.list:
        # the leading number is the --index / SLURM array id of that row
        width = len(str(len(grid) - 1))
        print("\n".join(f"{i:>{width}} " + " ".join(str(part) for part in task)
                        for i, task in enumerate(grid)))
    elif args.index is None:
        parser.error("give --index, --count or --list")
    elif not 0 <= args.index < len(grid):
        parser.error(f"index {args.index} is outside 0..{len(grid) - 1}")
    else:
        logs_dir = os.path.join(HERE, "logs")
        for directory in (results_dir, logs_dir):
            os.makedirs(directory, exist_ok = True)

        task = grid[args.index]
        print(f"task {args.index}: {' '.join(str(part) for part in task)}", flush = True)
        row = run(task, conf, results_dir, logs_dir, args.trace_rows, args.live)
        pd.DataFrame([row]).to_csv(os.path.join(results_dir, stem(task) + ".csv"), index = False)
        print({k: row[k] for k in ("status", "archive", "n_func_eval", "wallclock")}, flush = True)
        if "trace" in row:
            print("trace written to", row["trace"], flush = True)


if __name__ == "__main__":
    main()
