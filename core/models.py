from abc import ABC
from contextlib import contextmanager
import numpy as np
from scipy.optimize import minimize, nnls
from scipy.optimize import direct
from scipy.spatial import cKDTree
from .tests import Problem
from pymoo.util.ref_dirs import get_reference_directions

import pyfmtools as fm
from .choquetreg import ChoquetReg
from .slip_interpolant import SLipInterpolant
from .nd_torch import non_dominated_mask_gpu
import time


class _BudgetSpent(Exception):
    "raised by F() when max_eval is reached - the one place evaluations are counted"


# das-dennis grows as C(p + m - 1, m - 1), avoid sets of reference directions exploding:
PARTITIONS = {2: 99, 3: 12, 4: 7, 5: 6, 6: 4, 7: 4, 8: 3, 9: 3, 10: 3}


def angle(u, v):
    """
        The angle in radians between two rays from the origin - [0, pi/2] for non-negative
        vectors, 0 when they are parallel => no penalty.
    """
    u = np.asarray(u, dtype = float).ravel()
    v = np.asarray(v, dtype = float).ravel()
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    # ensure within [-1, 1] => never returns NaN
    return float(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0)))


class BaseModel(ABC):
    def __init__(self,
        problem: Problem = None, random_state: int = 42, w0: np.ndarray = None,
        max_iter: int = 50, max_eval: int = 100_000, tol: float = 1e-3, solver: str = "L-BFGS-B",
        subsample: str = None, subsample_kwargs: dict = None,
        ref_dirs: np.ndarray = None
    ):
        if problem is None:
            raise ValueError("Problem is not specified")

        self.problem: Problem = problem
        self.PF_dim: int = problem.n_obj        # number of single objectives
        self.PS_dim: int = problem.n_dim        # dimensions of space of Pareto set
        self.random_state: int = random_state
        self.solver: str = solver
        self.rng = np.random.default_rng(random_state)

        self.num_func_eval: int = 0
        self.y: np.ndarray  = np.empty(0)       # will be set to vector of ones  - (n_eval,)
        self.PF: np.ndarray = None              # Pareto front - objective space - (n_eval, PF_dim)
        self.PS: np.ndarray = None              # Pareto set   - decision space  - (n_eval, PS_dim)
        self.subsample: str = subsample         # None -> learn_weight() is fitted on the whole PF
        self.subsample_kwargs: dict = dict(subsample_kwargs or {})
        self.PF_fit: np.ndarray = None          # the subset of PF learn_weight() is fitted on - (K', PF_dim)
        self.w: np.ndarray = np.ones(self.PF_dim) / self.PF_dim if w0 is None else np.asarray(w0, dtype = float)       # weight vector for scalarisation
        # reference directions to expand coverage, default to das-dennis
        self.ref_dirs = (np.asarray(ref_dirs, dtype = float) if ref_dirs is not None else
                         get_reference_directions("das-dennis", self.PF_dim,
                                                  n_partitions = PARTITIONS.get(self.PF_dim, 3))) # 3 whenever >7 n_obj

        self._worst: np.ndarray = None          # worst point of the current archive - the utility offset
        self.state_hist: dict = {}              # iteration -> what scalarise() needs besides w

        self.w_hist: np.ndarray = None          # weight used at each evaluation - (n_eval, PF_dim)
        self.obj_hist: np.ndarray = None        # the full history of the OBJECTIVER vectors found
        self.dec_hist: np.ndarray = None        # the full history of the DECISION vectors found
        # self.n_filtered: int = 0                # evaluations already folded into the archive

        self.iter_hist: np.ndarray = np.empty(0, dtype = int)   # iteration index of each evaluation
        self.scal_hist: list = []               # scalarised value at each evaluation, as the solver saw it
        self.pf_hist: dict = {}                 # iteration -> mask of obj_hist that filter_PF_PS() kept
        self.sub_hist: dict = {}                # iteration -> rows handed to learn_weight()
        self.iteration: int = 0                 # current outer iteration
        self.wallclock_time: float = np.nan     # seconds in solve(); stays nan unless it finished
        self.time_hist: dict = {}               # iteration -> seconds in "learn", "search", "filter"

        # Termination criteria
        self.max_iter: int = max_iter           # outer iterations threshold
        self.max_eval: int = max_eval           # number of function evaluations threshold
        self.tol: float = tol                   # solvers' tolerance threshold


    def learn_weight(self):
        raise NotImplementedError("The learning mechanism is not defined")


    def scalarise(self, F: np.ndarray, w: np.ndarray):
        raise NotImplementedError("The scalarisation method is not defined")


    def _utility(self, F):
        """
            Turn the objectives into a maximisation problem, so that higher is better and the archive's
            own values are non-negative - what the Choquet integral and its capacity estimation expect.

            Returns None before the first archive exists, i.e. during step 0.
        """
        return None if self._worst is None else - F + self._worst


    def _state(self):
        """
            Everything scalarise() reads besides w. The model keeps only its latest fit, so without
            this a plot of iteration k would be drawn with the function learnt at the last one.
        """
        return dict(worst = self._worst, w = np.array(self.w, dtype = float))


    def _set_state(self, state):
        self._worst, self.w = state["worst"], state["w"]


    @contextmanager
    def as_of(self, iteration):
        """
            Put the model back into the scalarising state it had at `iteration` for the duration of
            the block - an iteration that was never recorded leaves it as it is.
        """
        live = self._state()
        try:
            self._set_state(self.state_hist.get(int(iteration), live))
            yield
        finally:
            self._set_state(live)


    def F(self, x, w, ref_dir = None):
        if self.num_func_eval >= self.max_eval:     # the budget is spent - abandon the solver call
            raise _BudgetSpent

        # Ensure the current point is within the problem's feasible region
        # Assume the feasible region is box constraints
        xl, xu = self.problem.xl, self.problem.xu
        x = np.clip(x, -np.inf if xl is None else xl, np.inf if xu is None else xu)

        # Ensure w is a np.ndarry -> vectorisation for better runtime
        w = np.asarray(w, dtype = float)

        obj_vec = np.asarray(self.problem.evaluate(x), dtype = float)   # Evaluate the multi-objectives
        F_val = float(self.scalarise(obj_vec, w))                       # Scalarisation subject to the weight vector

        if ref_dir is not None:
            F_val += angle(obj_vec / self._worst, ref_dir)    # the angle to the reference ray, as a penalty

        # Save the history - scal_hist is what the solver saw, so the penalty is already in
        self.obj_hist = obj_vec[None, :] if self.obj_hist is None else np.vstack([self.obj_hist , obj_vec])
        self.dec_hist = x[None, :] if self.dec_hist is None else np.vstack([self.dec_hist, x])
        self.w_hist = w[None, :] if self.w_hist is None else np.vstack([self.w_hist, w])

        self.iter_hist = np.append(self.iter_hist, self.iteration)
        self.scal_hist.append(F_val)
        self.num_func_eval += 1     # Save total function evaluations
        return F_val


    @staticmethod
    def non_dominated(obj, kind: str = "strongly", eps: float = 1e-5):
        """
            Boolean mask of the non-dominated rows of obj (minimisation).

            kind:
                "strongly"  the exact Pareto front
                "eps"       the eps-non-dominated points: x dominates y iff it beats y by more than eps in
                            every objective - a superset of the front that grows with eps
                "weakly"    the weakly Pareto optimal front
        """
        keep, front = np.zeros(len(obj), bool), np.empty((0, obj.shape[1]))

        match kind:
            case "strongly":
                # nd_torch compares in blocks and keeps every copy of a repeated point,
                # so it is handed one copy of each, marked back on its first occurrence
                uniq, first = np.unique(obj, axis = 0, return_index = True)
                keep[first[non_dominated_mask_gpu(uniq)[0]]] = True
            case "eps":
                if np.any(np.asarray(eps) < 0):
                    raise ValueError("eps must be non-negative")
                front = obj[BaseModel.non_dominated(obj, "strongly")]
                first = np.zeros(len(obj), bool)                    # one copy per objective vector, as "strongly" keeps
                first[np.unique(obj, axis = 0, return_index = True)[1]] = True
                for i in np.flatnonzero(first):
                    keep[i] = not np.any(np.all(front < obj[i] - eps, 1))
            case "weakly":
                for i in range(len(obj)):
                    front = np.delete(obj, i, 0)
                    keep[i] = not np.any(np.all(front < obj[i], 1))
            case _:
                raise ValueError("Unknown Pareto optimality kind")
        return keep


    @staticmethod
    def _separated(PF, radius, tree = None, p = 2.0):
        if radius <= 0:                         # nothing to separate, so keep the front as it is
            return np.arange(len(PF))
        tree = cKDTree(PF) if tree is None else tree
        alive, keep = np.ones(len(PF), bool), []
        for i in range(len(PF)):
            if alive[i]:                        # query_ball_point returns i itself, so this both
                keep.append(i)                  # records i and retires it
                alive[tree.query_ball_point(PF[i], radius, p = p)] = False
        return np.array(keep, dtype = int)


    @staticmethod
    def subsample_PF(PF, how: str = None, **kwargs):
        """
            Indices of the subset of PF that learn_weight() is fitted on.

            how:
                None                  the whole front
                "radius"              no two kept points within `radius` of each other
                "nearest_neighbours"  same as "radius" but radius is extracted from the front itself:
                                      the `quantile` of the nearest-neighbour distances, "mean" by default.

            Both take `p`, the Minkowski exponent, 2 (Euclidean) by default.
        """
        if len(PF) < 2:
            return np.arange(len(PF))
        match how:
            case None:
                return np.arange(len(PF))
            case "radius":
                if "radius" not in kwargs:
                    raise ValueError("radius method requires a radius")
                radius = kwargs["radius"]
                if radius <= 0:
                    raise ValueError("radius must be positive")
                return BaseModel._separated(PF, radius, p = kwargs.get("p", 2.0))
            case "nearest_neighbours":
                quantile = kwargs.get("quantile", "mean")
                if quantile != "mean" and not (isinstance(quantile, (int, float, np.number)) and 0.0 <= quantile <= 1.0):
                    raise ValueError('quantile must be a number in [0, 1], or "mean"')
                p = kwargs.get("p", 2.0)
                tree = cKDTree(PF)
                # [0] -> distance array and [:, 0] is the point -> so starts from [:, 1]
                # k = 1 -> retrieve itself, hence: k = 2 -> retrieve its nearest neighbour
                nn = tree.query(PF, k = 2, p = p, workers = -1)[0][:, 1]
                radius = nn.mean() if quantile == "mean" else np.quantile(nn, quantile)
                return BaseModel._separated(PF, float(radius), tree, p)
            case _:
                raise ValueError("Unknown subsampling option")


    def filter_PF_PS(self, how: str = None, **kwargs):
        """
            Fold the evaluations made so far into the current front, then pick the subset of it
            that learn_weight() is fitted on - the whole front when `how` is None.
        """
        t0 = time.perf_counter()
        # Follow the Pareto optimality definition
        keep = self.non_dominated(self.obj_hist)
        self.pf_hist[self.iteration] = keep     # what learn_weight() is handed at the next iteration
        self.PF, self.PS = self.obj_hist[keep], self.dec_hist[keep]
        self._worst = np.max(self.PF, axis = 0)
        self._tick("filter", t0)

        t0 = time.perf_counter()
        self.PF_fit = self.PF[self.subsample_PF(self.PF, how, **kwargs)]
        self.sub_hist[self.iteration] = len(self.PF_fit)
        if how is not None:                     # an unsubsampled run traces exactly as it used to
            self._tick("subsample", t0)


    def _tick(self, step, t0):
        t = self.time_hist.setdefault(self.iteration, {})
        t[step] = t.get(step, 0.0) + time.perf_counter() - t0     # adds up the multi-starts of an iteration


    def _search(self, call):
        t0 = time.perf_counter()
        try:
            call()
        except Exception as exc:
            spent = exc
            while spent is not None and not isinstance(spent, _BudgetSpent):
                spent = spent.__cause__
            if spent is None:
                raise
        finally:
            self._tick("search", t0)


    def solve(self, callback = None):
        # keep the search inside the box the test problem is defined on
        bounds = list(zip(self.problem.xl, self.problem.xu)) if self.problem.xl is not None else None

        # the box the random multi-start points are drawn from - the problem's own, not [0, 1)
        lo, hi = ((np.zeros(self.PS_dim), np.ones(self.PS_dim)) if self.problem.xl is None else
                  (np.asarray(self.problem.xl, float), np.asarray(self.problem.xu, float)))

        start = time.perf_counter()

        # Step 0: Initialisation
        self.iteration = 0
        self.state_hist[0] = self._state()      # before any fit - the plain weighted sum
        if callback is not None:
            callback(self, "learn")

        # DIRECT solver
        # Use the given weight vector first
        self._search(lambda: direct(self.F, args = (self.w,),  # solve using scalarised F
                                    bounds = bounds, maxiter = self.PS_dim * 20))

        # Filter out the non-dominated points obtained -> current PF and PS approximation
        self.filter_PF_PS(self.subsample, **self.subsample_kwargs)
        if callback is not None:
            callback(self, "eval")

        # Adaptive Scalarisation
        for it in range(1, int(self.max_iter + 1)):
            self.iteration = it

            # Step 1: Learn weight
            # X is the objective space -> self.PF
            # y is the vector of ones y = [1, 1, ..., 1] whose size is len(self.PF)
            self.y = np.ones(len(self.PF_fit))
            t0 = time.perf_counter()        # not `start` - that one times the whole of solve()
            self.w = self.learn_weight()
            self._tick("learn", t0)
            if callback is not None:
                callback(self, "learn")
            self.state_hist[it] = self._state()

            # Step 2: Optimise subject to the learnt weight
            if it % 5 == 0:
                for ref_dir in self.ref_dirs:   # solve different SOPs wrt ref_dir
                    x = lo + (hi - lo) * self.rng.random(self.PS_dim)            # random intial point for solver
                    self._search(lambda: minimize(self.F, x, args = (self.w, ref_dir), method = self.solver,  # solve using scalarised F
                                                bounds = bounds, tol = self.tol, options={'eps':0.001,'maxiter': 50}))
                    if self.num_func_eval >= self.max_eval:
                        break
            else:
                # Other NLP solvers
                for _ in range(5 * self.PS_dim):
                    x = lo + (hi - lo) * self.rng.random(self.PS_dim)            # random intial point for solver
                    self._search(lambda: minimize(self.F, x, args = (self.w,), method = self.solver,  # solve using scalarised F
                                                bounds = bounds, tol = self.tol, options={'eps':0.001,'maxiter': 50}))
                    if self.num_func_eval >= self.max_eval:
                        break

            # Filter out the non-dominated points obtained -> current PF and PS approximation
            self.filter_PF_PS(self.subsample, **self.subsample_kwargs)
            if callback is not None:
                callback(self, "eval")
            if self.num_func_eval >= self.max_eval: # stop when the # func. eval. budget is reached
                break

        self.wallclock_time = time.perf_counter() - start


    def visualise(self, *args, **kwargs):
        """
            Plot one view of this run - see viz.visualise() for the arguments.
        """
        from .utils import visualise
        return visualise(self, *args, **kwargs)




# ===================================================================
class LinearModel(BaseModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


    def scalarise(self, F, w):
        # the same utility the Choquet model aggregates: -w.u = w.F - w.(worst point), so the minimiser
        # is the plain weighted sum's, but the weights now mean what they mean in a capacity
        utility = self._utility(F)
        return np.dot(F, w) if utility is None else -np.dot(utility, w)


    def learn_weight(self):
        # Adaptively learn the weights from the current Pareto front, on the utilities the scalarisation
        w, _ = nnls(self._utility(self.PF_fit), self.y)    # this solver gives solution s.t. w >= 0

        # argmin of w.F is scale–invariant for w >= 0
        # as the F -> the pf (near the origin 0), the ||w|| diverges
        n = np.linalg.norm(w)
        return w / n if n > 0 else np.ones(self.PF_dim) / self.PF_dim


# ===================================================================





# ===================================================================
class ChoquetModel(BaseModel):
    def __init__(self, method: int = 0,  **kwargs):
        """
            method: for ChoquetReg(), default: 0
            kadd: 2 - assume 2-additive measure/capacity
        """

        super().__init__(**kwargs)

        # Init environment and Choquet aggregator
        self.env = fm.fm_init(self.problem.n_obj)
        self.choquet_reg = ChoquetReg(self.env)
        self.choquet_reg.w_vec = np.asarray(self.w, dtype = float)
        self.choquet_reg.dim = self.problem.n_obj
        self.choquet_reg.idx_i, self.choquet_reg.idx_j = self.choquet_reg.make_pair_indices(self.choquet_reg.dim)
        self.method = method
        self.choquet_reg.b_int = 0.0
        self.subsample = None
        self.subsample_kwargs = dict(quantile = "mean")
        # n = self.problem.n_obj
        # self.choquet_reg.v = np.array([bin(i).count('1') / n for i in range(2 ** n)], dtype = 'float64')    # This raises error for some configurations of DTLZ2


    def scalarise(self, F, w):
        # F: evaluated values of {self.problem.n_job} objectives in MOP -> x in Choquet integral
        # w is the Choquet capacities -> already stoed in `self.choquet_reg.w_vec` -> unused herein
        if self.choquet_reg.method == -1:
            return np.dot(F, w)
        else:
            return -self.choquet_reg.choquet_value(self._utility(F))


    def _state(self):
        # choquet_value() reads v (the capacity), w_vec (the input scaling), b_int and method - the
        # weight in w_hist is w_vec, which is not on its own enough to rebuild the integral
        reg, state = self.choquet_reg, super()._state()
        v = getattr(reg, "v", None)
        state.update(method = reg.method, b_int = reg.b_int,
                     v = None if v is None else np.array(v, dtype = float),
                     w_vec = np.array(reg.w_vec, dtype = float))
        return state


    def _set_state(self, state):
        super()._set_state(state)
        reg = self.choquet_reg
        reg.method, reg.b_int, reg.v, reg.w_vec = state["method"], state["b_int"], state["v"], state["w_vec"]


    def learn_weight(self):
        # Learn the new Choquet capacities
        self.choquet_reg.nm_result = None       # so the nnls branch below does not show the last fit's counts
        if self.PF_fit.shape[0] <= 5:
            w, _ = nnls(self._utility(self.PF_fit), self.y)    # this solver gives solution s.t. w >= 0
            n = np.linalg.norm(w)
            return w / n if n > 0 else np.ones(self.PF_dim) / self.PF_dim

        w = self.choquet_reg.fit_choquet(
            self._utility(self.PF_fit) , self.y,
            use_intercept = False, kadd = 2, method = self.method, enforceone = False
        )
        return w


# ===================================================================


# ===================================================================
class LipschitzModel(BaseModel):
    """
        This model utilises the Lipschitz-continuity-based interpolant as a scalarising function
        Therefore:
            - scalarise(): predict() - Lipchitz-continuity-based interpolation
            - learnt_weight(): fit() - Lipschitz constant estimation from non–dominated PF
    """
    def __init__(self,
        type: str = "global_mon", mon: np.array = None, num_k: int = 1,
        a = None, b = None, w = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.type = type
        self.mon = np.ones(self.problem.n_obj) if mon is None else mon
        if len(self.mon) != self.problem.n_obj:
            raise ValueError("mon size must be equal to number of objectives")
        self.num_k = num_k
        self.a = a
        self.b = b
        self.knn_w = w          # knn weights for the interpolant - not BaseModel's weight vector
        self.slip = None


    def scalarise(self, F, w):
        # The `w` for scalarisation is the LipConst, which is inhenrently
        # stored in `self.slip`. Step 0 runs before the first fit, so fall back to the weighted sum.
        if self.slip is None:
            return np.dot(F, w)
        # return -np.asarray(self.slip.predict(F), dtype = float).reshape(-1)[0]
        return -np.asarray(self.slip.predict(self._utility(F)), dtype = float).reshape(-1)[0]


    def _state(self):
        # the constant in w_hist cannot rebuild the interpolant - keep the fitted object itself,
        # which learn_weight() replaces rather than mutates
        state = super()._state()
        state["slip"] = self.slip
        return state


    def _set_state(self, state):
        super()._set_state(state)
        self.slip = state["slip"]


    def learn_weight(self):
        """
            Return the Lipchitz constant estimated from non-dominated PF and 1
        """
        if self.PF_fit.shape[0] <= 5:
            w, _ = nnls(self._utility(self.PF_fit), self.y)    # this solver gives solution s.t. w >= 0
            n = np.linalg.norm(w)
            return w / n if n > 0 else np.ones(self.PF_dim) / self.PF_dim

        def worst_point():
            # worst point of all current non-dominated solutions
            # we shall refer to as reference nadir point
            return np.max(self.PF, axis = 0)

        # We must add the nadir point and 0 to the training data for SLip
        # Otherwise the data is subject to a flat function -> yield nothing
        X = np.concatenate([self._utility(self.PF_fit), self._utility(worst_point())[None, :]])   # (K + 1, n_obj)
        y = np.concatenate([self.y, [0.0]])                     # (K + 1,)
        self.slip = SLipInterpolant(
            X, y, self.type, self.mon, self.num_k, self.a, self.b, self.knn_w
        )
        self.slip.fit()

        # BaseModel keeps one weight row per evaluation, so hand the constant back as a vector
        return np.full(self.PF_dim, float(self.slip.LipsConst))
