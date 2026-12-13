import math, torch
import numpy as np
from math import comb

from scipy.optimize import nnls

from itertools import combinations
import time
from itertools import product

def proj_simplex(v, simplex=True):
    """Euclidean projection onto {w >= 0, sum w = 1} (simplex=True)
    or onto {w >= 0} (simplex=False)."""
    if not simplex:
        return v.clamp_min(0)

    u, _ = torch.sort(v, descending=True)
    css = u.cumsum(0) - 1
    ar = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
    rho = (u - css / ar > 0).sum()                      # 0-dim tensor, no host sync
    theta = css.gather(0, (rho - 1).view(1)) / rho.to(v.dtype)
    return (v - theta).clamp_min(0)


def proj_simplex_std(v):                                     # exact Euclidean projection
    u, _ = torch.sort(v, descending=True)
    css = u.cumsum(0) - 1
    ar = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
    rho = int((u - css / ar > 0).sum())
    return (v - css[rho - 1] / rho).clamp_min(0)

def spectral_norm(matvec, rmatvec, p, iters=30, device=None):
    v = torch.randn(p, device=device); v /= v.norm()
    for _ in range(iters):
        v = rmatvec(matvec(v)); n = v.norm(); v /= n
    return 1.05 * n.sqrt()                               # slight safety margin, power iteration underestimates

#FISTA
def simplex_ls(matvec, rmatvec, y, p, iters=3000, tol=1e-8, check_every=100, simplex=True):
    L = spectral_norm(matvec, rmatvec, p, device=y.device) ** 2
    w = torch.full((p,), 1.0 / p, device=y.device, dtype=y.dtype); z= w.clone()
    t = torch.ones((), device=y.device, dtype=y.dtype)     # not 1.0
    for k in range(iters):
        g = rmatvec(matvec(z) - y)
        w_new = proj_simplex(z - g / L, simplex=simplex)

        restart = torch.dot(z - w_new, w_new - w) > 0         # stays a tensor

        t_new = 0.5 * (1 + torch.sqrt(1 + 4 * t * t))
        z_mom = w_new + ((t - 1) / t_new) * (w_new - w)
        z = torch.where(restart, w_new, z_mom)
        t = torch.where(restart, torch.ones_like(t), t_new)    # adaptive restart (O'Donoghue and Candès)
        if (k + 1) % check_every == 0:                        # the only sync
            if (w_new - w).norm() < tol * w.norm().clamp_min(1e-12):
                w = w_new
                break
        w = w_new
    return w

def nnls_simplex(A, b, big=1e4, iters=1000):   # big=0 means so sum=1
    if big == 0: # no simplex constraint
        x, _ = nnls(A, b, maxiter=iters)
        return x
    s = big * np.abs(A).max()                        # scale the penalty relative to the data
    A_aug = np.vstack([A, s * np.ones((1, A.shape[1]))])
    b_aug = np.concatenate([b, [s]])
    x, _ = nnls(A_aug, b_aug, maxiter=iters)
    return x / x.sum()    

def nnls_fista(matvec, rmatvec, y, p, iters=2000, tol=1e-6, check_every=50):  #no simplex constraint
    L = spectral_norm(matvec, rmatvec, p, device=y.device) ** 2
    w = torch.zeros(p, device=y.device, dtype=y.dtype); z = w.clone()
    t = torch.ones((), device=y.device, dtype=y.dtype)
    for k in range(iters):
        w_new = (z - rmatvec(matvec(z) - y) / L).clamp(min=0)
        restart = torch.dot(z - w_new, w_new - w) > 0
        t_new = 0.5 * (1 + torch.sqrt(1 + 4 * t * t))
        z = torch.where(restart, w_new, w_new + ((t - 1) / t_new) * (w_new - w))
        t = torch.where(restart, torch.ones_like(t), t_new)
        if (k + 1) % check_every == 0 and (w_new - w).norm() < tol * w.norm().clamp_min(1e-12):
            w = w_new; break
        w = w_new
    return w

def nnls_via_gram(Phi, y, big=1e3, rtol=1e-6):  # big=0 means so sum=1
    p = Phi.shape[1]
    G = (Phi.T @ Phi).cpu().double().numpy()
    c = (Phi.T @ y).cpu().double().numpy()
    G = 0.5 * (G + G.T)                                  # enforce symmetry

    lam, Q = np.linalg.eigh(G)
    keep = lam > rtol * lam.max()                        # drop null / noise directions
    sq = np.sqrt(lam[keep])
    R = sq[:, None] * Q[:, keep].T                       # (r, p), with R^T R ≈ G on the kept subspace
    b = (Q[:, keep].T @ c) / sq                          # so ||R x - b||^2 = x'Gx - 2c'x + const

    if big == 0:
        x, _ = nnls(R, b)
        return x

    s = big * sq.max()                                   # scale the sum-to-one row to the data
    R = np.vstack([R, s * np.ones((1, p))])
    b = np.append(b, s)

    x, _ = nnls(R, b)
    return x / x.sum()


def _norm(logv):
    return logv - torch.logsumexp(logv, dim=0)


def entropic_md_gpu(X, y, iters=2000, device="cuda"):
    X, y = X.to(device), y.to(device)
    n, m = X.shape
    v = torch.randn(m, device=device); v /= v.norm()
    for _ in range(30):
        v = X.T @ (X @ v); v /= v.norm()
    eta = 1.0 / (2 * (X @ v).norm()**2) *100 # can make is several times larger

    logw = torch.full((m,), -math.log(m), device=device)
    for t in range(iters):
        w = torch.exp(logw)
        g = X.T @ (X @ w - y)
        g = g - g.mean()  #can drop
        logw = logw - eta*g
        logw = logw - torch.logsumexp(logw, dim=0)   # handles max-shift internally
    return torch.exp(logw)


# --- usage
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda") #ROCm as well
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def synchronize(device):
    if device=='cpu':
        return
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def spectral_normPD(matvec, rmatvec, p, device, dtype=torch.float32, iters=30):
    v = torch.randn(p, device=device, dtype=dtype)
    v /= v.norm()
    for _ in range(iters):
        v = rmatvec(matvec(v))
        v /= v.norm()
    return 1.05 * matvec(v).norm()            # margin: power iteration underestimates

def proj_simplexPD(v):
    u, _ = torch.sort(v, descending=True)
    css = u.cumsum(0) - 1
    k = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
    rho = (u - css / k > 0).sum() - 1                       # 0-dim tensor, no sync
    theta = css.gather(0, rho.view(1)) / (rho + 1).to(v.dtype)
    return (v - theta).clamp(min=0)



class Fit2add:
    def __init__(self):
        self.K = 0
        self.dim=0 #n^2
        self.n=0

    def Fit(self, X,y,  tol=1e-5, device='cpu', method='LS', algo='NNLS', iters=1000, enforceone=True):

        self.device=device
        self.iters=iters
        self.K, self.n = X.shape
        if self.n < 3:
            raise ValueError("need n >= 3 criteria")
        idx_i, idx_j=self.make_pair_indices(self.n)
        self.idx_i = idx_i.to(device)
        self.idx_j = idx_j.to(device)

        dt = torch.float32
        X = torch.as_tensor(X, dtype=dt, device=device)
        y = torch.as_tensor(y, dtype=dt, device=device)
        #self.Phi=self.make_design_matrix( X )
        self.Phi=self.build_design( X , self.idx_i, self.idx_j)
        self.dim = self.Phi.shape[1]
        self.y=y


        match method:
            case 'LS':
                M=self.FitLS(self.Phi, self.y, algo, tol, enforceone=enforceone) 
            case _:
                raise ValueError(f"unknown method {method!r}") 
        self.coef_ = M             
        self.coef_ = torch.as_tensor(M, dtype=self.y.dtype, device=self.device)
        M=self.transform_to_m(M)   
        return M

    def transform_to_m(self, theta): #alternative to 2add
        """theta = [M_i (n) | M_pair (P) | Mtilde_pair (P)] -> (n + P,) vector [m_i | m_ij]."""
        n, P = self.n, self.idx_i.numel()
        theta=torch.as_tensor(theta, dtype=self.y.dtype, device=self.device)  
        Ms, Mp, Mt = theta[:n], theta[n:n + P], theta[n + P:n + 2 * P]
        m_single = Ms.clone()
        m_single.index_add_(0, self.idx_i, Mt)     # each Mtilde_p adds to both of its elements
        m_single.index_add_(0, self.idx_j, Mt)
        m_pair = Mp - Mt
        return torch.cat([m_single, m_pair])

    def predict(self, X): #alternative to 2add
        #Phi = self.make_design_matrix(torch.as_tensor(X, dtype=self.y.dtype, device=self.device))
        Phi = self.build_design(torch.as_tensor(X, dtype=self.y.dtype, device=self.device), self.idx_i, self.idx_j)
        return Phi @ self.coef_

    def Choquet2add_batch(self, n, X, v):
        """
        X : (batch, n) tensor
        v : (n + C(n,2),) tensor
        returns: (batch,) tensor
        """
        singletons = X @ v[:n]                              # (batch,)
        mins       = torch.minimum(X[:, self.idx_i], X[:, self.idx_j])  # (batch, P)
        pairs      = mins @ v[n:]                           # (batch,)
        return singletons + pairs

    def Choquet2add(self,n,x,v):
        #singleton = v[:n] @ x
        #mins      = torch.minimum(x[self.idx_i], x[self.idx_j])
        #pairs     = v[n:] @ mins
        #return singleton + pairs
        x = np.asarray(x, dtype=float)
        v = np.asarray(v, dtype=float)
            
            # Singleton part
        t = np.dot(v[:n], x)
            
            # Pair part: build index arrays for i < j
        #    i_idx, j_idx = np.triu_indices(n, k=1)
        pair_values = np.minimum(x[self.i_idx], x[self.j_idx])
        pair_mobius = v[n:]
            
        t += np.dot(pair_values, pair_mobius)
        return t

    def make_pair_indices(self,n):
        pairs = list(combinations(range(n), 2))
        idx_i = torch.tensor([i for i,j in pairs], dtype=torch.long)
        idx_j = torch.tensor([j for i,j in pairs], dtype=torch.long)
        return idx_i, idx_j        

    def make_design_matrix(self, Z, chunk=None): #may be better build_design, as it uses min max
        """
        Z: (K, n) data, n >= 3.
        Returns Phi: (K, n + 2P), P = n(n-1)/2, columns ordered
        [ x_i (n) | min(x_i, x_j) (P) | max_{l not in {i,j}} x_l (P) ]
        with pairs in torch.triu_indices order (i < j).
        """
        K, n = Z.shape
        assert n >= 3, "complement of a pair must be non-empty"

        if chunk is not None and K > chunk:
            return torch.cat([make_design_matrix(Z[s:s + chunk]) for s in range(0, K, chunk)], dim=0)
        i = self.idx_i.to(Z.device)          # no-op if already on the right device
        j = self.idx_j.to(Z.device)
        #i, j = torch.triu_indices(n, n, offset=1, device=Z.device)     # (P,), (P,)

        # pair minima
        mins = torch.minimum(Z[:, i], Z[:, j])                         # (K, P)

        # complement maxima via top-3
        v, idx = Z.topk(3, dim=1)                                      # (K, 3) each
        ex0 = (idx[:, 0:1] == i) | (idx[:, 0:1] == j)                  # (K, P)
        ex1 = (idx[:, 1:2] == i) | (idx[:, 1:2] == j)
        maxs = torch.where(~ex0, v[:, 0:1],
            torch.where(~ex1, v[:, 1:2], v[:, 2:3]))                # (K, P)

        return torch.cat([Z, mins, maxs], dim=1)


    def build_design(self,Z, idx_i, idx_j, chunk=None):
        """Columns: [ x_i (n) | min(x_i,x_j) (P) | max(x_i,x_j) (P) ]  ->  (K, n + 2P)"""
        K, n = Z.shape
        if chunk is not None and K > chunk:
            return torch.cat([build_design(Z[s:s + chunk], idx_i, idx_j)
                            for s in range(0, K, chunk)], dim=0)
        i, j = idx_i.to(Z.device), idx_j.to(Z.device)
        a, b = Z[:, i], Z[:, j]
        return torch.cat([Z, torch.minimum(a, b), torch.maximum(a, b)], dim=1)


    def _np(self, T):
        return T.detach().cpu().numpy().astype(np.float64)

    def _t(self, a, like):
        return torch.as_tensor(np.asarray(a), dtype=like.dtype, device=like.device)



    def FitLS(self, X,y,  algo, tol, enforceone=True):
        big=1e4 if enforceone else 0
        match algo:
            case 'ED': # always enforces one, slower
                M=entropic_md_gpu(X,y,iters=self.iters, device=self.device)
                   # M=entropic_md(X,y,iters=self.iters)
            case 'PROJ':
                matvec  = lambda v: X @ v
                rmatvec = lambda u: X.T @ u
                M = simplex_ls(matvec, rmatvec, y, p=X.shape[1], iters=self.iters, tol=tol, simplex=enforceone)
            case 'NNLS':    # recommmended
                M = self._t(nnls_simplex(self._np(X), self._np(y), iters=self.iters, big=big   ),   X)
            case 'FISTA': # never enforces one, GPU version of NNLS
                matvec  = lambda v: X @ v
                rmatvec = lambda u: X.T @ u
                M= nnls_fista(matvec, rmatvec, y, p=X.shape[1],iters=self.iters, tol=tol)
            case 'GRAM':    # recommmended, for >500K samples
                M=nnls_via_gram(X,y, big=big)
            case _:
                raise ValueError(f"unknown algorithm {algo!r}")
        return M



import pyfmtools as fm
# ===================== example of usage ==========================
if __name__ == "__main__":
    # sample usage code

    torch.manual_seed(0)
    device = get_device()
    #device='cpu'   # force cpu
 
    n, d = 50_000, 6
    X = torch.rand(n, d, device=device, dtype=torch.float32)
    chfit = Fit2add()
    #env=fm.fm_init(4) #no need

    #generate one 2-additive measure
    _,arr,leng=fm.generate_fm_2additive(1,d)

    print(arr)
    varr=chfit._t(arr, X)

    #just for choquet2add
    idx_i, idx_j=chfit.make_pair_indices(d)
    chfit.idx_i = idx_i.to(device)
    chfit.idx_j = idx_j.to(device)

# training data
    y=chfit.Choquet2add_batch( d, X, varr)
    y += 0.05 * torch.randn(n, device=device, dtype=torch.float32)

 #   print(y)
    methods = ['LS']
    algos   = ['ED', 'EDEARLY', 'PROJ', 'NNLS', 'PDHG', 'REHLINE','FISTA','GRAM']
    # which algorithms your Fit* methods actually implement

    valid={'LS':   {'ED','PROJ', 'NNLS', 'FISTA','GRAM'}, 'LAD':{},'CHEB':{}}
    options = [(m, a) for m, a in product(methods, algos) if a in valid[m]]
    print(len(options), options)


    synchronize(device)

    def losses(Phi, y, w):
        r = chfit.predict(X) - y
        mse=(r @ r).item() / r.numel()
        return dict(mse=mse,rmse=mse**0.5,
                mae=r.abs().mean().item(),
                cheb=r.abs().max().item())
        #return dict(ls=0.5 * (r @ r).item(), lad=r.abs().sum().item(), cheb=r.abs().max().item())
    def losses1(Phi, y, w):
        r=chfit.Choquet2add_batch( d, X, w) -y
        return dict(mse1=(r @ r).item() / r.numel(),
                mae1=r.abs().mean().item(),
                cheb1=r.abs().max().item())

#usage
    w = chfit.Fit(X, y, tol=1e-5, device=device,  algo='NNLS', iters=5000, enforceone=False)
    print(w)  

    results=[]
    for method, algo in options:
     #   try:
        synchronize(device); t0 = time.perf_counter()
        w = chfit.Fit(X, y, tol=1e-5, device=device, method=method, algo=algo, iters=5000, enforceone=False)
        synchronize(device); dt = time.perf_counter() - t0
        results.append(dict(method=method, algo=algo, time=dt,
                        sum=w.sum().item(), minw=w.min().item(),
                        **losses(chfit.coef_, y, w)))  #,**losses1(chfit.coef_, y, w)

     #   except Exception as e:                      # keep going if one combination breaks
      #      results.append(dict(method=method, algo=algo, error=repr(e)))
    import pandas as pd
    df = pd.DataFrame(results)
    pd.set_option("display.float_format", "{:.4g}".format)
    print(df.sort_values(["method", "time"]).to_string(index=False))
   

