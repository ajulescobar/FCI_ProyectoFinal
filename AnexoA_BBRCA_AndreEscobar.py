# -*- coding: utf-8 -*-
"""
BB y BB-RCA: motor, experimentos, tablas y figuras en un solo archivo.

  python bbrca.py test              pruebas del motor
  python bbrca.py run [E1 E2a ...]  experimentos (sin argumentos: todos); guarda ../out/*.npz
  python bbrca.py report            tablas (../latex/tabs3), figuras (../latex/figs3) y cifras (../out/*.json)
  python bbrca.py all               test + run + report

Evolucion diferencial rand/1/bin sobre una poblacion en red, vectorizada sobre R corridas independientes.
Semilla base 2602755; cada celda (experimento, funcion, algoritmo) usa SeedSequence([2602755, id]).
"""
import os, sys, json, time, itertools
from dataclasses import dataclass, replace
from multiprocessing import Pool
import numpy as np, networkx as nx, matplotlib
matplotlib.use('Agg')
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

BASE_SEED, FL = 2602755, 1e-12            # FL: piso de error (minimo medible)
HERE = os.path.dirname(os.path.abspath(__file__))
O, FIG, TAB = (os.path.join(HERE, '..', p) for p in ('out', 'latex/figs3', 'latex/tabs3'))

# ======================================================================================
# 1. Funciones de prueba (vectorizadas sobre el ultimo eje)
# ======================================================================================
def f_sphere(X): return (X**2).sum(-1)
def f_ackley(X): return -20*np.exp(-0.2*np.sqrt((X**2).mean(-1))) - np.exp(np.cos(2*np.pi*X).mean(-1)) + 20 + np.e
def f_rastrigin(X): return 10*X.shape[-1] + (X**2 - 10*np.cos(2*np.pi*X)).sum(-1)
def f_rosenbrock(X): return (100*(X[..., 1:] - X[..., :-1]**2)**2 + (1 - X[..., :-1])**2).sum(-1)
def f_griewank(X): return 1 + (X**2).sum(-1)/4000 - np.cos(X/np.sqrt(np.arange(1, X.shape[-1]+1))).prod(-1)
def f_schwefel(X): return 418.982887272433*X.shape[-1] - (X*np.sin(np.sqrt(np.abs(X)))).sum(-1)
def f_beale(X):
    x, y = X[..., 0], X[..., 1]
    return (1.5 - x + x*y)**2 + (2.25 - x + x*y**2)**2 + (2.625 - x + x*y**3)**2
def f_camel3(X):                                   # Ec. (3) del articulo base
    x, y = X[..., 0], X[..., 1]
    return 2*x**2 - 1.05*x**4 + x**6/6 + x*y + y**2
def f_camel6(X):
    x, y = X[..., 0], X[..., 1]
    return (4 - 2.1*x**2 + x**4/3)*x**2 + x*y + (-4 + 4*y**2)*y**2

LIM = {'Sphere': (f_sphere, -100, 100), 'Rosenbrock': (f_rosenbrock, -30, 30), 'Griewank': (f_griewank, -600, 600),
       'Ackley': (f_ackley, -32, 32), 'Rastrigin': (f_rastrigin, -5.12, 5.12), 'Schwefel': (f_schwefel, -500, 500)}
LIM2D = {'Ackley2D': (f_ackley, -32, 32), 'Beale': (f_beale, -4.5, 4.5), 'Camel3': (f_camel3, -5, 5), 'Sphere2D': (f_sphere, -10, 10)}

@dataclass
class Problem:
    name: str; f: callable; dim: int; lo: np.ndarray; hi: np.ndarray; fstar: float
    shift: np.ndarray = None; rot: np.ndarray = None
    def __call__(self, X):
        if self.shift is not None: X = X - self.shift
        if self.rot is not None: X = X @ self.rot.T
        return self.f(X)

def make_problem(name, dim=10):
    """Sufijo '-R': funcion desplazada y rotada (no separable), con rotacion fija por dimension."""
    if name == 'Camel6': return Problem(name, f_camel6, 2, np.array([-3., -2.]), np.array([3., 2.]), -1.031628453489877)
    if name in LIM2D:
        f, a, b = LIM2D[name]; return Problem(name, f, 2, np.full(2, float(a)), np.full(2, float(b)), 0.0)
    rot = name.endswith('-R'); f, a, b = LIM[name[:-2] if rot else name]
    lo, hi = np.full(dim, float(a)), np.full(dim, float(b))
    if not rot: return Problem(name, f, dim, lo, hi, 0.0)
    g = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 777, dim]))
    Q, Rr = np.linalg.qr(g.standard_normal((dim, dim)))
    return Problem(name, f, dim, lo, hi, 0.0, shift=g.uniform(-0.4, 0.4, dim)*(b - a)/2, rot=Q*np.sign(np.diag(Rr)))

# ======================================================================================
# 2. Redes: Barabasi-Albert, Watts-Strogatz, Erdos-Renyi, regular y completa
# ======================================================================================
def ba_graph(N, m, rng):
    """Nucleo completo de m+1 nodos; cada nodo nuevo une m aristas con probabilidad proporcional al grado."""
    A = np.zeros((N, N), bool); m0 = m + 1
    A[:m0, :m0] = True; np.fill_diagonal(A, False)
    deg = A.sum(1).astype(float)
    for v in range(m0, N):
        t = rng.choice(v, size=m, replace=False, p=deg[:v]/deg[:v].sum())
        A[v, t] = A[t, v] = True; deg[v] = m; deg[t] += 1
    return A

def edges_of(A):
    i, j = np.triu_indices(A.shape[0], 1); k = A[i, j]
    return np.stack([i[k], j[k]], 1)

def er_graph(N, M, rng):
    while True:
        A = np.zeros((N, N), bool); c = 0
        while c < M:
            a, b = rng.integers(0, N, 2)
            if a != b and not A[a, b]: A[a, b] = A[b, a] = True; c += 1
        if A.sum(1).min() >= 1: return A

def ring_graph(N, k):
    A = np.zeros((N, N), bool)
    for i in range(N):
        for s in range(1, k//2 + 1): A[i, (i+s) % N] = A[(i+s) % N, i] = True
    return A

def swap_rewire_one(A, E, rng, attempts=100):
    """Intercambio de aristas (a-b, c-d) -> (a-c, b-d): conserva el grado de cada nodo."""
    for _ in range(attempts):
        e1, e2 = rng.integers(0, len(E), 2)
        if e1 == e2: continue
        a, b = E[e1]; c, d = E[e2]
        if rng.random() < 0.5: c, d = d, c
        if len({a, b, c, d}) < 4 or A[a, c] or A[b, d]: continue
        A[a, b] = A[b, a] = A[c, d] = A[d, c] = False
        A[a, c] = A[c, a] = A[b, d] = A[d, b] = True
        E[e1] = (a, c); E[e2] = (b, d)
        return True
    return False

def build_graphs(kind, R, N, m, rng):
    As, Es = [], []
    for _ in range(R):
        if kind == 'ba': A = ba_graph(N, m, rng)
        elif kind == 'sw':                                    # Watts-Strogatz k=4, beta=0.1 (el articulo no lo reporta)
            A = ring_graph(N, 4); E = edges_of(A)
            for e in range(len(E)):
                if rng.random() < 0.1:
                    a, b = E[e]
                    while True:
                        c = rng.integers(0, N)
                        if c != a and not A[a, c]: break
                    A[a, b] = A[b, a] = False; A[a, c] = A[c, a] = True
        elif kind == 'er': A = er_graph(N, (m+1)*m//2 + (N-m-1)*m, rng)
        elif kind == 'reg':                                   # regular: anillo + intercambios que conservan el grado
            A = ring_graph(N, 2*m); E = edges_of(A)
            for _ in range(10*len(E)): swap_rewire_one(A, E, rng)
        elif kind == 'complete': A = ~np.eye(N, dtype=bool)
        else: raise ValueError(kind)
        As.append(A); Es.append(edges_of(A))
    return np.stack(As), np.stack(Es)

# ======================================================================================
# 3. Variantes: R (ranking), C (acoplamiento aptitud-grado), A (adaptacion tipo JADE)
# ======================================================================================
@dataclass(frozen=True)
class Cfg:
    name: str
    graph: str = 'ba'            # ba | sw | er | reg | complete
    m: int = 2
    select: str = 'uniform'      # uniform | roulette (BB original) | rank (R)
    couple: bool = False         # C: el k-esimo mejor individuo ocupa el k-esimo nodo de mayor grado
    adapt: bool = False          # A: F ~ Cauchy(muF, .1), CR ~ N(muCR, .1) con actualizacion de JADE
    rewire: bool = True          # recableado por intercambio de aristas
    F: float = 0.5
    CR: float = 0.9
    pm: float = 0.0              # mutacion uniforme del hijo (articulo base)
    op: str = 'de'               # 'de' = rand/1/bin ; 'pair' = cruce por pares (A+B)/2 del articulo base
    jade: bool = False           # JADE completo (current-to-pbest/1 + archivo), solo como referencia
    p: float = 0.05
    c: float = 0.1

def fx(r=0, c=0, a=0):
    """Variante del diseno factorial 2^3 sobre la red BA."""
    return Cfg('BB' + ''.join('+' + k for k, v in zip('RCA', (r, c, a)) if v), select='rank' if r else 'roulette',
               couple=bool(c), adapt=bool(a))

CF = {'DE': Cfg('DE', graph='complete', rewire=False), 'SW': Cfg('SW', graph='sw'), 'SW-Best': Cfg('SW-Best', graph='sw', select='roulette'),
      'SF': Cfg('SF'), 'BB': fx(), 'BB-R': fx(1), 'BB-RC': fx(1, 1), 'BB-RCA': fx(1, 1, 1),
      'JADE': Cfg('JADE', graph='complete', rewire=False, jade=True, adapt=True),
      'R-pan': Cfg('R-pan', graph='complete', select='rank', rewire=False),                    # controles sin red
      'RA-pan': Cfg('RA-pan', graph='complete', select='rank', adapt=True, rewire=False),
      'RCA-ER': replace(fx(1, 1, 1), graph='er'), 'RCA-Reg': replace(fx(1, 1, 1), graph='reg')}
FXV = {'BB+C': fx(0, 1), 'BB+A': fx(0, 0, 1), 'BB+R+A': fx(1, 0, 1), 'BB+C+A': fx(0, 1, 1)}   # variantes que completan el factorial

# ======================================================================================
# 4. Nucleo de la evolucion diferencial
# ======================================================================================
def _pick_weighted(W, rng):
    """Una muestra por fila con probabilidad proporcional a W (R,N,N); filas sin peso: uniforme sobre los demas."""
    R, N, _ = W.shape
    empty = W.sum(2) <= 0
    if empty.any(): W = np.where(empty[..., None], (~np.eye(N, dtype=bool))[None].astype(float), W)
    cs = np.cumsum(W, 2)
    thr = (1.0 - rng.random((R, N))) * cs[..., -1]
    return np.minimum((cs < thr[..., None]).sum(-1), N-1)

def _two_distinct(base, rng, N):
    """r2, r3 uniformes en la poblacion, distintos entre si, de i y de la base."""
    S = rng.random((base.shape[0], N, N)); ii = np.arange(N)
    S[:, ii, ii] = -1.0
    np.put_along_axis(S, base[..., None], -1.0, axis=2)
    top = np.argpartition(-S, 1, axis=2)[..., :2]
    return top[..., 0], top[..., 1]

def _reflect(V, parent, lo, hi):
    V = np.where(V < lo, (lo + parent)/2, V)
    return np.where(V > hi, (hi + parent)/2, V)

def _cauchy_pos(mu, scale, shape, rng):
    F = mu + scale*np.tan(np.pi*(rng.random(shape) - 0.5))
    while (bad := F <= 0).any(): F = np.where(bad, mu + scale*np.tan(np.pi*(rng.random(shape) - 0.5)), F)
    return np.minimum(F, 1.0)

def _jade_update(muF, muCR, Fv, CRv, succ, c):
    ns = succ.sum(1); has = ns > 0
    sF = (Fv*succ).sum(1)
    leh = np.where(has, (Fv**2*succ).sum(1)/np.maximum(sF, 1e-300), muF)        # media de Lehmer
    ar = np.where(has, (CRv*succ).sum(1)/np.maximum(ns, 1), muCR)               # media aritmetica
    return np.where(has, (1-c)*muF + c*leh, muF), np.where(has, (1-c)*muCR + c*ar, muCR)

def _params(cfg, muF, muCR, R, N, rng):
    if cfg.adapt: return _cauchy_pos(muF[:, None], 0.1, (R, N), rng), np.clip(muCR[:, None] + 0.1*rng.standard_normal((R, N)), 0, 1)
    return np.full((R, N), cfg.F), np.full((R, N), cfg.CR)

def _binomial(X, V, CRv, rng):
    R, N, D = X.shape
    cross = rng.random((R, N, D)) <= CRv[..., None]
    np.put_along_axis(cross, rng.integers(0, D, (R, N))[..., None], True, axis=2)      # al menos una coordenada del mutante
    return np.where(cross, V, X)

def run(prob, cfg, R, T, N=50, seed=0, diag=False):
    """R corridas independientes de T generaciones. Devuelve el error del mejor por generacion (R, T+1)."""
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed]))
    D, lo, hi = prob.dim, prob.lo, prob.hi
    X = lo + (hi - lo)*rng.random((R, N, D)); fx_ = prob(X)
    best = np.empty((R, T+1)); best[:, 0] = fx_.min(1) - prob.fstar
    out = {'best': best}
    if cfg.jade: return _run_jade(prob, cfg, R, T, N, rng, X, fx_, out, diag)
    if cfg.graph != 'complete': A, E = build_graphs(cfg.graph, R, N, cfg.m, rng)
    else: A = np.broadcast_to(~np.eye(N, dtype=bool), (R, N, N)).copy(); E = None
    deg = A.sum(2)
    hub_order = np.argsort(-(deg + 1e-3*rng.random((R, N))), axis=1)                    # nodos de mayor a menor grado
    muF = np.full(R, 0.5); muCR = np.full(R, 0.5); rr = np.arange(R)[:, None]
    if diag: out.update({k: np.zeros((T, R)) for k in ('muF', 'muCR', 'adv', 'rho', 'div', 'pbest_nb', 'elite')})
    for t in range(T):
        if cfg.couple:                                                                  # C: reasignacion individuo -> nodo
            order = np.argsort(fx_, axis=1); Xn = np.empty_like(X); fn = np.empty_like(fx_)
            Xn[rr, hub_order] = X[rr, order]; fn[rr, hub_order] = fx_[rr, order]
            X, fx_ = Xn, fn
        ranks = np.argsort(np.argsort(fx_, 1), 1)                                        # vector base entre los vecinos
        if cfg.select == 'uniform': W = A.astype(float)
        elif cfg.select == 'roulette': W = A*(1.0/(1.0 + fx_ - prob.fstar))[:, None, :]
        else:                                                                           # R: peso 1/posicion en la vecindad
            P = (ranks[:, None, :] < ranks[:, :, None]).astype(np.float32)
            W = A/(np.matmul(A.astype(np.float32), P.transpose(0, 2, 1)) + 1.0)
        base = _pick_weighted(W, rng)
        if diag:
            Wn = W/np.maximum(W.sum(2, keepdims=True), 1e-300)
            bi = np.where(A, fx_[:, None, :], np.inf).argmin(2)
            pb = np.take_along_axis(Wn, bi[..., None], 2)[..., 0]
            out['adv'][t] = (pb*deg).mean(1)                                            # 1 = sin presion selectiva
            out['pbest_nb'][t] = pb.mean(1)
            dr = np.argsort(np.argsort(-deg + 1e-3*np.arange(N)[None], 1), 1).astype(float); fr = ranks.astype(float)
            out['rho'][t] = [np.corrcoef(dr[r], fr[r])[0, 1] for r in range(R)]
            out['div'][t] = X.std(1).mean(1)
            out['elite'][t] = (np.take_along_axis(ranks, base, 1) < max(1, N//10)).mean(1)   # exposicion a la elite
            out['muF'][t] = muF; out['muCR'][t] = muCR
        xb = np.take_along_axis(X, base[..., None], 1)
        if cfg.op == 'pair':                                                            # lectura del articulo base
            U = 0.5*(X + xb)
            U = np.where((rng.random((R, N)) < cfg.pm)[..., None], lo + (hi - lo)*rng.random((R, N, D)), U)
            fu = prob(U); better = fu < fx_; succ = better
        else:
            r2, r3 = _two_distinct(base, rng, N)
            Fv, CRv = _params(cfg, muF, muCR, R, N, rng)
            V = _reflect(xb + Fv[..., None]*(np.take_along_axis(X, r2[..., None], 1) - np.take_along_axis(X, r3[..., None], 1)), X, lo, hi)
            U = _binomial(X, V, CRv, rng)
            if cfg.pm > 0: U = np.where((rng.random((R, N)) < cfg.pm)[..., None], lo + (hi - lo)*rng.random((R, N, D)), U)
            fu = prob(U); better = fu <= fx_; succ = fu < fx_
        X = np.where(better[..., None], U, X); fx_ = np.where(better, fu, fx_)
        if cfg.op == 'de' and cfg.adapt: muF, muCR = _jade_update(muF, muCR, Fv, CRv, succ, cfg.c)
        if cfg.rewire and E is not None:
            for r in range(R): swap_rewire_one(A[r], E[r], rng)
        best[:, t+1] = fx_.min(1) - prob.fstar
    out['X'] = X; out['f'] = fx_
    return out

def _run_jade(prob, cfg, R, T, N, rng, X, fx_, out, diag):
    """JADE (Zhang y Sanderson, 2009): current-to-pbest/1/bin con archivo externo. Solo como referencia."""
    D, lo, hi = prob.dim, prob.lo, prob.hi
    muF = np.full(R, 0.5); muCR = np.full(R, 0.5)
    arch = np.zeros((R, N, D)); na = np.zeros(R, int); ii = np.arange(N); kp = max(2, int(np.ceil(cfg.p*N)))
    best = out['best']
    if diag: out.update(muF=np.zeros((T, R)), muCR=np.zeros((T, R)))
    for t in range(T):
        if diag: out['muF'][t] = muF; out['muCR'][t] = muCR
        Fv, CRv = _params(cfg, muF, muCR, R, N, rng)
        pb = np.take_along_axis(np.argsort(fx_, 1), rng.integers(0, kp, (R, N)), 1)
        S = rng.random((R, N, N)); S[:, ii, ii] = -1; r1 = S.argmax(2)
        pool = np.concatenate([X, arch], 1)                                              # poblacion U archivo
        valid = np.concatenate([np.ones((R, N), bool), np.arange(N)[None] < na[:, None]], 1)
        S2 = rng.random((R, N, 2*N)); S2[:, ii, ii] = -1
        np.put_along_axis(S2, r1[..., None], -1.0, axis=2)
        r2 = np.where(valid[:, None, :], S2, -1.0).argmax(2)
        g = lambda M, k: np.take_along_axis(M, k[..., None], 1)
        V = _reflect(X + Fv[..., None]*(g(X, pb) - X) + Fv[..., None]*(g(X, r1) - g(pool, r2)), X, lo, hi)
        Uv = _binomial(X, V, CRv, rng); fu = prob(Uv)
        better = fu <= fx_; succ = fu < fx_
        slot = na[:, None] + np.cumsum(succ, 1) - 1                                     # archivo: entran los padres reemplazados
        slot = np.where(slot < N, slot, rng.integers(0, N, (R, N)))
        for r in range(R):
            s = np.where(succ[r])[0]
            if len(s): arch[r, slot[r, s]] = X[r, s]
        na = np.minimum(N, na + succ.sum(1))
        X = np.where(better[..., None], Uv, X); fx_ = np.where(better, fu, fx_)
        muF, muCR = _jade_update(muF, muCR, Fv, CRv, succ, cfg.c)
        best[:, t+1] = fx_.min(1) - prob.fstar
    out['X'] = X; out['f'] = fx_
    return out

# ======================================================================================
# 5. Experimentos (cada celda = experimento x funcion x algoritmo; semilla = base + indices)
# ======================================================================================
ART = ['Ackley2D', 'Beale', 'Camel3', 'Sphere2D', 'Camel6']                       # funciones 2D del articulo base
S10 = ['Sphere', 'Rosenbrock', 'Griewank', 'Ackley', 'Rastrigin', 'Schwefel', 'Rastrigin-R', 'Ackley-R']
FN = dict(zip(S10, S10[:6] + ['Rastrigin rotada', 'Ackley rotada']))             # nombres para tablas y figuras
CORE = ['DE', 'BB', 'BB-R', 'BB-RC', 'BB-RCA', 'JADE']

def grid(label, fns, algs, dim, R, T, N, seed, fs, diag=False):
    """algs: dict nombre -> Cfg. Semilla de la celda: seed + indice_funcion*fs + indice_algoritmo."""
    return [(label, fn, an, cfg, dim, R, T, N, seed + fi*fs + ai, diag)
            for fi, fn in enumerate(fns) for ai, (an, cfg) in enumerate(algs.items())]

def tasks(e):
    sub = lambda names: {a: CF[a] for a in names}
    if e == 'E1':      # replica del articulo base: 5 algoritmos x 5 funciones x 3 lecturas del operador, N=50, T=50, 1000 corridas
        modes = {'pair': dict(op='pair', pm=0.1), 'deStd': dict(op='de', F=0.5, CR=0.9, pm=0.1), 'deCal': dict(op='de', F=0.06, CR=0.05, pm=0.1)}
        return [t for mi, (mn, kw) in enumerate(modes.items())
                for t in grid('E1', ART, {f'{mn}_{a}': replace(CF[a], **kw) for a in ['DE', 'SW', 'SW-Best', 'SF', 'BB']}, 2, 1000, 50, 50, 10000 + mi*1000, 10)]
    if e == 'E2a': return grid(e, ART, sub(CORE + ['R-pan', 'RA-pan']), 2, 100, 50, 50, 20000, 10)
    if e == 'E2b': return grid(e, S10, sub(CORE + ['R-pan', 'RA-pan', 'RCA-ER', 'RCA-Reg']), 10, 51, 1000, 50, 30000, 20)
    if e == 'E3':      # 30 variables
        return grid(e, ['Sphere', 'Rosenbrock', 'Ackley', 'Rastrigin', 'Rastrigin-R', 'Ackley-R'], sub(['DE', 'BB', 'BB-RC', 'BB-RCA', 'JADE', 'RA-pan']), 30, 30, 1500, 100, 40000, 20)
    if e == 'E4':      # sensibilidad de BB-RCA a m, N y recableado
        v = [(f'm{m}', replace(CF['BB-RCA'], m=m), 50, i) for i, m in enumerate([1, 2, 3, 5, 10])] \
          + [(f'N{n}', CF['BB-RCA'], n, 10 + i) for i, n in enumerate([20, 50, 100, 200])] \
          + [('norewire', replace(CF['BB-RCA'], rewire=False), 50, 20)] + [(f'ref_{a}', CF[a], 50, 30 + i) for i, a in enumerate(['DE', 'BB', 'BB-RC', 'JADE'])]
        return [(e, fn, an, cfg, 10, 30, 1000, n, 50000 + fi*100 + off, False) for fi, fn in enumerate(['Rastrigin', 'Rastrigin-R', 'Ackley']) for an, cfg, n, off in v]
    if e == 'E5':      # diagnosticos de la dinamica interna (ventaja selectiva, CR aprendido, exposicion a la elite)
        return grid('E5', ['Sphere', 'Rastrigin', 'Rastrigin-R', 'Ackley'], sub(CORE), 10, 30, 500, 50, 60000, 10, True) \
             + grid('E5', ['Sphere', 'Ackley'], sub(['R-pan', 'RA-pan', 'RCA-ER', 'RCA-Reg']), 10, 30, 500, 50, 61000, 10, True) \
             + grid('E5', ['Sphere'], FXV, 10, 30, 500, 50, 61900, 10, True)
    if e == 'E6': return grid(e, S10, FXV, 10, 51, 1000, 50, 70000, 10)                  # completa el factorial 2^3
    if e == 'E8':      # diversidad de la poblacion
        algs = {'BB': CF['BB'], 'BB+R': CF['BB-R'], 'BB+R+C': CF['BB-RC'], 'BB-RCA': CF['BB-RCA'], 'BB+C': FXV['BB+C'], 'BB+A': FXV['BB+A'], 'BB+C+A': FXV['BB+C+A']}
        return grid(e, ['Rastrigin', 'Schwefel', 'Rosenbrock', 'Griewank'], algs, 10, 30, 1000, 50, 80000, 10, True)
    raise SystemExit(f'experimento desconocido: {e}')

def task(a):
    exp, fn, an, cfg, dim, R, T, N, seed, diag = a
    path = f'{O}/{exp}__{fn}__{an}.npz'
    if os.path.exists(path): return path
    t0 = time.time(); o = run(make_problem(fn, dim), cfg, R=R, T=T, N=N, seed=seed, diag=diag)
    np.savez_compressed(path, **{k: (v if k == 'best' else v.astype(np.float32)) for k, v in o.items() if k not in ('X', 'f')}, secs=time.time() - t0)
    return path

def run_all(names):
    os.makedirs(O, exist_ok=True)
    todo = [t for e in (names or ['E1', 'E2a', 'E2b', 'E3', 'E4', 'E5', 'E6', 'E8']) for t in tasks(e)]
    t0 = time.time()
    with Pool(2) as p:
        for i, path in enumerate(p.imap_unordered(task, todo)): print(f'[{i+1}/{len(todo)}] {os.path.basename(path)} ({time.time()-t0:.0f}s)', flush=True)

# ======================================================================================
# 6. Estadistica y utilidades de lectura
# ======================================================================================
def best(e, f, a): return np.load(f'{O}/{e}__{f}__{a}.npz')['best']
def final(e, f, a, t=None): return np.maximum(best(e, f, a)[:, -1 if t is None else t], FL)      # error en la generacion t
def succ(e, f, a): return 100*(best(e, f, a)[:, -1] <= 1e-8).mean()                              # % de corridas exitosas
def mw_less(x, y): return stats.mannwhitneyu(x, y, alternative='less').pvalue                    # H1: x < y
def mw_two(x, y): return stats.mannwhitneyu(x, y, alternative='two-sided').pvalue
def a12(x, y): return 1 - stats.mannwhitneyu(x, y, alternative='less').statistic/(len(x)*len(y))   # Vargha-Delaney; >0.5 favorece a x
def holm(ps):
    ps = np.asarray(ps); adj = np.empty(len(ps)); run_ = 0
    for k, i in enumerate(np.argsort(ps)): run_ = max(run_, (len(ps) - k)*ps[i]); adj[i] = min(1, run_)
    return adj

# ======================================================================================
# 7. Tablas (LaTeX)
# ======================================================================================
HL = r'\cellcolor{orange!22}'
def num(v, fine=False):
    if v <= 1.0000001e-12: return r'$\leq\!10^{-12}$'
    if fine and v >= 0.01: return f'{v:.3f}' if v >= 0.1 else f'{v:.4f}'
    if not fine and v >= 0.1: return f'{v:.0f}' if v >= 100 else f'{v:.2f}'
    e = int(np.floor(np.log10(v))); return rf'${v/10**e:.1f}\!\times\!10^{{{e}}}$'

def cells(vals, fmt, hl=None, higher=False):
    """Formatea una fila y resalta el mejor valor (menor error o mayor exito); hl = indice de la columna de la propuesta."""
    t = max(vals) if higher else min(vals)
    return [(HL if i == hl else '') + (r'\textbf{' + fmt(v) + '}' if ((v >= t - 1e-9 and t > 0) if higher else v <= t*1.0000001) else fmt(v)) for i, v in enumerate(vals)]

def write(name, s): open(f'{TAB}/{name}.tex', 'w', encoding='utf8').write(s)
def pf(p): return r'$<\!0.001$' if p < 0.001 else f'{p:.3f}'
SUCC_ALGS = ['DE', 'BB', 'BB-R', 'BB-RC', 'BB-RCA', 'JADE', 'RA-pan', 'RCA-ER', 'RCA-Reg']

def tablas():
    # --- resultados en 10 variables: mediana del error a 15 mil y 50 mil evaluaciones ---
    s = r'\begin{tabular}{llrrrrcc}' + '\n\\toprule\n' + r'Eval. & Función & DE & BB (original) & \cellcolor{orange!22}\textbf{BB-RCA} & JADE & $p$ (Holm) & $A_{12}$ \\ \midrule' + '\n'
    for T in (300, 1000):
        adj = holm([mw_less(final('E2b', f, 'BB-RCA', T), final('E2b', f, 'BB', T)) for f in S10])
        for i, f in enumerate(S10):
            med = {a: np.median(final('E2b', f, a, T)) for a in ['DE', 'BB', 'BB-RCA', 'JADE']}
            tie = med['BB'] <= 1.0000001e-12 and med['BB-RCA'] <= 1.0000001e-12
            p = 'Empate' if tie and adj[i] > 0.05 else (pf(adj[i]) if adj[i] < 0.05 else f'{adj[i]:.2f}')
            first = r'\multirow{8}{*}{' + ('15 mil' if T == 300 else '50 mil') + '}' if i == 0 else ''
            s += f'{first} & {FN[f]} & ' + ' & '.join(cells(list(med.values()), num, 2)) + f' & {p} & {a12(final("E2b", f, "BB-RCA", T), final("E2b", f, "BB", T)):.2f} \\\\\n'
        if T == 300: s += r'\midrule' + '\n'
    write('tab_resultados', s + '\\bottomrule\n\\end{tabular}')
    # --- exito (% de corridas con error <= 1e-8 a 50 mil evaluaciones) ---
    head = ['DE', 'BB', 'BB+R', 'BB+R+C', r'\textbf{BB-RCA}', 'JADE', r'\makecell{Grafo\\compl.\\+R+A}', r'\makecell{BB-RCA\\red ER}', r'\makecell{BB-RCA\\regular}']
    s = r'\begin{tabular}{l' + 'r'*9 + '}\n\\toprule\nFunción & ' + ' & '.join((HL if a == 'BB-RCA' else '') + h for a, h in zip(SUCC_ALGS, head)) + ' \\\\ \n\\midrule\n'
    S = {f: [succ('E2b', f, a) for a in SUCC_ALGS] for f in S10}
    for f in S10: s += FN[f] + ' & ' + ' & '.join(cells(S[f], lambda v: f'{v:.0f}', 4, True)) + ' \\\\\n'
    avg = np.mean(list(S.values()), 0)
    write('tab_exito', s + '\\midrule\n\\textit{Promedio} & ' + ' & '.join((HL if a == 'BB-RCA' else '') + f'{v:.0f}' for a, v in zip(SUCC_ALGS, avg)) + ' \\\\\n\\bottomrule\n\\end{tabular}')
    # --- 30 variables ---
    a30 = ['DE', 'BB', 'BB-RC', 'BB-RCA', 'JADE', 'RA-pan']; h30 = ['DE', 'BB (original)', 'BB+R+C', r'\textbf{BB-RCA}', 'JADE', 'Grafo compl. +R+A']
    s = r'\begin{tabular}{l' + 'r'*6 + '}\n\\toprule\nFunción (30D) & ' + ' & '.join((HL if a == 'BB-RCA' else '') + h for a, h in zip(a30, h30)) + r' \\ \midrule' + '\n'
    for f in ['Sphere', 'Rosenbrock', 'Ackley', 'Rastrigin', 'Rastrigin-R', 'Ackley-R']:
        s += FN[f] + ' & ' + ' & '.join(cells([np.median(final('E3', f, a, 1500)) for a in a30], num, 3)) + ' \\\\\n'
    write('tab_30d', s + '\\bottomrule\n\\end{tabular}')
    # --- factorial por funcion ---
    ks = sorted(SRC, key=lambda k: k[::-1])                                         # BB, +R, +C, +R+C, +A, +R+A, +C+A, +R+C+A
    s = r'\begin{tabular}{l' + 'r'*8 + '}\n\\toprule\n & \\multicolumn{4}{c}{Parámetros fijos} & \\multicolumn{4}{c}{Parámetros adaptados (A)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n'
    s += 'Función & BB & +R & +C & +R+C & +A & +R+A & +C+A & ' + r'\cellcolor{orange!22}\textbf{+R+C+A} \\ \midrule' + '\n'
    M = np.array([[succ(SRC[k][0], f, SRC[k][1]) for k in ks] for f in S10])
    for f, v in zip(S10, M): s += FN[f] + ' & ' + ' & '.join(cells(list(v), lambda x: f'{x:.0f}', 7, True)) + ' \\\\\n'
    write('tab_factorial', s + '\\midrule\n\\textit{Promedio} & ' + ' & '.join((HL if i == 7 else '') + f'{x:.0f}' for i, x in enumerate(M.mean(0))) + ' \\\\\n\\bottomrule\n\\end{tabular}')

SRC = {(0, 0, 0): ('E2b', 'BB'), (1, 0, 0): ('E2b', 'BB-R'), (0, 1, 0): ('E6', 'BB+C'), (0, 0, 1): ('E6', 'BB+A'), (1, 1, 0): ('E2b', 'BB-RC'),
       (1, 0, 1): ('E6', 'BB+R+A'), (0, 1, 1): ('E6', 'BB+C+A'), (1, 1, 1): ('E2b', 'BB-RCA')}            # (R, C, A) -> (experimento, nombre)
NM = {k: 'BB' + ''.join('+' + c for c, v in zip('RCA', k) if v) for k in SRC}; NM[(1, 1, 1)] = 'BB-RCA'

# ======================================================================================
# 8. Figuras: estilo comun
# ======================================================================================
NAME = {'DE': 'DE', 'BB': 'BB (original)', 'BB-R': 'BB+R', 'BB-RC': 'BB+R+C', 'BB-RCA': 'BB-RCA (propuesta)', 'JADE': 'JADE',
        'R-pan': 'Grafo completo + R', 'RA-pan': 'Grafo completo + R + A', 'RCA-ER': 'BB-RCA en red aleatoria', 'RCA-Reg': 'BB-RCA en red regular'}
C = {'DE': '#7a7a7a', 'BB': '#257de0', 'BB-R': '#00a383', 'BB-RC': '#6a4ce2', 'BB-RCA': '#f47230', 'JADE': '#c2417c', 'R-pan': '#8a6d3b', 'RA-pan': '#1b7f3b',
     'RCA-ER': '#d62728', 'RCA-Reg': '#444444', 'SW': '#2a9d8f', 'SWB': '#1b6f66', 'SF': '#8d6bd1'}
LS = {'DE': '-', 'BB': '-', 'BB-R': '--', 'BB-RC': '-.', 'BB-RCA': '-', 'JADE': ':', 'R-pan': '--', 'RA-pan': ':', 'RCA-ER': '-.', 'RCA-Reg': ':'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'

def setup():
    mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.5, 'axes.axisbelow': True, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
        'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
        'axes.titleweight': 'bold', 'lines.linewidth': 1.0, 'lines.markersize': 4})

def save(fig, n): fig.savefig(f'{FIG}/{n}.pdf'); fig.savefig(f'{FIG}/{n}.png', dpi=200); plt.close(fig)
def xfes(ax): ax.set_xlim(0, 50000); ax.set_xticks([0, 25000, 50000]); ax.set_xticklabels(['0', '25 mil', '50 mil'])
def legend_top(fig, ax, n=4, y=1.03): fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=n, frameon=False, bbox_to_anchor=(0.5, y), fontsize=7.5)

def fig_acoplamiento():
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 1])); N = 50
    A = ba_graph(N, 2, rng); G = nx.from_numpy_array(A.astype(int)); deg = A.sum(1)
    pos = nx.spring_layout(G, seed=3, k=0.55, iterations=300)
    hub = np.argsort(-(deg + 1e-3*rng.random(N)))[:5]
    rand = np.argsort(rng.permutation(N))[:5]                                       # 5 mejores con asignacion aleatoria
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.2))
    for ax, top, t in zip(axs, [rand, hub], ['(a) BB: asignación aleatoria', '(b) BB-RCA: acoplamiento (C)']):
        ax.axis('off'); ax.grid(False); ax.set_title(t, loc='left')
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#c8c8c8', width=0.5)
        col = np.array(['#dcdcdc']*N, dtype=object); col[top] = C['BB-RCA']
        P = np.array([pos[i] for i in range(N)])
        ax.scatter(*P.T, s=10 + 16*deg, c=list(col), edgecolors='#555555', linewidths=0.4, zorder=3)
        ax.scatter(*P[hub].T, s=10 + 16*deg[hub], facecolors='none', edgecolors='#111111', linewidths=1.1, zorder=4)
        ax.text(0.5, -0.03, f'{len(set(top) & set(hub))} de los 5 mejores individuos ocupan\nlos 5 nodos de mayor grado', transform=ax.transAxes, ha='center', va='top', fontsize=8, color='#333')
    mk = lambda **k: Line2D([], [], marker='o', ls='', **k)
    fig.legend([mk(mfc=C['BB-RCA'], mec='#555', ms=7), mk(mfc='#dcdcdc', mec='#555', ms=7), mk(mfc='none', mec='#111', mew=1.2, ms=8)],
               ['Los 5 mejores individuos', 'Resto de la población', 'Los 5 nodos de mayor grado (hubs)'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.text(0.5, 1.0, 'Red de Barabási–Albert con 50 nodos; el tamaño de cada nodo es proporcional a su grado', ha='center', va='bottom', fontsize=8, color='#444')
    save(fig, 'fig1_asignacion')

def fig_presion():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.5), gridspec_kw={'wspace': 0.32}); ax = axs[0]; e = np.logspace(-8, 2, 300)
    for d, ls in [(2, '-'), (4, '--'), (10, ':')]:
        k = np.arange(1, d+1)
        ax.plot(e, [(1/(1 + x*k))[0]/(1/(1 + x*k)).sum()*d for x in e], ls, color=C['BB'], label=f'Ruleta de BB, $d={d}$')
        ax.axhline(d/np.sum(1/k), color=C['BB-RCA'], ls=ls, label=f'Ranking, $d={d}$')
    ax.set_xscale('log'); ax.set_ylim(0.9, 3.7); ax.set_xlabel('Escala del error en la vecindad'); ax.set_ylabel('Ventaja sobre el azar'); ax.set_title('(a) Análisis', loc='left')
    h, l = ax.get_legend_handles_labels(); o = [0, 2, 4, 1, 3, 5]
    ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    ax = axs[1]
    for f, ls in [('Sphere', '-'), ('Rastrigin', '--')]:
        for a in ['BB', 'BB-R']:
            adv = np.load(f'{O}/E5__{f}__{a}.npz')['adv']
            ax.plot(np.arange(1, len(adv)+1), np.median(adv, 1), ls, color=C['BB'] if a == 'BB' else C['BB-RCA'], label=f'{"BB (ruleta)" if a == "BB" else "BB+R (ranking)"}, {f}')
    ax.set_xscale('log'); ax.set_ylim(0.9, 2.15); ax.set_xlabel('Generación'); ax.set_ylabel('Ventaja medida (mediana)'); ax.set_title('(b) Medición en 10 dimensiones', loc='left')
    ax.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    save(fig, 'fig2_presion')

def fig_comparacion():
    fig, axs = plt.subplots(2, 4, figsize=(6.6, 3.9), sharex=True)
    for ax, f in zip(axs.ravel(), S10):
        for a in ['DE', 'BB', 'JADE', 'BB-RCA']:
            B = np.maximum(best('E2b', f, a), FL); fes = 50*np.arange(B.shape[1]); main = a == 'BB-RCA'
            ax.plot(fes, np.median(B, 0), LS[a], color=C[a], lw=1.4 if main else 0.8, label=NAME[a], zorder=4 if main else 2)
            if main: ax.fill_between(fes, *np.percentile(B, [25, 75], 0), color=C[a], alpha=.15, lw=0)
        ax.set_yscale('log'); ax.set_ylim(5e-13, None); xfes(ax); ax.set_title(FN[f], fontsize=8, loc='left')
    for ax in axs[1]: ax.set_xlabel('Evaluaciones')
    for ax in axs[:, 0]: ax.set_ylabel('Error (mediana)')
    legend_top(fig, axs[0, 0])
    fig.text(0.5, -0.01, 'Banda naranja: rango intercuartílico de BB-RCA. El error se trunca en $10^{-12}$ (valor mínimo medible).', ha='center', fontsize=8, color='#444')
    fig.tight_layout(h_pad=1.0, w_pad=0.7); save(fig, 'fig4_comparacion')

def elite_speed():
    """Exposicion a la elite (100 primeras generaciones) y generaciones hasta error <= 1e-8 en Sphere 10D."""
    def gens(a):
        hit = best('E2b', 'Sphere', a) <= 1e-8; return float(np.median(np.where(hit.any(1), hit.argmax(1), hit.shape[1])))
    es = {a: [float(np.load(f'{O}/E5__Sphere__{a}.npz')['elite'][:100].mean()), gens(a)] for a in ['DE', 'BB', 'BB-R', 'BB-RC', 'BB-RCA', 'R-pan', 'RA-pan', 'RCA-ER', 'RCA-Reg']}
    json.dump(es, open(f'{O}/elite_speed.json', 'w')); return es

def fig_red():
    es = elite_speed(); fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={'wspace': 0.55, 'width_ratios': [1.1, 1]}); ax = axs[0]
    for a in ['BB', 'RCA-Reg', 'RCA-ER', 'BB-RCA', 'RA-pan']:
        B = [best('E2b', f, a) for f in S10]; main = a == 'BB-RCA'
        ax.plot(50*np.arange(1001), sum((b <= 1e-8).sum(0) for b in B)/sum(len(b) for b in B), LS[a], color=C[a], lw=1.4 if main else 0.9, label=NAME[a], zorder=4 if main else 2)
    xfes(ax); ax.set_ylim(0, 1); ax.set_xlabel('Evaluaciones'); ax.set_ylabel('Proporción de corridas resueltas'); ax.set_title('(a) Perfil de datos', loc='left'); ax.legend(frameon=False, fontsize=6.5, loc='upper left')
    ax = axs[1]; order = ['BB', 'RCA-Reg', 'RCA-ER', 'BB-RCA', 'RA-pan']; vals = [es[a][0] for a in order]; y = np.arange(5)[::-1]
    ax.barh(y, vals, color=[C[a] for a in order], height=0.62, zorder=3)
    for yi, v in zip(y, vals): ax.text(v + 0.01, yi, f'{v:.2f}', va='center', fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([NAME[a].replace(' en ', '\nen ').replace('Grafo completo + R + A', 'Grafo completo\n+ R + A').replace('BB-RCA (propuesta)', 'BB-RCA\n(propuesta)').replace('BB (original)', 'BB\n(original)') for a in order], fontsize=8)
    ax.set_xlim(0, 0.65); ax.set_xlabel('Probabilidad'); ax.set_title('(b) Exposición a la élite', loc='left')
    ax.text(0.0, -0.28, 'Probabilidad de que el vector base pertenezca\nal 10 % mejor (Sphere, 100 primeras generaciones).', transform=ax.transAxes, fontsize=7.5, color='#444', va='top')
    save(fig, 'fig6_red')

def fig_separabilidad():
    SH = {'DE': 'DE', 'BB': 'BB', 'BB-RC': 'BB+R+C', 'BB-RCA': 'BB-RCA', 'JADE': 'JADE'}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={'wspace': 0.3, 'width_ratios': [1, 1.1]}); ax = axs[0]
    for f, c, nm in [('Rastrigin', C['BB-RCA'], 'Rastrigin (separable)'), ('Rastrigin-R', C['BB-RC'], 'Rastrigin rotada (no separable)')]:
        ax.plot(np.arange(1, 501), np.load(f'{O}/E5__{f}__BB-RCA.npz')['muCR'].mean(1), color=c, lw=1.2, label=nm)
    ax.axhline(0.9, color=C['DE'], ls='--', lw=0.9); ax.text(500, 0.91, 'BB: $CR$ fijo = 0.9', ha='right', va='bottom', fontsize=7.5, color='#444')
    ax.set_ylim(0, 1.0); ax.set_xlabel('Generación'); ax.set_ylabel('Media aprendida de $CR$ (BB-RCA)'); ax.set_title('(a) Parámetro de cruce aprendido', loc='left')
    ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.82), fontsize=7.5)
    ax = axs[1]; w = 0.15; fl = 5e-13
    for k, f in enumerate(['Rastrigin', 'Rastrigin-R']):
        for j, a in enumerate(SH):
            v = float(np.median(final('E2b', f, a))); x = k + (j - 2)*w*1.15
            ax.bar(x, v - fl, w, bottom=fl, color=C[a], zorder=3, label=SH[a] if k == 0 else None)
            if v <= 1.0000001e-12: ax.text(x, 2e-12, '$\\leq 10^{-12}$', rotation=90, ha='center', va='bottom', fontsize=6.5)
    ax.set_yscale('log'); ax.set_ylim(fl, 60); ax.set_xticks([0, 1]); ax.set_xticklabels(['Rastrigin\n(separable)', 'Rastrigin rotada\n(no separable)'])
    ax.set_ylabel('Error final mediano'); ax.set_title('(b) Resultado a 50 000 evaluaciones', loc='left')
    ax.legend(frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.22), fontsize=7, columnspacing=0.9, handlelength=1.0)
    save(fig, 'fig7_separabilidad')

def fig_diversidad():
    ALG = [('BB', C['DE'], 'BB'), ('BB+R+C', '#c0392b', 'BB+R+C (sin adaptación)'), ('BB-RCA', C['BB-RCA'], 'BB-RCA')]
    W = {f: float((make_problem(f, 10).hi - make_problem(f, 10).lo)[0]) for f in ['Rastrigin', 'Schwefel', 'Rosenbrock', 'Griewank']}   # ancho del dominio
    summ = {f: {} for f in W}
    for f in W:
        for a in ['BB', 'BB+R+C', 'BB+A', 'BB-RCA']:
            d = np.load(f'{O}/E8__{f}__{a}.npz'); div = d['div']/W[f]
            summ[f][a] = dict(div100=float(np.median(div[99])), div300=float(np.median(div[299])), div1000=float(np.median(div[-1])),
                              best=float(np.median(d['best'][:, -1])), exito=float((d['best'][:, -1] <= 1e-8).mean()*100))
    json.dump(summ, open(f'{O}/diversidad_summary.json', 'w'), indent=1)
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)
    for ax, f in zip(axs, ['Schwefel', 'Griewank', 'Rosenbrock']):
        for a, c, lab in ALG:
            div = np.median(np.load(f'{O}/E8__{f}__{a}.npz')['div'], 1)/W[f]
            ax.plot(np.arange(1, len(div)+1), div, color=c, lw=1.3 if a == 'BB-RCA' else 0.9, label=lab)
        ax.text(0.97, 0.97, 'Corridas exitosas\n' + '\n'.join(f'{a}: {summ[f][a]["exito"]:.0f} %' for a, _, _ in ALG), transform=ax.transAxes, ha='right', va='top', fontsize=6.8,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#bbbbbb', lw=0.5))
        ax.set_yscale('log'); ax.set_ylim(1e-8, 0.6); ax.set_xlabel('Generación'); ax.set_title(f, loc='left')
    axs[0].set_ylabel('Diversidad relativa (mediana)'); legend_top(fig, axs[0], 3, 0.02)
    fig.tight_layout(w_pad=0.6); save(fig, 'fig10_diversidad')

# ======================================================================================
# 9. Replica del articulo base (Tabla 6): figura, tablas y afirmaciones
# ======================================================================================
FS = ['Ackley2D', 'Beale', 'Camel3', 'Sphere2D']; TT = {'Ackley2D': 'Ackley 2D', 'Beale': 'Beale', 'Camel3': 'Camel de 3 jorobas', 'Sphere2D': 'Sphere 2D', 'Camel6': 'Camel de 6 jorobas'}
RA = {'DE': 'DE', 'SW': 'SW', 'SWB': 'SW-Best', 'SF': 'SF', 'BB': 'BB'}; RL = {**RA, 'SWB': 'SW Best'}              # clave -> nombre en el experimento / en la figura
ARTV = {'Ackley2D': dict(DE=.126067, SW=.068156, SWB=.081161, SF=.071457, BB=.058757), 'Beale': dict(DE=.058131, SW=.013654, SWB=.025243, SF=.012057, BB=.055055),
        'Camel3': dict(DE=.000109, SW=.000086, SWB=.000055, SF=.000043, BB=.000032), 'Sphere2D': dict(DE=.000064, SW=.000036, SWB=.000026, SF=.000015, BB=.000014)}   # Tabla 6 del articulo

def replica():
    REP = {f: {k: min(final('E1', f, 'pair_' + v)[i*100:(i+1)*100].mean() for i in range(5)) for k, v in RA.items()} for f in FS}     # mejor de 5 lotes de 100
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.1))
    for ax, f in zip(axs.ravel(), FS):
        x = np.arange(5); w = 0.38; va = [ARTV[f][a] for a in RA]; vr = [REP[f][a] for a in RA]
        ax.bar(x - w/2, va, w*0.94, color='white', edgecolor=[C[a] for a in RA], hatch='////', linewidth=1.1, zorder=3)
        ax.bar(x + w/2, vr, w*0.94, color=[C[a] for a in RA], zorder=3)
        ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(list(RL.values()), fontsize=8.5); ax.set_title(TT[f], loc='left'); ax.set_ylabel('Error medio')
        ax.set_ylim(min(va + vr)/3, max(va + vr)*3)
        for vals, off in [(va, -w/2), (vr, w/2)]:
            i = int(np.argmin(vals)); ax.text(x[i] + off, vals[i]*1.25, '★', ha='center', va='bottom', fontsize=11, color='#b34a12')
    fig.legend([Patch(facecolor='white', edgecolor='#555', hatch='////', linewidth=1.1), Patch(facecolor='#555'), Line2D([], [], marker='*', color='#b34a12', ls='', markersize=9)],
               ['Artículo (Tabla 6)', 'Réplica (este trabajo)', 'Menor error de la fuente'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(h_pad=1.2, w_pad=0.8, rect=(0, 0, 1, 0.97)); save(fig, 'fig3_replica')
    # tabla de valores
    s = r'\begin{tabular}{llccccc}' + '\n\\toprule\nFunción & Fuente & DE & SW & SW Best & SF & BB \\\\ \\midrule\n'
    for f in FS:
        for src, D in [('Artículo', ARTV[f]), ('Réplica', REP[f])]:
            s += (TT[f] if src == 'Artículo' else '') + f' & {src} & ' + ' & '.join(cells([D[a] for a in RA], lambda v: num(v, True), 4)) + r' \\' + '\n'
        s += r'\midrule' + '\n' if f != FS[-1] else ''
    write('tab_rep_valores', s + '\\bottomrule\n\\end{tabular}')
    # afirmaciones del articulo (Mann-Whitney sobre las 1000 corridas, lectura por pares)
    X = {f: {k: final('E1', f, 'pair_' + v) for k, v in RA.items()} for f in FS}; cl = {}
    for f in FS:
        x = X[f]; cl[f] = {f'{a}<{b}': mw_less(x[a], x[b]) for a, b in [('BB', 'DE'), ('SF', 'DE'), ('BB', 'SF'), ('SF', 'BB'), ('BB', 'SW'), ('BB', 'SWB'), ('SWB', 'BB'), ('SW', 'BB')]}
        cl[f].update({'mejor_art': min(ARTV[f], key=ARTV[f].get), 'mejor_rep': min(REP[f], key=REP[f].get), 'medias_BB<DE': bool(REP[f]['BB'] < REP[f]['DE']), 'medias_SF<DE': bool(REP[f]['SF'] < REP[f]['DE'])})
    json.dump(cl, open(f'{O}/replica_claims.json', 'w'), indent=1, default=float)
    # BB-RCA con el presupuesto del articulo (operador DE rand/1/bin)
    AL = ['DE', 'BB', 'BB-R', 'BB-RC', 'BB-RCA', 'JADE']; HD = ['DE', 'BB', 'BB+R', 'BB+R+C', r'\textbf{BB-RCA}', 'JADE']
    adj = holm([mw_less(final('E2a', f, 'BB-RCA'), final('E2a', f, 'BB')) for f in ART])
    s = r'\begin{tabular}{lcrrrrrrcc}' + '\n\\toprule\nFunción & \\makecell{BB del\\\\artículo} & ' + ' & '.join((HL if a == 'BB-RCA' else '') + h for a, h in zip(AL, HD)) + r' & $p$ & $A_{12}$ \\ \midrule' + '\n'
    for f, p in zip(ART, adj):
        s += f'{TT[f]} & {num(ARTV[f]["BB"], True) if f in ARTV else "sin dato"} & ' + ' & '.join(cells([np.median(final('E2a', f, a)) for a in AL], lambda v: num(v, True), 4)) \
             + f' & {"<0.001" if p < 0.001 else f"{p:.3f}"} & {a12(final("E2a", f, "BB-RCA"), final("E2a", f, "BB")):.2f}' + r' \\' + '\n'
    write('tab_art2d', s + '\\bottomrule\n\\end{tabular}')

# ======================================================================================
# 10. Factorial 2^3, orden de incorporacion y atribucion (Shapley)
# ======================================================================================
def factorial():
    """Exito (% de corridas con error <= 1e-8) y velocidad (fraccion del presupuesto con la corrida ya resuelta, area bajo el perfil de datos), promedio de 8 funciones."""
    rng = np.random.default_rng(BASE_SEED); sr, ar = {}, {}
    for k, (e, a) in SRC.items():
        sr[k] = np.array([(best(e, f, a)[:, -1] <= 1e-8)*100.0 for f in S10]); ar[k] = np.array([(best(e, f, a) <= 1e-8).mean(1) for f in S10])      # (8, 51)
    def boot(M, nb=4000):                                                        # IC 95 % del promedio entre funciones (remuestreo de corridas)
        F_, R = M.shape; return np.percentile([np.take_along_axis(M, rng.integers(0, R, (F_, R)), 1).mean() for _ in range(nb)], [2.5, 97.5])
    res = {}
    for k in SRC: res[NM[k]] = dict(exito=float(sr[k].mean()), exito_ic=boot(sr[k]).tolist(), vel=float(ar[k].mean()*100), vel_ic=(boot(ar[k])*100).tolist())
    shap = {}; w = {(0, 0): 1/3, (1, 0): 1/6, (0, 1): 1/6, (1, 1): 1/3}          # Shapley: promedio del efecto en los 4 contextos de los otros dos componentes
    for metric in ('exito', 'vel'):
        for j, c in enumerate('RCA'):
            rows = []
            for ctx in itertools.product([0, 1], repeat=2):
                k0 = [0, 0, 0]
                for i, v in zip([i for i in range(3) if i != j], ctx): k0[i] = v
                k1 = list(k0); k1[j] = 1; rows.append((ctx, res[NM[tuple(k1)]][metric] - res[NM[tuple(k0)]][metric]))
            shap[f'{metric}_{c}'] = dict(ctx={str(r[0]): float(r[1]) for r in rows}, shapley=float(sum(w[r[0]]*r[1] for r in rows)))
    json.dump({**res, '_marginales': shap}, open(f'{O}/factorial_orden.json', 'w'), indent=1)
    # tabla: los seis ordenes de incorporacion
    key_of = lambda s: tuple(int(c in s) for c in 'RCA'); orders = list(itertools.permutations('RCA'))
    V = [[res[NM[key_of(o[:i])]]['exito'] for i in (1, 2, 3)] for o in orders]; top = np.max(V, 0)
    s = r'\begin{tabular}{lccc}' + '\n\\toprule\nOrden de incorporación & Paso 1 & Paso 2 & \\cellcolor{orange!22}Paso 3 (BB-RCA) \\\\ \\midrule\n'
    for o, v in zip(orders, V):
        s += ' $\\to$ '.join(o) + ' & ' + ' & '.join((HL if i == 2 else '') + (r'\textbf{' + f'{x:.0f}' + '}' if x >= top[i] - 1e-9 else f'{x:.0f}') for i, x in enumerate(v)) + ' \\\\\n'
    write('tab_orden', s + '\\bottomrule\n\\end{tabular}')
    # figura
    CO = {'R': '#00a383', 'C': '#6a4ce2', 'A': '#f47230'}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.4), gridspec_kw={'wspace': 0.32, 'width_ratios': [1.35, 1]}); ax = axs[0]; pos = {}
    for k in SRC:
        grp = sorted(kk for kk in SRC if sum(kk) == sum(k)); pos[k] = (sum(k) + (grp.index(k) - (len(grp)-1)/2)*0.18, res[NM[k]]['exito'])
    for k in SRC:
        for j, c in enumerate('RCA'):
            if k[j] == 0:
                k1 = list(k); k1[j] = 1; k1 = tuple(k1); ax.plot([pos[k][0], pos[k1][0]], [pos[k][1], pos[k1][1]], '-', color=CO[c], lw=1.0, alpha=.9, zorder=2)
    for k in SRC:
        full = k == (1, 1, 1); ax.scatter(*pos[k], s=75 if full else 42, color='#f47230' if full else '#444444', edgecolors=INK, linewidths=0.6, zorder=3, marker='s' if full else 'o')
    off = {(0,0,0): (-0.1, -4.5, 'right'), (1,0,0): (0.1, -4.0, 'left'), (0,1,0): (-0.1, -4.5, 'right'), (0,0,1): (-0.1, 3.0, 'right'), (1,1,0): (0.1, -4.5, 'left'),
           (1,0,1): (0.1, -4.5, 'left'), (0,1,1): (-0.1, 3.0, 'right'), (1,1,1): (-0.05, -6.0, 'center')}
    for k in SRC:
        dx, dy, ha = off[k]; ax.annotate(NM[k] + f'\n{res[NM[k]]["exito"]:.0f} %', (pos[k][0] + dx, pos[k][1] + dy), fontsize=7.5, ha=ha, va='center', fontweight='bold' if k == (1,1,1) else 'normal')
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(['Ninguno', 'Uno', 'Dos', 'Tres']); ax.set_xlabel('Número de componentes activados'); ax.set_xlim(-0.8, 3.7); ax.set_ylim(30, 90)
    ax.set_ylabel('Corridas exitosas (%)'); ax.set_title('(a) Éxito según la combinación', loc='left')
    for c in 'RCA': ax.plot([], [], color=CO[c], lw=2, label=f'Se añade {c}')
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=1.0, handlelength=1.5)
    ax = axs[1]; x = np.arange(3); w_ = 0.38; v1 = [shap[f'exito_{c}']['shapley'] for c in 'RCA']; v2 = [shap[f'vel_{c}']['shapley'] for c in 'RCA']
    ax.bar(x - w_/2, v1, w_*0.94, color='#9a9a9a', zorder=3, label='Éxito final'); ax.bar(x + w_/2, v2, w_*0.94, color='#2f6db5', zorder=3, label='Velocidad')
    for xi, v in zip(x - w_/2, v1): ax.text(xi, v + (1.0 if v >= 0 else -1.0), f'{v:+.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8.5)
    for xi, v in zip(x + w_/2, v2): ax.text(xi, v + 1.0, f'{v:+.1f}', ha='center', va='bottom', fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(['Ranking\n(R)', 'Acoplam.\n(C)', 'Adaptación\n(A)'], fontsize=8)
    ax.set_ylim(-5, 40); ax.set_ylabel('Puntos porcentuales'); ax.set_title('(b) Aporte promedio', loc='left'); ax.legend(frameon=False, fontsize=8, loc='upper left')
    save(fig, 'fig9_orden')

# ======================================================================================
# 11. Cifras citadas en el texto y estadisticas de las redes
# ======================================================================================
def cifras():
    K = {}; f3 = ['Rastrigin', 'Rastrigin-R', 'Ackley']; t = 300
    K['sensibilidad'] = dict(kw_m={f: stats.kruskal(*[final('E4', f, k, t) for k in ['m1', 'm2', 'm3', 'm5', 'm10']]).pvalue for f in f3},
                             kw_N={f: stats.kruskal(*[final('E4', f, k, t) for k in ['N20', 'N50', 'N100', 'N200']]).pvalue for f in f3},
                             rewire={f: mw_two(final('E4', f, 'norewire', t), final('E4', f, 'N50', t)) for f in f3})
    r = lambda a: final('E2b', 'Rastrigin-R', a)
    K['rastrigin_rotada'] = dict(mediana={a: float(np.median(r(a))) for a in ['BB-RC', 'BB-RCA', 'JADE']}, rca_vs_rc_p=mw_two(r('BB-RCA'), r('BB-RC')),
                                 rca_vs_rc_A12=a12(r('BB-RCA'), r('BB-RC')), jade_vs_rca_p=mw_less(r('JADE'), r('BB-RCA')))
    K['CR_aprendido'] = {f: {g: float(np.load(f'{O}/E5__{f}__BB-RCA.npz')['muCR'].mean(1)[g-1]) for g in (190, 500)} for f in ['Rastrigin', 'Rastrigin-R']}
    adv = {f: {a: np.median(np.load(f'{O}/E5__{f}__{a}.npz')['adv'], 1) for a in ['BB', 'BB-R']} for f in ['Sphere', 'Rastrigin']}
    K['ventaja_selectiva'] = {f: {a: dict(pico=float(v.max()), generacion_pico=int(v.argmax()) + 1, gen100=float(v[99]), gen200=float(v[199])) for a, v in d.items()} for f, d in adv.items()}
    def cnt(other, T):                                                           # BB-RCA frente a otra configuracion: (mejor, peor) con Holm bilateral
        adj = holm([mw_two(final('E2b', f, 'BB-RCA', T), final('E2b', f, other, T)) for f in S10]); b = w = 0
        for f, p in zip(S10, adj):
            if p < 0.05: b, w = (b + 1, w) if a12(final('E2b', f, 'BB-RCA', T), final('E2b', f, other, T)) > 0.5 else (b, w + 1)
        return b, w
    K['BB-RCA_frente_a'] = {a: [cnt(a, T) for T in (300, 1000)] for a in ['RA-pan', 'RCA-ER', 'RCA-Reg', 'JADE']}
    K['replica'] = {f: dict(A12_pares=a12(final('E1', f, 'pair_BB'), final('E1', f, 'pair_DE')), A12_deStd=a12(final('E1', f, 'deStd_BB'), final('E1', f, 'deStd_DE')),
                            p_deStd=mw_less(final('E1', f, 'deStd_BB'), final('E1', f, 'deStd_DE'))) for f in ART}
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 4242])); N, G, red = 50, 4000, {}                    # estadisticas de las redes (Seccion 2)
    for kind in ['ba', 'er', 'reg']:
        A, _ = build_graphs(kind, G, N, 2, rng); deg = A.sum(2); ds = -np.sort(-deg, 1)
        red[kind] = dict(grado_max_medio=float(ds[:, 0].mean()), grado_medio=float(deg.mean()), grado_min_medio=float(deg.min(1).mean()))
    K['redes'] = red
    json.dump(K, open(f'{O}/cifras.json', 'w'), indent=1, default=float); print(json.dumps(K, indent=1, default=float))

def report():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True); setup()
    tablas(); replica(); factorial()
    for f in (fig_acoplamiento, fig_presion, fig_comparacion, fig_red, fig_separabilidad, fig_diversidad): f()
    cifras()

# ======================================================================================
# 12. Pruebas del motor
# ======================================================================================
def test():
    rng = np.random.default_rng(5); N = 50
    A = ba_graph(N, 2, rng); deg = A.sum(1)
    assert (A == A.T).all() and not A.diagonal().any() and A.sum()//2 == 3 + (N-3)*2 and deg.min() == 2          # BA: simetrica, m aristas por nodo nuevo
    E = edges_of(A); A2, E2 = A.copy(), E.copy(); ok = sum(swap_rewire_one(A2, E2, rng) for _ in range(500))
    assert (A2.sum(1) == deg).all() and ok > 400 and (A2 != A).any()                                              # el recableado conserva el grado
    assert {frozenset(map(int, e)) for e in E2} == {frozenset(map(int, e)) for e in edges_of(A2)}                 # lista de aristas sincronizada
    base = rng.integers(0, N, (40, N)); base = np.where(base == np.arange(N)[None], (base + 1) % N, base)
    r2, r3 = _two_distinct(base, rng, N); i = np.arange(N)[None]
    assert all((x != y).all() for x, y in [(r2, i), (r3, i), (r2, r3), (r2, base), (r3, base)])                    # r2, r3 distintos de i, base y entre si
    W = np.zeros((20000, N, N)); W[:, 0, [3, 7, 9]] = [[1, 2, 7]]; W[:, 1:, :] = A[None, 1:, :]*1.0
    assert np.allclose(np.bincount(_pick_weighted(W, rng)[:, 0], minlength=N)[[3, 7, 9]]/20000, [.1, .2, .7], atol=.012)   # ruleta
    p = make_problem('Rastrigin', 10)
    for a in ['DE', 'BB', 'BB-RCA', 'JADE']: assert (np.diff(run(p, CF[a], R=10, T=50, seed=2)['best'], axis=1) <= 1e-12).all(), a   # el mejor no empeora
    assert (run(p, CF['BB-RCA'], R=5, T=20, seed=11)['best'] == run(p, CF['BB-RCA'], R=5, T=20, seed=11)['best']).all()          # reproducible
    assert abs(make_problem('Camel6')(np.array([0.0898420, -0.7126564])) + 1.031628453489877) < 1e-8 and abs(make_problem('Camel3')(np.zeros(2))) < 1e-15
    print('TODOS LOS TESTS OK')

if __name__ == '__main__':
    cmd, *args = sys.argv[1:] or ['']
    if cmd == 'test': test()
    elif cmd == 'run': run_all(args)
    elif cmd == 'report': report()
    elif cmd == 'all': test(); run_all([]); report()
    else: print(__doc__)
