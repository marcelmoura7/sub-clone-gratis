"""Escolhe, para cada quadro da voz nova, qual boca da gravação usar."""
import numpy as np

from .comum import BOCA

_CIMA, _BAIXO = BOCA.index(13), BOCA.index(14)
_ESQ, _DIR, _LAB, _QXO = BOCA.index(61), BOCA.index(291), BOCA.index(0), BOCA.index(152)


def medidas(Y):
    """Abertura, largura e altura do queixo."""
    q = Y.reshape(len(Y), -1, 2)
    return np.stack([q[:, _BAIXO, 1] - q[:, _CIMA, 1], q[:, _DIR, 0] - q[:, _ESQ, 0],
                     q[:, _QXO, 1] - q[:, _LAB, 1]], 1)


def _dist(a, b):
    return ((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T).clip(0)


def treina(Xw, Xm, Y, k=80):
    """Aprende a relação som -> forma da boca com a própria gravação (regressão com núcleo gaussiano)."""
    m = Xw.mean(0)
    C = (Xw - m).astype(np.float32)
    k = min(k, len(C) - 1)
    val, vec = np.linalg.eigh((C @ C.T).astype(np.float64))
    val, vec = val[::-1][:k], vec[:, ::-1][:, :k]
    P = (C.T @ vec / np.sqrt(val)).astype(np.float32)
    P = P * (1 / (C @ P).std(0) ** .5)
    R = dict(m=m, P=P, Xw=C @ P, Xm=Xm, Y=Y)
    for n, X, sc in (('w', R['Xw'], 1.), ('m', Xm, 3.)):
        d = _dist(X.astype(np.float64), X.astype(np.float64))
        g = sc / np.median(d)
        R['g' + n] = g
        R['A' + n] = np.linalg.solve(np.exp(-g * d) + .1 * np.eye(len(X)), Y - Y.mean(0))
    return R


def escolhe(R, xw, xm, seguinte, ganho=1.8, corte=.7, wa=.05, wv=.04, wm=.15, wf=.1, liga=.05, K=140):
    """Caminho de menor custo: som parecido, forma prevista e poucas emendas."""
    Y, c = R['Y'], R['Y'].mean(0)
    H = .55 * np.exp(-R['gw'] * _dist((xw - R['m']) @ R['P'], R['Xw'])) @ R['Aw']
    H += .45 * np.exp(-R['gm'] * _dist(xm, R['Xm'])) @ R['Am']
    H = c + H * ganho
    G, Q = medidas(H), medidas(Y)
    vG, vQ = np.gradient(G, axis=0), np.gradient(Q, axis=0)
    D = wm * np.sqrt(_dist(xm, R['Xm']) / xm.shape[1]) + wf * np.sqrt(_dist(H, Y) / Y.shape[1])
    D += np.stack([wa * .5 * (np.abs(g - Q) * [1, .6, .6]).sum(1) + wv * (np.abs(v - vQ) * [1, .5, .5]).sum(1)
                   for g, v in zip(G, vG)])
    n, N, K = len(D), len(Y), min(K, len(Y) - 1)
    C = np.argpartition(D, K, 1)[:, :K]
    custo, volta = D[0, C[0]], []
    for t in range(1, n):
        a, b = C[t - 1], C[t]
        prox = np.minimum(a + 1, N - 1)
        J = np.sqrt(((Y[prox][:, None] - Y[b][None]) ** 2).mean(2)) * liga + corte
        J = np.where((b[None] == a[:, None] + 1) & seguinte[a][:, None], 0, J)
        T = custo[:, None] + J
        q = T.argmin(0)
        volta.append(q)
        custo = T[q, np.arange(K)] + D[t, b]
    j = custo.argmin()
    o = [C[-1][j]]
    for t in range(n - 2, -1, -1):
        j = volta[t][j]
        o.append(C[t][j])
    return np.array(o[::-1])
