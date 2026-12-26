"""Desenha o sub clone: rosto parado + boca da gravação + queixo, piscadas e balanço leve."""
import os

import cv2
import numpy as np
import soundfile as sf
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d

from .comum import CH, CW, DENTRO, FPS, LABIO, OVAL, QUEIXO, U, poli
from .escolha import escolhe
from .som import mfcc, whisper

yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
OLHO_E = ([33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133])
OLHO_D = ([362, 398, 384, 385, 386, 387, 388, 466, 263], [362, 382, 381, 380, 374, 373, 390, 249, 263])


def lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def bgr(l):
    return np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255).astype(np.uint8)


def ilustra(f, pele=None, traco=1.):
    """Aparência de desenho: poucas faixas de luz e traço escuro."""
    a = f
    for _ in range(3):
        a = cv2.bilateralFilter(a, 9, 26, 5)
    l = lab(a)
    L = np.clip((l[..., 0] / 100 - .03) / .76, 0, 1) ** .95
    Ls = cv2.GaussianBlur(L, (0, 0), 1.7 if pele is not None else .8)
    q = Ls * 5
    b = np.floor(q)
    Lq = .62 * (b + np.clip((q - b - .5) * 3 + .5, 0, 1)) / 5 + .38 * Ls
    g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, (0, 0), .8)
    d = cv2.GaussianBlur(g, (0, 0), .8) - .98 * cv2.GaussianBlur(g, (0, 0), 2)
    tr = np.where(L > .05, np.clip(1 + np.tanh(24 * (d + .001)), 0, 1), 1)
    if pele is not None:
        tr = 1 - (1 - tr) * (1 - .85 * pele)
    r = cv2.cvtColor(np.stack([Lq * 94 + 2, l[..., 1] * 1.18 + 1, l[..., 2] * 1.10 + 2 * L], 2).astype(np.float32), cv2.COLOR_LAB2BGR)
    return np.clip(r * (1 - traco * .88 * (1 - tr))[..., None] * 255, 0, 255).astype(np.uint8)


class Clone:
    def __init__(s, pasta, voz, ilustrado=False, semente=5):
        z = np.load(os.path.join(pasta, 'clone.npz'))
        s.bocas = np.memmap(os.path.join(pasta, 'bocas.bin'), np.uint8, 'r')
        s.p, s.real, s.valido, s.pessoa, s.pos = z['p'], z['rosto'], z['valido'], z['pessoa'], z['pos']
        s.x0, s.y0 = z['canto']
        # onde a gravação cortava a pessoa, a imagem some aos poucos em vez de esticar
        v = cv2.erode((np.maximum.accumulate(s.valido, 0) > 250).astype(np.uint8), np.ones((49, 49)), borderValue=1)
        s.pessoa = s.pessoa * cv2.GaussianBlur(v.astype(np.float32), (0, 0), 11)
        s.ilustrado = ilustrado
        p = s.p
        s.base = ilustra(s.real, poli(p[OVAL], s=4)) if ilustrado else s.real
        s.n = n = int(np.ceil(sf.info(voz).duration * FPS))
        s.sr, x = 16000, sf.read(voz)[0]

        # boca de cada quadro
        s.o = escolhe({k[2:]: z[k] for k in z.files if k.startswith('R_')}, whisper(voz, n), mfcc(voz, n), z['seguinte'])
        s.corte = np.flatnonzero(np.diff(s.o) != 1) + 1
        s.lab = gaussian_filter1d(z['labio'][s.o], .5, axis=0)
        r = p[LABIO + DENTRO]
        s.alvo = r + (s.lab - r) * [.92, .88]
        desce = gaussian_filter1d(np.median(z['queixo'][s.o][:, :, 1] - p[QUEIXO, 1], 1), .75)
        s.q = np.clip(desce - np.percentile(desce, 8), 0, 58 * U)
        s.cor_labio = lab(s.real)[poli(p[LABIO], d=-2) > .5].mean(0)

        # balanço, sobrancelha e piscadas
        k = s.sr // FPS
        x = np.pad(x, (0, max(0, n * k - len(x))))[:n * k].reshape(n, k)
        e = np.sqrt((x ** 2).mean(1) + 1e-9)
        e /= np.percentile(e, 95) + 1e-9
        t = np.arange(n) / FPS
        fala = gaussian_filter1d(e, 7)
        s.sobe = np.clip(gaussian_filter1d(e, 5) - gaussian_filter1d(e, 28), 0, 1) * 13 * U
        s.giro = .55 * np.sin(2 * np.pi * t / 5.3 + .4) + .30 * np.sin(2 * np.pi * t / 3.1)
        s.dx = (5 * np.sin(2 * np.pi * t / 6.1) + 2 * np.sin(2 * np.pi * t / 3.7 + 1)) * U
        s.dy = (3 * np.sin(2 * np.pi * t / 4.7 + 2) + 7 * (fala - fala.mean())) * U
        rg = np.random.default_rng(semente)
        s.pisca = np.zeros(n)
        k = int(1.3 * FPS)
        while k < n - 8:
            s.pisca[k:k + 6] = (.45, 1, 1, .7, .35, .1)
            k += int(rg.uniform(2.4, 4.3) * FPS)

        c = p[152]
        s.fixos = np.concatenate([p[[1, 2, 98, 327, 205, 425, 50, 280, 234, 454, 132, 361, 33, 263, 133, 362, 10, 151, 6]],
                                  c + np.array([[0, 95], [-120, 80], [120, 80], [-260, 60], [260, 60]]) * U]).astype(float)
        s.sobr = p[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]].astype(float)
        gy, gx = np.mgrid[0:CH // 8 + 1, 0:CW // 8 + 1] * 8.
        s.grade, s.forma = np.c_[gx.ravel(), gy.ravel()], gx.shape
        dq = np.maximum(np.maximum(gy - p[152, 1] - 60 * U, p[10, 1] - gy), np.maximum(p[234, 0] - gx, gx - p[454, 0]))
        s.peso_grade = np.clip(1 - dq / (110 * U), 0, 1)[..., None]
        w = np.clip((p[152, 1] + 330 * U - yy) / (420 * U), 0, 1)
        s.peso_cabeca = .22 + .78 * w * w * (3 - 2 * w)

    def _campo(s, n):
        """De onde vem cada ponto da imagem quando o queixo desce e a sobrancelha sobe."""
        org = np.concatenate([s.fixos, s.p[QUEIXO], s.p[LABIO], s.sobr])
        dst = np.concatenate([s.fixos, s.p[QUEIXO] + [0, s.q[n]], s.alvo[n][:20], s.sobr - [0, s.sobe[n]]])
        r = RBFInterpolator(dst, org - dst, kernel='thin_plate_spline', smoothing=20.)(s.grade).reshape(*s.forma, 2) * s.peso_grade
        return cv2.warpAffine(r.astype(np.float32), np.float32([[8, 0, 0], [0, 8, 0]]), (CW, CH), flags=cv2.INTER_LINEAR)

    def _fecha_olhos(s, my, v):
        for cima, baixo in (OLHO_E, OLHO_D):
            S, I = s.p[cima], s.p[baixo]
            a, b = int(S[:, 0].min()), int(S[:, 0].max())
            X = xx[0, a:b + 1]
            i = np.argsort(S[:, 0])
            u = np.interp(X, S[i, 0], S[i, 1]) - 1
            i = np.argsort(I[:, 0])
            l = np.interp(X, I[i, 0], I[i, 1]) + .5
            topo = u - 34 * U
            y0, y1 = int(topo.min()), int(l.max()) + 2
            Y = yy[y0:y1, a:b + 1]
            un = u + (np.maximum(l - u, .5) - .5).clip(0) * v
            src = np.where(Y < un, topo + (Y - topo) * (u - topo) / (un - topo), u + (Y - un) * (l - u) / np.maximum(l - un, .5))
            my[y0:y1, a:b + 1] += (np.where((Y < topo) | (Y > l), Y, src) - Y).astype(np.float32)

    def _recorte(s, j):
        j = int(np.clip(j, 0, len(s.pos) - 2))
        return cv2.imdecode(np.asarray(s.bocas[s.pos[j]:s.pos[j + 1]]), cv2.IMREAD_COLOR)

    def _boca(s, n):
        """Recorte da boca; nas emendas mistura os dois lados seguindo o movimento."""
        o = s.o
        k = min(s.corte, key=lambda c: abs(c - .5 - n), default=-99)
        if not k - 1 <= n <= k:
            return s._recorte(o[n])
        t = .33 if n == k - 1 else .67
        a, b = s._recorte(o[k - 1] + n - k + 1), s._recorte(o[k] + n - k)
        h, w = a.shape[:2]
        f = cv2.DISOpticalFlow_create(1).calc(cv2.cvtColor(a, 6), cv2.cvtColor(b, 6), None)
        X, Y = xx[:h, :w], yy[:h, :w]
        r = lambda i, k: cv2.remap(i, X + f[..., 0] * k, Y + f[..., 1] * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(r(a, -t), 1 - t, r(b, 1 - t), t, 0)

    def quadro(s, n):
        """Imagem e máscara da pessoa no quadro n, na tela interna."""
        p, q = s.p, s.q[n]
        f = s._campo(n)
        mx, my = xx + f[..., 0], yy + f[..., 1]
        if s.pisca[n] > 0:
            s._fecha_olhos(my, s.pisca[n])
        R = cv2.remap(s.base, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        b = s._boca(n)
        h, w = b.shape[:2]
        O = np.array([s.x0, s.y0])
        J = (slice(s.y0, s.y0 + h), slice(s.x0, s.x0 + w))

        x = lambda i, dx=0, dy=0: p[i] + [dx * U, dy * U] - O
        d = q / U
        area = np.array([x(2, 0, 16), x(327, 8, 20), x(426, 6, 6), x(434, -6, 0), x(430, 8, d * .6), x(394, 0, d * .8),
                         x(379, -6, d - 14), x(152, 0, d - 26), x(150, 6, d - 14), x(169, 0, d * .8), x(210, -8, d * .6),
                         x(214, 6, 0), x(206, -6, 6), x(98, -8, 20)], np.float32)
        m = poli(cv2.convexHull(area)[:, 0], h, w, d=-3, s=4.5)

        # iguala a cor do recorte à do rosto parado, medindo só na borda
        lb, lj = lab(b), lab(cv2.remap(s.real, mx[J], my[J], cv2.INTER_LINEAR))
        borda = ((m > .05) & (m < .5)).astype(np.float32)
        g = lambda i: cv2.GaussianBlur(i, (0, 0), 22)
        lb += np.clip((g(lj * borda[..., None]) - g(lb * borda[..., None])) / (g(borda)[..., None] + 1e-3), -14, 14) * np.clip(lb[..., :1] / 40, 0, 1)
        ml = poli(s.lab[n][:20] - O, h, w, s=1) * (1 - poli(s.lab[n][20:] - O, h, w, s=.8))
        v = ml > .8
        if v.sum() > 20:
            lb += ml[..., None] * np.clip(s.cor_labio - lb[v].mean(0), -5, 5) * .7
        b = bgr(lb)
        b = cv2.addWeighted(b, 1.35, cv2.GaussianBlur(b, (0, 0), .9), -.35, 0)
        if s.ilustrado:
            b = ilustra(b, None, .55)
        m = m[..., None]
        R[J] = (R[J] * (1 - m) + b * m).astype(np.uint8)

        # balanço da cabeça, com os ombros quase parados
        t = np.deg2rad(s.giro[n]) * s.peso_cabeca
        cx, cy = p[152] + [0, 130 * U]
        ux, uy = xx - cx - s.dx[n] * s.peso_cabeca, yy - cy - s.dy[n] * s.peso_cabeca
        X, Y = (cx + ux + uy * t).astype(np.float32), (cy + uy - ux * t).astype(np.float32)
        r = lambda i, k: cv2.remap(i, X, Y, k, borderMode=cv2.BORDER_REPLICATE)
        return r(R, cv2.INTER_CUBIC), r(s.pessoa, cv2.INTER_LINEAR)
