"""Vídeo final: cenas de apoio em tela cheia, sub clone em um quadro pequeno e legendas."""
import functools
import json
import subprocess
import sys

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from .comum import CENTRO_OLHOS, FPS, modelo
from .rosto import Clone

W, H = 1080, 1920
QW, QH, QY = 400, 540, 1050  # quadro pequeno, acima dos botões do Instagram
AMARELO, BRANCO = (30, 200, 255), (255, 255, 255)
VISUAIS = ('fundo', 'preto', 'cinza', 'amarelo')


def moldura(w, h, r):
    m = Image.new('L', (w * 2, h * 2))
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), r * 2, fill=255)
    return np.array(m.resize((w, h), Image.LANCZOS), np.float32) / 255


def mistura(tela, img, al, x, y):
    h, w = al.shape[:2]
    r = tela[y:y + h, x:x + w]
    al = al[..., None]
    r[:] = (r * (1 - al) + img * al).astype(np.uint8)


class Montagem:
    def __init__(s, clone, voz, cenas, legendas, selo=True):
        s.pasta, s.voz, s.selo = clone, voz, selo
        s.cenas = json.load(open(cenas, encoding='utf8'))
        s.leg = json.load(open(legendas, encoding='utf8'))
        s.tl = np.array([l[2] for l in s.leg])
        s.n = int(np.ceil(sf.info(voz).duration * FPS))
        s.clones, s.lido = {}, {}
        s.m = moldura(QW, QH, 26)
        s.borda = (s.m - cv2.erode(s.m, np.ones((7, 7)), borderType=cv2.BORDER_CONSTANT, borderValue=0))[..., None]
        s.sombra = cv2.GaussianBlur(cv2.copyMakeBorder(s.m, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=0), (0, 0), 18) * .6

    # ---- cenas de apoio
    @functools.lru_cache(None)
    def _abre(s, v):
        c = cv2.VideoCapture(v)
        return c, c.get(cv2.CAP_PROP_FPS), c.get(cv2.CAP_PROP_FRAME_COUNT)

    def _apoio(s, v, t):
        if v.lower().endswith(('.jpg', '.jpeg', '.png')):
            if v not in s.lido:
                s.lido[v] = [0, cv2.imread(v)]
            return s.lido[v][1]
        c, fps, tot = s._abre(v)
        k = int(min(t * fps, tot - 4))
        a = s.lido.get(v)
        if a is None or k < a[0] or k > a[0] + 90:
            c.set(cv2.CAP_PROP_POS_FRAMES, k)
            s.lido[v] = a = [k, c.read()[1]]
        while a[0] < k:
            ok, f = c.read()
            if not ok:
                break
            a[:] = [a[0] + 1, f]
        return a[1]

    def _cobre(s, f, foco, z):
        h, w = f.shape[:2]
        k = max(W / w, H / h) * z
        cx = np.clip(foco * w, W / 2 / k, w - W / 2 / k)
        return cv2.warpAffine(f, np.float32([[k, 0, W / 2 - cx * k], [0, k, H / 2 - h / 2 * k]]), (W, H),
                              flags=cv2.INTER_LINEAR if k > 1 else cv2.INTER_AREA)

    # ---- legendas
    @functools.lru_cache(64)
    def _legenda(s, i):
        im = Image.new('RGBA', (W, 300))
        d = ImageDraw.Draw(im)
        for k, (txt, cor) in enumerate([(a, c) for a, c in ((s.leg[i][0], BRANCO), (s.leg[i][1], AMARELO)) if a]):
            t = 124
            while d.textlength(txt, font=ImageFont.truetype(modelo('Barlow.ttf'), t)) > W - 110:
                t -= 4
            d.text((W / 2, 80 + k * 124), txt, font=ImageFont.truetype(modelo('Barlow.ttf'), t), fill=cor + (255,),
                   anchor='mm', stroke_width=8, stroke_fill=(0, 0, 0, 255))
        a = np.array(im)
        return a[..., :3].astype(np.float32), a[..., 3] / 255.

    @functools.cached_property
    def _texto_selo(s):
        im = Image.new('L', (QW, 40))
        ImageDraw.Draw(im).text((QW / 2, 20), 'clone feito com IA', font=ImageFont.truetype(modelo('Barlow.ttf'), 24), fill=255, anchor='mm')
        return np.array(im, np.float32)[..., None] / 255

    # ---- quadro do sub clone
    @functools.cached_property
    def _enquadra(s):
        """Escala e posição: rosto discreto, sem mostrar onde a gravação acaba."""
        c = s._clone('preto')
        ys, xs = np.where(c.valido > 250)
        ex, ey = CENTRO_OLHOS
        k, oy = .42, QH * .36
        if (ys.max() - ey) * k < QH - oy + 8:
            k = min((QH - oy + 8) / max(ys.max() - ey, 1), .75)
        return k, np.float32([[k, 0, QW / 2 - ex * k], [0, k, oy - ey * k]]), xs.min(), xs.max(), ys.max()

    def _clone(s, visual):
        il = visual == 'amarelo'
        if il not in s.clones:
            s.clones[il] = Clone(s.pasta, s.voz, il)
        return s.clones[il]

    def _caixa(s, n, visual):
        c = s._clone(visual)
        im, al = c.quadro(n)
        k, M, x0, x1, y1 = s._enquadra
        reduz = lambda i, b: cv2.warpAffine(cv2.GaussianBlur(i, (0, 0), .7), M, (QW, QH), flags=cv2.INTER_LINEAR, borderMode=b)
        gy, gx = np.mgrid[0:QH, 0:QW].astype(np.float32)
        r = reduz(im, cv2.BORDER_REPLICATE).astype(np.float32)
        if visual != 'fundo':
            a = reduz(al, cv2.BORDER_CONSTANT)
            if visual == 'preto':
                a *= np.clip((QH - gy) / 60, 0, 1)
                b = np.full((QH, QW, 3), 6, np.float32)
            elif visual == 'cinza':
                q = np.exp(-((gx - QW * .5) ** 2 + (gy - QH * .36) ** 2) / 2 / 210 ** 2)
                b = np.stack([92 + 88 * q, 90 + 88 * q, 88 + 88 * q], 2)
            else:
                ang = np.arctan2(gy - QH * .4, gx - QW / 2) + n / FPS * .05
                R = np.hypot(gx - QW / 2, gy - QH * .4) / 400
                b = np.stack([22 + 0 * R, 185 - 80 * R, 252 - 70 * R], 2) * (1 - .11 * np.clip(np.sin(ang * 18) * 8 + .5, 0, 1))[..., None]
            # onde a gravação cortava o ombro, a imagem some aos poucos em vez de esticar
            e0, e1 = QW / 2 + (x0 - CENTRO_OLHOS[0]) * k, QW / 2 + (x1 - CENTRO_OLHOS[0]) * k
            a *= np.clip((gx - e0 - 2) / 24, 0, 1) if e0 > 0 else 1
            a *= np.clip((e1 - gx - 2) / 24, 0, 1) if e1 < QW else 1
            r = r * a[..., None] + b * (1 - a[..., None])
        if s.selo:
            f = np.clip((gy - QH + 56) / 30, 0, 1)[..., None] * .55
            r = r * (1 - f)
            t = s._texto_selo
            r[QH - 44:QH - 4] = r[QH - 44:QH - 4] * (1 - t) + 235 * t
        return r * (1 - s.borda) + np.array(BRANCO if visual == 'amarelo' else AMARELO) * s.borda

    # ---- tela inteira
    def quadro(s, n):
        t = n / FPS
        i = max((k for k, c in enumerate(s.cenas) if t >= c['inicio'] - .001), default=0)
        c, u = s.cenas[i], t - s.cenas[i]['inicio']
        visual = c.get('clone')
        f = s._cobre(s._apoio(c['video'], c.get('video_inicio', 0) + max(u, 0)), c.get('foco', .5), 1.03 + .02 * u)
        f = cv2.convertScaleAbs(f, alpha=c.get('brilho', .62 if visual else .85))
        if visual:
            im, al = s._caixa(n, visual), s.m
            if i:  # entra com um pequeno pulo
                z = 1 - .18 * np.exp(-u * 16) * np.cos(u * 20)
                M = np.float32([[z, 0, QW / 2 * (1 - z)], [0, z, QH / 2 * (1 - z)]])
                im, al = cv2.warpAffine(im.astype(np.float32), M, (QW, QH)), cv2.warpAffine(al, M, (QW, QH)) * min((u + .04) / .12, 1)
            x = W - QW - 64 if c.get('lado') == 'direita' else 64
            mistura(f, np.float32(0), s.sombra, x - 50, QY - 38)
            mistura(f, im, al, x, QY)
        if len(s.leg):
            j = max(np.searchsorted(s.tl, t + .04) - 1, 0)
            im, al = s._legenda(j)
            mistura(f, im, al * (np.clip((t - s.tl[j] + .08) / .1, 0, 1) if j else 1), 0, 700)
        return f


def main():
    """Uso interno: pasta voz cenas legendas selo saida.mp4 parte partes | ... saida.jpg --folha"""
    a = sys.argv[1:]
    cv2.setNumThreads(1)
    m = Montagem(*a[:4], selo=a[4] == '1')
    if a[6] == '--folha':
        d = m.n / FPS
        T = [(c['inicio'] + min(c['fim'], d)) / 2 for c in m.cenas if c['inicio'] < d]
        cv2.imwrite(a[5], np.hstack([cv2.resize(m.quadro(int(t * FPS)), (360, 640), interpolation=cv2.INTER_AREA) for t in T]))
        return
    i, k = int(a[6]), int(a[7])
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-threads', '1', '-c:v', 'libx264', '-preset', 'fast', '-crf', '17', '-pix_fmt', 'yuv420p', a[5]], stdin=subprocess.PIPE)
    for n in range(m.n * i // k, m.n * (i + 1) // k):
        p.stdin.write(cv2.cvtColor(m.quadro(n), cv2.COLOR_BGR2RGB).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit('o ffmpeg falhou')


if __name__ == '__main__':
    main()
