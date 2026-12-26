"""Cria o seu sub clone a partir de uma gravação sua, uma única vez.

python preparar.py gravacao.mp4 meu-clone --autorizo [--base SEGUNDO] [--auditar]

--autorizo   confirma que o rosto e a voz são seus, ou que a pessoa autorizou por escrito
--base S     usa o quadro do segundo S como rosto parado (sem isso, é escolhido sozinho)
--auditar    mede a qualidade da boca com um trecho da gravação que o método não viu
"""
import argparse
import os
import subprocess

import cv2
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from subclone import comum as C
from subclone.escolha import escolhe, medidas, treina
from subclone.som import mfcc, whisper

MAXIMO = 240  # segundos de gravação aproveitados
RECORTE = (300, 260)  # largura e altura do recorte da boca


def le_video(arq):
    import json
    s = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-of', 'json', arq],
                                  capture_output=True, text=True, check=True).stdout)['streams'][0]
    w, h = s['width'], s['height']
    giro = next((abs(int(d['rotation'])) for d in s.get('side_data_list', []) if 'rotation' in d), 0)
    if giro in (90, 270):
        w, h = h, w
    e = min(1, 1280 / max(w, h))
    w, h = int(w * e) // 2 * 2, int(h * e) // 2 * 2
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-t', str(MAXIMO), '-i', arq, '-vf', f'fps={C.FPS},scale={w}:{h}',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def pose(L):
    """Giro para o lado, para cima/baixo e abertura dos olhos, em relação à distância entre os olhos."""
    a, b = L[:, 33], L[:, 263]
    e = np.linalg.norm(b - a, axis=1)
    ux = (b - a) / e[:, None]
    uy = np.stack([-ux[:, 1], ux[:, 0]], 1)
    v = L[:, 1] - (a + b) / 2
    olho = (np.linalg.norm(L[:, 159] - L[:, 145], axis=1) + np.linalg.norm(L[:, 386] - L[:, 374], axis=1)) / 2 / e
    boca = np.linalg.norm(L[:, 14] - L[:, 13], axis=1) / e
    return (v * ux).sum(1) / e, (v * uy).sum(1) / e, olho, boca, e


def sincronia(L, voz, n):
    """Atraso da imagem em relação ao som, em quadros (a + b*t). Celular e aplicativos costumam criar esse desvio."""
    x, _ = sf.read(voz)
    x = np.pad(x, (0, max(0, n * 640 - len(x))))[:n * 640].reshape(n, 640)
    e = np.log(np.sqrt((x ** 2).mean(1)) + 1e-3)
    o = pose(L)[3]
    JAN = 12 * C.FPS
    inis = range(0, max(n - JAN, 0) + 1, JAN)
    S = np.arange(-15, 16)
    R = np.zeros((len(inis), len(S)))
    for i, a in enumerate(inis):
        for j, s in enumerate(S):
            t = np.arange(a, min(a + JAN, n))
            t = t[(t + s >= 0) & (t + s < n)]
            q = o[t + s]
            m = ~np.isnan(q)
            if m.sum() > 100:
                R[i, j] = np.corrcoef(q[m], e[t][m])[0, 1]
    meio = (np.array(inis) + JAN / 2) / n
    zero = R[:, 15].sum()
    melhor = (zero, 0., 0.)
    for a in np.arange(-10, 10.5, .5):
        for b in np.arange(-10, 10.5, .5):
            lag = a + b * meio
            if abs(lag).max() <= 15:
                r = sum(np.interp(l, S, R[i]) for i, l in enumerate(lag))
                if r > melhor[0]:
                    melhor = (r, a, b)
    r, a, b = melhor
    if r - zero < .03 * len(R):  # ganho pequeno: confia no arquivo
        a = b = 0.
    return a + b * np.arange(n) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gravacao')
    ap.add_argument('saida')
    ap.add_argument('--autorizo', action='store_true')
    ap.add_argument('--base', type=float)
    ap.add_argument('--auditar', action='store_true')
    a = ap.parse_args()
    if not a.autorizo:
        C.sair('use --autorizo para confirmar que o rosto e a voz são seus, ou que você tem autorização por escrito.')
    os.makedirs(a.saida, exist_ok=True)
    voz = os.path.join(a.saida, 'gravacao16.wav')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-t', str(MAXIMO), '-i', a.gravacao, '-vn', '-af', 'aresample=async=1000:first_pts=0', '-ac', '1', '-ar', '16000', voz], check=True)

    # 1. acha o rosto em cada quadro
    acha, L, nit = C.detector(), [], []
    for f in le_video(a.gravacao):
        p = acha(f)
        L.append(np.full((468, 2), np.nan, np.float32) if p is None else p)
        if p is None:
            nit.append(0)
        else:
            x0, y0 = np.maximum(p.min(0), 0).astype(int)
            x1, y1 = p.max(0).astype(int)
            g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY) if y1 > y0 and x1 > x0 else np.zeros((9, 9), np.uint8)
            nit.append(cv2.Laplacian(g, cv2.CV_32F).var())
        if len(L) % 500 == 0:
            print(len(L) // C.FPS, 's lidos', flush=True)
    L, nit = np.array(L), np.array(nit)
    n = len(L)
    tem = ~np.isnan(L[:, 0, 0])
    if tem.sum() < 20 * C.FPS:
        C.sair('achei o rosto em menos de 20 s da gravação. Grave de 1 a 3 minutos, de frente, com boa luz.')

    # 2. fica com os quadros na mesma posição de cabeça
    lado, cima, olho, boca, dist = pose(np.where(np.isnan(L), 0, L) + np.where(np.isnan(L), np.arange(468)[None, :, None], 0))
    ml, mc = np.median(lado[tem]), np.median(cima[tem])
    ok = tem & (abs(lado - ml) < .11) & (abs(cima - mc) < .10)
    ok &= np.r_[True, np.linalg.norm(np.diff(L[:, 1], axis=0), axis=1) < .25 * dist[1:]]  # corte de cena
    if ok.sum() < 20 * C.FPS:
        C.sair('a cabeça mexe demais. Grave olhando para a câmera, com o celular apoiado.')

    # 3. escolhe o rosto parado: olhos abertos, boca fechada, imagem nítida, posição mais comum
    if a.base is not None:
        base = int(a.base * C.FPS)
        if base >= n or not tem[base]:
            C.sair('não há rosto no segundo indicado em --base.')
    else:
        parado = np.r_[9., np.linalg.norm(np.diff(np.nan_to_num(L[:, 1]), axis=0), axis=1)] / dist
        nota = (abs(lado - ml) + abs(cima - mc)) * 6 + np.clip(boca - .012, 0, 1) * 14 + np.clip(np.percentile(olho[ok], 70) - olho, 0, 1) * 25
        nota += parado * 8 - np.log(nit + 1) * .25
        nota += np.clip(.6 * dist - np.nan_to_num(L[:, 10, 1]), 0, None) / dist * 10  # cabelo cortado no alto da imagem
        nota[~ok] = 1e9
        base = int(nota.argmin())
    quadro = None
    for i, f in enumerate(le_video(a.gravacao)):
        if i == base:
            quadro = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    alvo = np.array([[C.CENTRO_OLHOS[0] - C.OLHOS / 2, C.CENTRO_OLHOS[1]], [C.CENTRO_OLHOS[0] + C.OLHOS / 2, C.CENTRO_OLHOS[1]]])
    M = C.semelhanca(L[base][[33, 263]].astype(float), alvo)
    p = C.aplica(M, L[base])
    val = cv2.warpAffine(np.full(quadro.shape[:2], 255, np.uint8), M, (C.CW, C.CH))
    rosto = cv2.warpAffine(quadro, M, (C.CW, C.CH), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    pessoa = cv2.warpAffine(C.recorta_pessoa(quadro), M, (C.CW, C.CH), borderMode=cv2.BORDER_REPLICATE)

    # 4. alinha todas as bocas ao rosto parado (a cabeça para, só a fala se mexe)
    idx = np.flatnonzero(ok)
    seguinte = np.r_[np.diff(idx) == 1, False]
    Ls = np.empty((len(idx), 468, 2), np.float32)
    ini = 0
    for f in np.flatnonzero(~seguinte):
        Ls[ini:f + 1] = gaussian_filter1d(L[idx[ini:f + 1]], .8, axis=0, mode='nearest')
        ini = f + 1
    x0, y0 = int(p[0, 0]) - RECORTE[0] // 2, int(p[2, 1]) - 20
    T, Ms = np.empty_like(Ls), {}
    for j, l in enumerate(Ls):
        A = C.semelhanca(l[C.FIXOS].astype(float), p[C.FIXOS].astype(float))
        A[:, 2] += p[[2, 164]].mean(0) - C.aplica(A, l[[2, 164]]).mean(0)
        T[j] = C.aplica(A, l)
        B = A.copy()
        B[:, 2] -= (x0, y0)
        Ms[idx[j]] = B
    pos = [0]
    with open(os.path.join(a.saida, 'bocas.bin'), 'wb') as g:
        for i, f in enumerate(le_video(a.gravacao)):
            if i in Ms:
                r = cv2.warpAffine(f, Ms[i], RECORTE, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                pos.append(pos[-1] + g.write(cv2.imencode('.jpg', cv2.cvtColor(r, cv2.COLOR_RGB2BGR), [1, 94])[1].tobytes()))

    # 5. aprende a relação entre som e boca
    print('aprendendo a sua fala ...', flush=True)
    Y = (T[:, C.BOCA] - p[C.FIXOS].mean(0)).reshape(len(T), -1) * (276 / C.OLHOS)
    lag = sincronia(L, voz, n)
    if lag.any():
        print(f'som e imagem estavam desencontrados ({lag[0] / C.FPS:+.2f} s no começo, {lag[-1] / C.FPS:+.2f} s no fim); corrigido.')
    ia = np.clip(np.round(idx - lag[idx]).astype(int), 0, n - 1)
    Xw, Xm = whisper(voz, n)[ia], mfcc(voz, n)[ia]
    if a.auditar:
        k = min(12 * C.FPS, len(idx) // 5)
        treino = np.arange(len(idx)) < len(idx) - k - C.FPS
        o = escolhe(treina(Xw[treino], Xm[treino], Y[treino]), Xw[-k:], Xm[-k:], seguinte[treino])
        r, q = medidas(Y[-k:]), medidas(Y[treino][o])
        print('AUDITORIA (1,00 = igual à gravação real):',
              *[f'{nome} {np.corrcoef(r[:, i], q[:, i])[0, 1]:.2f}' for i, nome in enumerate(('abertura', 'largura', 'queixo'))])
    R = treina(Xw, Xm, Y)
    np.savez(os.path.join(a.saida, 'clone.npz'), p=p, rosto=rosto, pessoa=pessoa, valido=val, canto=(x0, y0), pos=pos,
             seguinte=seguinte, labio=T[:, C.LABIO + C.DENTRO], queixo=T[:, C.QUEIXO], **{'R_' + k: v for k, v in R.items()})
    os.remove(voz)
    cv2.imwrite(os.path.join(a.saida, 'confira.jpg'), np.hstack([rosto, (rosto * pessoa[..., None]).astype(np.uint8)]))
    print(f'PRONTO: {a.saida} com {len(idx) / C.FPS:.0f} s de fala aproveitados de {n / C.FPS:.0f} s; rosto parado em {base / C.FPS:.2f} s.')
    print('Abra confira.jpg. Se os olhos ou a boca saíram ruins, rode de novo com --base e outro segundo.')
    if len(idx) < 45 * C.FPS:
        print('AVISO: menos de 45 s aproveitados. Com 2 minutos a boca fica melhor.')


if __name__ == '__main__':
    main()
