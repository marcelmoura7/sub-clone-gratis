"""Transforma a voz em números que descrevem o som de cada quadro do vídeo."""
import os

import numpy as np
import soundfile as sf
from scipy.fft import dct

from .comum import WHISPER, modelo

SR = 16000


def _filtros_mfcc(n=26, nf=512):
    m = lambda f: 2595 * np.log10(1 + f / 700)
    im = lambda x: 700 * (10 ** (x / 2595) - 1)
    b = np.floor((nf + 1) * im(np.linspace(m(80), m(7600), n + 2)) / SR).astype(int)
    M = np.zeros((n, nf // 2 + 1))
    for i in range(n):
        M[i, b[i]:b[i + 1]] = np.linspace(0, 1, max(b[i + 1] - b[i], 1), endpoint=False)
        M[i, b[i + 1]:b[i + 2]] = np.linspace(1, 0, max(b[i + 2] - b[i + 1], 1), endpoint=False)
    return M


def _filtros_whisper(n=80, nf=400):
    fs, ls = 200 / 3, np.log(6.4) / 27
    m = lambda f: np.where(f >= 1000, 15 + np.log(np.maximum(f, 1) / 1000) / ls, f / fs)
    im = lambda x: np.where(x >= 15, 1000 * np.exp(ls * (x - 15)), x * fs)
    p = im(np.linspace(0, m(np.array(8000.)), n + 2))
    f = np.fft.rfftfreq(nf, 1 / SR)
    M = [np.maximum(0, np.minimum((f - p[i]) / (p[i + 1] - p[i]), (p[i + 2] - f) / (p[i + 2] - p[i + 1])))
         * 2 / (p[i + 2] - p[i]) for i in range(n)]
    return np.array(M)


def le(arq):
    x, sr = sf.read(arq)
    assert sr == SR and x.ndim == 1, 'o áudio interno precisa ser mono, 16 kHz'
    return x / (np.sqrt((x[abs(x) > 1e-3] ** 2).mean()) + 1e-9) * .1


def mfcc(arq, n):
    """Timbre e volume em volta de cada um dos n quadros."""
    x = np.r_[np.zeros(800), le(arq), np.zeros(SR)]
    I = np.arange(int(n * 4 + 30)) * 160
    x = np.pad(x, (0, max(0, I[-1] + 400 - len(x))))
    S = np.lib.stride_tricks.sliding_window_view(x, 400)[I] * np.hanning(400)
    E = np.log(np.abs(np.fft.rfft(S, 512)) ** 2 @ _filtros_mfcc().T + 1e-3)
    e = np.log((S ** 2).sum(1) + 1e-3)
    c = dct(E, norm='ortho', axis=1)[:, 1:14]
    fala = e > np.log(.02)
    c = (c - c[fala].mean(0)) / (c[fala].std(0) + 1e-6)
    c[~fala] *= .3
    e = np.clip((e - np.percentile(e[fala], 90)) / 3, -2.5, .5)[:, None] * 2.2
    c = np.c_[c * np.r_[1, 1, 1, 1, 1, 1, .8, .8, .6, .6, .5, .5, .4], e]
    k = np.arange(n) * 4 + 6
    return np.concatenate([c[np.clip(k + d, 0, len(c) - 1)] * w
                           for d, w in ((-8, .45), (-4, .75), (0, 1), (4, .75), (8, .45))], 1).astype(np.float32)


def whisper(arq, n):
    """Representação da fala no codificador do Whisper, em janelas de 25 s com 2,5 s de contexto."""
    import onnxruntime as ort
    op = ort.SessionOptions()
    op.intra_op_num_threads = min(os.cpu_count() or 2, 8)
    E = ort.InferenceSession(os.path.join(modelo(WHISPER), 'small-encoder.int8.onnx'), op,
                             providers=['CPUExecutionProvider'])
    x, MF, J = le(arq), _filtros_whisper(), np.hanning(401)[:-1]
    t = (np.arange(n) + .5) / 25
    F = None
    for a in range(int(np.ceil(n / 625))):
        ini = max(a * 25 - 2.5, 0)
        y = np.zeros(480000)
        p = x[int(ini * SR):int(ini * SR) + 480000]
        y[:len(p)] = p
        z = np.pad(y, 200, mode='reflect')
        S = np.lib.stride_tricks.sliding_window_view(z, 400)[np.arange(3000) * 160] * J
        L = np.log10(np.maximum(abs(np.fft.rfft(S, axis=1)) ** 2 @ MF.T, 1e-10))
        L = ((np.maximum(L, L.max() - 8) + 4) / 4).T[None].astype(np.float32)
        o = E.run(None, {E.get_inputs()[0].name: L})[0]
        K = np.concatenate([o[0, 0], o[6, 0]], 1)
        q = np.flatnonzero((t >= a * 25) & (t < a * 25 + 25))
        if F is None:
            F = np.zeros((n, K.shape[1] * 3), np.float32)
        pos = (t[q] - ini) * 50 - .5

        def pega(d):
            u = np.clip(pos + d, 0, 1498.999)
            i = u.astype(int)
            f = (u - i)[:, None]
            return K[i] * (1 - f) + K[i + 1] * f
        F[q] = np.concatenate([pega(0), .7 * pega(-3), .7 * pega(3)], 1)
    return F
