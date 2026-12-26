"""Medidas, pontos do rosto, download dos modelos e detector de rosto."""
import atexit
import os
import sys
import tarfile
import urllib.request

import cv2
import numpy as np

FPS = 25
# Tela interna onde todo rosto é padronizado (distância entre os cantos externos dos olhos = OLHOS).
OLHOS = 208.0
CW, CH = 800, 960
CENTRO_OLHOS = (400.0, 328.0)
U = 0.5  # escala das medidas em pixels

# Pontos do rosto (numeração do MediaPipe Face Mesh)
FIXOS = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 234, 454, 127, 356, 10, 151, 9]
LABIO = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
DENTRO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
BOCA = LABIO + DENTRO + [152, 148, 377]
QUEIXO = [152, 148, 377, 176, 400, 149, 378, 150, 379, 136, 365]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

CACHE = os.path.join(os.path.expanduser('~'), '.cache', 'sub-clone')
MODELOS = {
    'rosto.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    'pessoa.tflite': 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
    'Barlow.ttf': 'https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-ExtraBold.ttf',
}
SHERPA = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'
WHISPER = 'sherpa-onnx-whisper-small'
PARAKEET = 'sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8'


def _baixa(url, destino):
    print('baixando', os.path.basename(url), '...', flush=True)
    urllib.request.urlretrieve(url, destino + '.parte')
    os.replace(destino + '.parte', destino)


def modelo(nome):
    """Caminho do modelo; baixa da fonte oficial na primeira vez."""
    os.makedirs(CACHE, exist_ok=True)
    c = os.path.join(CACHE, nome)
    if nome in MODELOS:
        if not os.path.exists(c):
            _baixa(MODELOS[nome], c)
    elif not os.path.isdir(c):
        pacote = c + '.tar.bz2'
        _baixa(SHERPA + nome + '.tar.bz2', pacote)
        with tarfile.open(pacote) as t:
            t.extractall(CACHE, filter='data')
        os.remove(pacote)
    return c


def detector():
    from mediapipe.tasks.python import BaseOptions, vision
    d = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=modelo('rosto.task'))))
    atexit.register(d.close)

    def acha(rgb):
        import mediapipe as mp
        r = d.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
        if not r:
            return None
        h, w = rgb.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in r[0]], np.float32)[:468]
    return acha


def recorta_pessoa(bgr):
    """Máscara 0..1 da pessoa."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    s = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=modelo('pessoa.tflite')), output_confidence_masks=True))
    atexit.register(s.close)
    r = s.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    m = 1 - np.squeeze(r.confidence_masks[0].numpy_view()).copy()
    m = cv2.resize(m, bgr.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    m = np.clip((cv2.GaussianBlur(m, (0, 0), 2.5) - .42) / .16, 0, 1)
    return cv2.GaussianBlur(m, (0, 0), .8).astype(np.float32)


def semelhanca(a, b):
    """Matriz 2x3 (giro, escala, deslocamento) que leva os pontos a para b."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    s = (A ** 2).sum()
    c = (A * B).sum() / s
    d = (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum() / s
    M = np.array([[c, -d], [d, c]])
    return np.c_[M, mb - M @ ma]


def aplica(M, p):
    return p @ M[:, :2].T + M[:, 2]


def poli(p, h=CH, w=CW, d=0, s=0):
    """Polígono preenchido 0..1; d dilata/encolhe e s suaviza a borda."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
    if d:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(d) + 1,) * 2)
        m = cv2.dilate(m, k) if d > 0 else cv2.erode(m, k)
    if s:
        m = cv2.GaussianBlur(m, (0, 0), s)
    return m.astype(np.float32) / 255


def sair(msg):
    sys.exit('ERRO: ' + msg)
