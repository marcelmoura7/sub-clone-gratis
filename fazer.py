"""Faz um vídeo novo com o seu sub clone, sem GPU e sem pagar geração.

python fazer.py meu-clone voz.wav cenas.json saida.mp4 [--legendas legendas.json | --sem-legendas] [--folha] [--sem-selo]

--folha      gera só uma imagem com um quadro de cada cena, para conferir antes
--sem-selo   tira o aviso "clone feito com IA" do quadro (avise de outra forma ao publicar)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

from subclone import comum as C
from subclone.montagem import VISUAIS


def transcreve(voz):
    """Palavras com o tempo de cada uma (Parakeet TDT 0.6b v3, da NVIDIA)."""
    import numpy as np
    import sherpa_onnx
    import soundfile as sf
    d = C.modelo(C.PARAKEET)
    r = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f'{d}/encoder.int8.onnx', decoder=f'{d}/decoder.int8.onnx', joiner=f'{d}/joiner.int8.onnx',
        tokens=f'{d}/tokens.txt', num_threads=min(os.cpu_count() or 2, 8), model_type='nemo_transducer')
    x, sr = sf.read(voz, dtype='float32')
    t = r.create_stream()
    t.accept_waveform(sr, np.r_[x, np.zeros(sr // 2, np.float32)])
    r.decode_stream(t)
    P = []
    for k, s in zip(t.result.tokens, t.result.timestamps):
        if k.startswith((' ', '▁')) or not P:
            P.append([k.strip(' ▁'), round(s, 2)])
        else:
            P[-1][0] += k
    return P


def em_linhas(P):
    """Blocos de até 4 palavras, em duas linhas."""
    blocos, b = [], []
    for i, (w, t) in enumerate(P):
        b.append((w, t))
        fecha = i + 1 < len(P) and P[i + 1][0][-1] in '.?!:,'
        if w[-1] in '.?!:,' or (len(b) >= 4 and not fecha) or i == len(P) - 1:
            ws = [a.strip('.,:').upper() for a, _ in b]
            k = 0
            if len(' '.join(ws)) > 11:
                k = min(range(len(ws)), key=lambda k: abs(len(' '.join(ws[:k])) - len(' '.join(ws[k:]))))
            blocos.append([' '.join(ws[:k]), ' '.join(ws[k:]), b[0][1]])
            b = []
    return blocos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ('clone', 'voz', 'cenas', 'saida'):
        ap.add_argument(a)
    ap.add_argument('--legendas')
    ap.add_argument('--sem-legendas', action='store_true')
    ap.add_argument('--folha', action='store_true')
    ap.add_argument('--sem-selo', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    if not os.path.exists(os.path.join(a.clone, 'clone.npz')):
        C.sair(f'"{a.clone}" não tem um sub clone. Rode preparar.py antes.')
    raiz = os.path.dirname(os.path.abspath(a.cenas))
    cenas = json.load(open(a.cenas, encoding='utf8'))
    for c in cenas:
        c['video'] = os.path.join(raiz, c['video'])
        if not os.path.exists(c['video']):
            C.sair('vídeo de apoio não encontrado: ' + c['video'])
        if c.get('clone') not in (None, *VISUAIS):
            C.sair(f"visual desconhecido: {c['clone']}. Use {', '.join(VISUAIS)} ou null.")
    C.modelo('Barlow.ttf')
    C.modelo(C.WHISPER)

    with tempfile.TemporaryDirectory() as tmp:
        f = lambda n: os.path.join(tmp, n)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', a.voz, '-ac', '1', '-ar', '16000', f('voz16.wav')], check=True)
        json.dump(cenas, open(f('cenas.json'), 'w', encoding='utf8'), ensure_ascii=False)
        if a.legendas:
            leg = json.load(open(a.legendas, encoding='utf8'))
        else:
            leg = [] if a.sem_legendas else em_linhas(transcreve(f('voz16.wav')))
            if leg:
                usadas = os.path.splitext(a.saida)[0] + '.legendas.json'
                json.dump(leg, open(usadas, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
                print('legendas em', usadas, '(corrija e use com --legendas)')
        json.dump(leg, open(f('legendas.json'), 'w', encoding='utf8'), ensure_ascii=False)

        base = [sys.executable, '-W', 'ignore', '-m', 'subclone.montagem', os.path.abspath(a.clone), f('voz16.wav'), f('cenas.json'),
                f('legendas.json'), '0' if a.sem_selo else '1']
        onde = os.path.dirname(os.path.abspath(__file__))
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        if a.folha:
            img = os.path.abspath(os.path.splitext(a.saida)[0] + '.jpg')
            subprocess.run(base + [img, '--folha'], cwd=onde, env=env, check=True)
            return print('FOLHA', img)
        n = min(os.cpu_count() or 2, 4)
        P = [subprocess.Popen(base + [f(f'p{i}.mp4'), str(i), str(n)], cwd=onde, env=env) for i in range(n)]
        if any([p.wait() for p in P]):
            C.sair('a montagem falhou; veja a mensagem acima.')
        with open(f('lista.txt'), 'w') as g:
            g.writelines(f'file p{i}.mp4\n' for i in range(n))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-i', f('lista.txt'), '-i', a.voz, '-map', '0:v', '-map', '1:a',
                        '-c:v', 'copy', '-af', 'loudnorm=I=-14:TP=-1.5', '-ar', '48000', '-c:a', 'aac', '-b:a', '192k',
                        '-metadata', 'comment=Contém clone de rosto feito com IA', '-movflags', '+faststart', a.saida], check=True)
    print(f'PRONTO {a.saida} em {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
