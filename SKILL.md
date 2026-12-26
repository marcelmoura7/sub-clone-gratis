---
name: sub-clone-gratis
description: Faz vídeos verticais com o próprio rosto da pessoa falando em um quadro pequeno, a partir de uma gravação dela e de um áudio novo, sem GPU nem geração paga. Use quando pedirem um clone, avatar ou sub clone grátis para Reels, TikTok ou Shorts.
---

# Sub clone grátis

Os comandos rodam na pasta desta skill. Se só este arquivo estiver disponível, peça o endereço do repositório de onde ele veio e baixe o restante.

## Antes de começar

- Confirme que o rosto e a voz são da própria pessoa, ou que há autorização por escrito. Sem isso, não faça. Só use `--autorizo` depois dessa confirmação.
- Não faça vídeos para se passar por outra pessoa. Mantenha o selo "clone feito com IA"; se pedirem para tirar, lembre de marcar o conteúdo como IA na rede social.
- Não publique nem envie a pasta do clone: ela contém o rosto da pessoa.

## Passos

1. Instale: `pip install -r requirements.txt` e ffmpeg (no Linux, também `libegl1 libgles2`).
2. Peça uma gravação de 1 a 3 minutos: de frente, cabeça e ombros inteiros na imagem, celular apoiado, luz de frente, sem cortes, sem música, arquivo original.
3. Crie o clone uma vez: `python preparar.py gravacao.mp4 meu-clone --autorizo --auditar`. Olhe `meu-clone/confira.jpg`: olhos abertos, boca fechada, contorno limpo. Se não, repita com `--base SEGUNDO`.
4. Leia a auditoria. Abertura perto de 0,7 é o esperado. Abaixo de 0,5, procure som e imagem desencontrados, música de fundo ou cabeça mexendo demais, e peça outra gravação.
5. Prepare a voz já na velocidade final. O programa não cria voz; se usar uma ferramenta de voz, confira se a licença permite o uso.
6. Escreva o `cenas.json` (modelo em `exemplo/`). Campos: `inicio`, `fim`, `video`, `clone` (`fundo`, `preto`, `cinza`, `amarelo` ou `null`), `lado`, `video_inicio`, `foco`, `brilho`.
7. Confira com `--folha`, veja a imagem e só depois faça o vídeo: `python fazer.py meu-clone voz.wav cenas.json video.mp4`.
8. Corrija as legendas em `video.legendas.json`, se preciso, e rode com `--legendas`.

## O que deixa bom

- Clone pequeno e em um quarto a metade do vídeo. Em tela cheia os defeitos aparecem.
- Comece com o clone na primeira frase, passe para as cenas de apoio e volte com ele no final.
- Troque a cena a cada 2 a 4 segundos, junto com o sentido da fala.
- Confira os quadros antes de entregar: boca, contorno do cabelo e legenda legível.
- Diga o que não foi verificado, como o som ou o movimento, se você só viu imagens paradas.
