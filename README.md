# Sub clone grátis

Faça vídeos verticais com o **seu próprio rosto falando**, a partir de uma gravação só, sem placa de vídeo e sem pagar por geração.

Você grava uma vez, de 1 a 3 minutos, olhando para a câmera. Depois, para cada áudio novo, o programa escolhe na sua gravação as bocas que combinam com cada som e monta o vídeo: cenas de apoio em tela cheia, você em um quadro pequeno e legendas grandes.

> **Use só com o seu rosto e a sua voz, ou com autorização por escrito da pessoa.** Não use para se passar por alguém, enganar ou aplicar golpes. Avise que o vídeo tem um clone feito com IA: o quadro já sai com esse aviso, e as redes sociais também têm uma opção para marcar conteúdo de IA.

## O que esperar

- Funciona bem **pequeno** e em **parte do vídeo**. Em tela cheia, os defeitos aparecem.
- A boca fica parecida, não perfeita. Em três trechos de teste que o programa não tinha visto, a semelhança da abertura da boca com a gravação real foi de 0,73 em média (1,00 seria igual). A largura da boca ficou em 0,36, bem mais fraca. Isso com 2 minutos de fala aproveitados; com só 31 segundos, a abertura caiu para 0,40.
- A cabeça e o corpo só balançam de leve. Mãos e cenas novas não são geradas.
- Óculos podem se deformar nas piscadas.
- O programa não cria a voz. Use a sua, gravada, ou uma ferramenta de voz cuja licença permita o seu uso.

## Instalar

Precisa de Python 3.12 ou mais novo e do [ffmpeg](https://ffmpeg.org/download.html).

```bash
pip install -r requirements.txt
```

No Linux sem interface gráfica, instale também `libegl1` e `libgles2`. Na primeira vez, o programa baixa os modelos das fontes oficiais (cerca de 1 GB). Foi testado em Linux; em Windows e Mac ainda não.

## 1. Grave

- De 1 a 3 minutos, falando normalmente, com frases variadas.
- Celular apoiado, na altura dos olhos, olhando para a câmera, com a cabeça e os ombros inteiros na imagem.
- Luz de frente, fundo simples, sem mão passando na frente do rosto.
- Um só plano, sem cortes, sem música e sem legenda na imagem.
- Use o arquivo original do celular. Aplicativos de mensagem comprimem e podem desencontrar som e imagem (o programa tenta corrigir).

## 2. Crie o seu clone (uma vez)

```bash
python preparar.py gravacao.mp4 meu-clone --autorizo --auditar
```

Abra `meu-clone/confira.jpg`. Se os olhos ou a boca saíram ruins, escolha outro momento da gravação com `--base 42` (segundos).

## 3. Faça um vídeo

Descreva as cenas em um arquivo como [`exemplo/cenas.json`](exemplo/cenas.json):

| Campo | O que é |
|---|---|
| `inicio`, `fim` | tempo da cena, em segundos |
| `video` | vídeo ou imagem de apoio (caminho a partir do arquivo de cenas) |
| `clone` | `fundo` (como foi gravado), `preto`, `cinza`, `amarelo` (desenho) ou `null` (sem o clone) |
| `lado` | `esquerda` ou `direita` |
| `video_inicio`, `foco`, `brilho` | opcionais: ponto de partida, centro do corte (0 a 1) e luz da cena |

```bash
python fazer.py meu-clone voz.wav cenas.json teste.mp4 --folha   # só uma imagem, para conferir
python fazer.py meu-clone voz.wav cenas.json video.mp4
```

As legendas saem sozinhas. Corrija o arquivo `.legendas.json` e passe com `--legendas`. Em um computador de 4 núcleos, 7 segundos de vídeo levaram 24 segundos.

## Usar com o Claude

Este repositório também é uma skill: o [`SKILL.md`](SKILL.md) ensina o Claude a seguir o processo.

## Cuide do seu clone

A pasta criada no passo 2 contém o seu rosto. Não a publique nem mande para outras pessoas. O `.gitignore` já bloqueia esses arquivos.

## Licenças

O código é [MIT](LICENSE). Os modelos e a fonte não estão aqui; são baixados das fontes oficiais, cada um com a sua licença: veja [TERCEIROS.md](TERCEIROS.md).
