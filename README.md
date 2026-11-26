# Digitalização com IA local

Projeto final da disciplina de Inteligência Artificial (FATEC Mogi Mirim).

Transforma livros de atas de portaria manuscritos, já digitalizados em PDF, em **dados estruturados**: data, vigilante, de quem recebeu e para quem passou o serviço, horário da passagem e ocorrências classificadas. Também compara a leitura de documentos impressos.

Os documentos têm dados pessoais, então **nenhuma informação sai da máquina** (LGPD). Toda a IA roda localmente via [Ollama](https://ollama.com), sem APIs na nuvem.

## Onde está a IA

| Etapa | Técnica | Arquivo |
|---|---|---|
| Correção de inclinação, página em branco, nitidez | Visão computacional (OpenCV) | `src/processar.py` |
| Transcrição do manuscrito | Modelo de visão-linguagem **Qwen2.5-VL 3B** (IA generativa multimodal) | `src/processar.py` |
| Leitura da data por recorte do topo | OpenCV + Qwen2.5-VL | `src/processar.py` |
| Extração dos campos e classificação das ocorrências | NLP com LLM (saída em JSON com schema) | `src/processar.py` |
| Validação | Regex de data, calendário, sequência entre páginas | `src/processar.py`, `src/app.py` |
| Identificação dos vigilantes | Resolução de entidades (similaridade de texto + RE) | `src/app.py` |
| Baseline | OCR clássico (Tesseract) | `src/processar.py` |

## Estrutura

```
digitalizacao_com_ia/
├── src/
│   ├── processar.py                # pipeline de IA (roda em lote, salva JSON por página)
│   ├── app.py                      # interface Streamlit (visualização e avaliação)
│   └── gerar_gabarito_impressos.py # gabarito dos impressos a partir do texto digital do PDF
├── atas/          # PDFs das atas: AAAA/AAAA-MM_empresa.pdf
├── impressos/     # PDFs de documentos impressos
├── gabaritos/     # atas/ (gabarito.csv, vigilantes.csv, transcricoes/) e impressos/
└── saidas/        # atas/ e impressos/: resultados (JSON), imagens, páginas
```

As pastas `atas/`, `impressos/`, `gabaritos/` e `saidas/` contêm dados pessoais e **não são versionadas**. As pastas `*_exemplo/` têm a mesma estrutura, com dados fictícios, e mostram o formato de cada arquivo. Para testar só a interface com o exemplo:

```bash
cp -r saidas_exemplo saidas && cp -r gabaritos_exemplo gabaritos
streamlit run src/app.py
```

## Como executar

Pré-requisitos (Ubuntu):

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5vl:3b
sudo apt install tesseract-ocr tesseract-ocr-por poppler-utils python3-venv

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Processamento (demorado: cerca de 4 min por página em CPU, retomável):

```bash
python src/gerar_gabarito_impressos.py
python src/processar.py impressos
python src/processar.py atas
```

Interface:

```bash
streamlit run src/app.py
```

### Formato dos gabaritos

- `gabaritos/atas/gabarito.csv`: `pagina,data,vigilante_re,recebeu_de_re,passou_para_re,qtd_ocorrencias`
- `gabaritos/atas/vigilantes.csv`: `re,nome` (cadastro usado na resolução de entidades)
- `gabaritos/atas/transcricoes/<pdf>_pNNN.txt`: transcrição manual, usada para o CER
- `gabaritos/impressos/<pdf>_pNNN.txt`: gerado por `gerar_gabarito_impressos.py`

## Resultados

Hardware: notebook i7-1355U, 16 GB RAM, sem GPU.

| | Manuscrito (atas) | Impresso (portarias) |
|---|---|---|
| CER Qwen2.5-VL | 27% | 1,3% |
| CER Tesseract | 82% | 12,4% |
| Tempo/página Qwen | ~5 min | ~3 min |
| Tempo/página Tesseract | ~1 s | ~2 s |

CER (Character Error Rate) = distância de edição entre a transcrição e o gabarito ÷ tamanho do gabarito. Acurácia dos campos nas 36 páginas das atas (gabarito manual):

| Campo | IA pura | IA + regras de consistência |
|---|---|---|
| Data | 83% | 100% |
| Vigilante | 50% | 78% |
| Recebeu de | 36% | 75% |
| Passou para | 64% | 81% |
| Tem ocorrência? | 69% | 69% |

As regras usam a estrutura do livro: as datas seguem em ordem (duas páginas por dia) e a passagem de serviço é encadeada (quem passa numa página recebe na seguinte), então cada vigilante é decidido por votação entre três leituras independentes.

## Limitações e próximos passos

- Na CPU, o processamento é lento (~4 min/página). Com GPU, cairia para segundos.
- Erros de leitura em títulos de seção podem fazer perder ocorrências. Próximo passo: recortar a seção 06 por visão computacional, como já é feito com a data.
- Tabelas são difíceis para os dois métodos, porque a ordem de leitura das células varia.
- O gabarito é pequeno (conferência manual).
