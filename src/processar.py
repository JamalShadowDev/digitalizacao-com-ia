#!/usr/bin/env python3
"""
Processamento pós-scan das atas de portaria com IA 100% local.

Pipeline por página:
  1. PDF -> PNG (pdftoppm)
  2. Visão computacional (OpenCV): correção de inclinação, detecção de página
     em branco e medida de nitidez
  3. OCR clássico (Tesseract, baseline para comparação)
  4. IA local (Qwen2.5-VL via Ollama), em duas etapas:
     a) visão: transcrição do manuscrito (com corte automático de loops)
     b) texto: extração dos campos da ata (data, vigilantes, passagem,
        ocorrências classificadas); data por regex + validação com o arquivo
  5. Resultado salvo em JSON (um por página). Retomável: páginas já
     processadas são puladas.

Nenhum dado sai da máquina: o Ollama roda em localhost.

Uso (a partir da raiz do projeto):
  python src/processar.py atas                 # atas/      -> saidas/atas/
  python src/processar.py impressos            # impressos/ -> saidas/impressos/ (só transcrição)
  python src/processar.py atas --limite 2      # teste rápido
  python src/processar.py atas --reextrair     # refaz só a extração de campos
"""

import argparse
import base64
import json
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytesseract
import requests

RAIZ = Path(__file__).resolve().parent.parent
OLLAMA_URL = "http://localhost:11434/api/chat"

CATEGORIAS = [
    "manutencao",      # problemas de estrutura, equipamentos, retirada para conserto
    "chaves",          # retirada/devolução/guarda de chaves
    "entrega",         # correspondência, encomendas, materiais
    "visitante",       # entrada de pessoas externas, veículos
    "seguranca",       # alarme, porta aberta, situação suspeita, incidente
    "aviso",           # recado ou orientação deixada para o próximo turno
    "outro",
]

PROMPT_TRANSCRICAO = ("Transcreva todo o texto manuscrito desta página, linha por linha, em português, "
                      "começando pela linha da data no topo. Responda apenas com o texto.")

PROMPT_TRANSCRICAO_IMPRESSO = ("Transcreva todo o texto desta página, linha por linha, em português. "
                               "Responda apenas com o texto.")

PROMPT_DATA = "Qual é a data escrita nesta imagem? Responda apenas no formato DD/MM/AAAA."

# Etapa 2 (só texto): extrai os campos da transcrição.
PROMPT_EXTRACAO = """Abaixo está a transcrição (com erros de leitura) de uma página de um livro
de atas de portaria do mês {mes}/{ano}. As atas seguem sempre este modelo:
  data no topo
  01. Posto de serviço
  02. "Eu, NOME, RE nnn, recebi o serviço de NOME, RE nnn, do período das HH:MM às HH:MM"
  03. Escala de serviço
  04. Materiais carga do posto
  05. Supervisão
  06. Ocorrências
  07. Passagem de serviço: "passo o serviço para NOME, RE nnn, às HH:MM"

Extraia:
- "data": data do topo, DD/MM/AAAA
- "vigilante": o NOME que vem logo depois de "Eu" no item 02 (é uma pessoa, nunca o posto)
- "recebeu_de": o NOME que vem depois de "recebi o serviço de" no item 02
- "passou_para": para quem passou o serviço no item 07
- "horario_passagem": horário do item 07, HH:MM
- "sem_novidades": true somente se o item 06 disser "sem novidades" ou não tiver texto
- "ocorrencias": cada fato relatado no item 06, resumido em uma frase curta,
  com "categoria" sendo uma de: {categorias}

Corrija erros óbvios de leitura nos resumos. Se um campo não aparecer, use "".

TRANSCRIÇÃO:
{texto}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "data": {"type": "string"},
        "vigilante": {"type": "string"},
        "recebeu_de": {"type": "string"},
        "passou_para": {"type": "string"},
        "horario_passagem": {"type": "string"},
        "sem_novidades": {"type": "boolean"},
        "ocorrencias": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "descricao": {"type": "string"},
                    "categoria": {"type": "string", "enum": CATEGORIAS},
                },
                "required": ["descricao", "categoria"],
            },
        },
    },
    "required": ["data", "vigilante", "recebeu_de", "passou_para",
                 "horario_passagem", "sem_novidades", "ocorrencias"],
}


def data_por_regex(texto: str, ano: str, mes: str) -> str:
    """Procura uma data DD/MM/AAAA na transcrição, priorizando a do mês do arquivo."""
    achadas = re.findall(r"(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4})", texto)
    for d, m, a in achadas:
        if a == ano and int(m) == int(mes or 0):
            return f"{int(d):02d}/{int(m):02d}/{a}"
    return ""


def cortar_repeticao(texto: str, max_rep: int = 3) -> tuple[str, bool]:
    """Corta a transcrição quando o modelo entra em loop (mesma linha várias vezes)."""
    vistas: dict[str, int] = {}
    saida = []
    for linha in texto.splitlines():
        chave = re.sub(r"^\W*\d+\W*", "", linha).strip().lower()  # ignora numeração
        if chave:
            vistas[chave] = vistas.get(chave, 0) + 1
            if vistas[chave] > max_rep:
                return "\n".join(saida), True
        saida.append(linha)
    return texto, False


def validar_data(data: str, ano: str, mes: str) -> dict:
    """Regra de negócio: a data lida tem que bater com o mês/ano do arquivo."""
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", data.strip())
    if not m:
        return {"data_valida": False, "motivo": "data ausente ou fora do formato"}
    dia, mm, aaaa = int(m[1]), int(m[2]), m[3]
    try:
        date(int(aaaa), mm, dia)
    except ValueError:
        return {"data_valida": False, "motivo": "data inexistente no calendário"}
    if ano and mes and (aaaa != ano or mm != int(mes)):
        return {"data_valida": False, "motivo": f"diverge do arquivo ({mes}/{ano})"}
    return {"data_valida": True, "motivo": ""}


# ---------------------------------------------------------------------------
# Etapa 1: PDF -> imagens
# ---------------------------------------------------------------------------

def extrair_paginas(pdf: Path, destino: Path, dpi: int) -> list[Path]:
    """Converte o PDF em PNGs (uma vez só; reaproveita se já existir)."""
    destino.mkdir(parents=True, exist_ok=True)
    existentes = sorted(destino.glob("p-*.png"))
    if not existentes:
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-gray", "-png", str(pdf), str(destino / "p")],
            check=True,
        )
        existentes = sorted(destino.glob("p-*.png"))
    return existentes


def info_do_arquivo(pdf: Path) -> dict:
    """Extrai mês e empresa do nome no padrão AAAA-MM_nome_empresa.pdf."""
    m = re.match(r"(\d{4})-(\d{2})_(.+)", pdf.stem)
    if m:
        return {"ano": m[1], "mes": m[2], "empresa": m[3].replace("_", " ")}
    return {"ano": "", "mes": "", "empresa": pdf.stem}


# ---------------------------------------------------------------------------
# Etapa 2: visão computacional
# ---------------------------------------------------------------------------

def estimar_inclinacao(gray: np.ndarray) -> float:
    """
    Estima o ângulo de inclinação pelo perfil de projeção horizontal:
    gira a imagem binarizada em vários ângulos e escolhe aquele em que as
    linhas de texto ficam mais "alinhadas" (maior variação entre linhas).
    """
    escala = 800 / gray.shape[1]
    small = cv2.resize(gray, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    _, binaria = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binaria.shape
    centro = (w / 2, h / 2)

    melhor_angulo, melhor_score = 0.0, -1.0
    for angulo in np.arange(-5, 5.01, 0.25):
        M = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        girada = cv2.warpAffine(binaria, M, (w, h), flags=cv2.INTER_NEAREST)
        perfil = girada.sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(perfil) ** 2))
        if score > melhor_score:
            melhor_angulo, melhor_score = float(angulo), score
    return melhor_angulo


def girar(gray: np.ndarray, angulo: float) -> np.ndarray:
    if abs(angulo) < 0.01:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def analisar_qualidade(gray: np.ndarray) -> dict:
    """Mede tinta na página (detecta branco) e nitidez (variância do Laplaciano)."""
    tinta = float(np.mean(gray < 128))
    nitidez = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "tinta_pct": round(tinta * 100, 3),
        "em_branco": tinta < 0.003,
        "nitidez": round(nitidez, 1),
        "borrada": nitidez < 50,
    }


def preparar_para_modelo(gray: np.ndarray, lado_max: int) -> np.ndarray:
    """Reduz a imagem: menos pixels = menos tokens = bem mais rápido na CPU."""
    h, w = gray.shape
    escala = min(1.0, lado_max / max(h, w))
    if escala < 1.0:
        gray = cv2.resize(gray, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return gray


# ---------------------------------------------------------------------------
# Etapas 3 e 4: OCR clássico e modelo de visão local
# ---------------------------------------------------------------------------

def rodar_tesseract(gray: np.ndarray) -> dict:
    t0 = time.time()
    texto = pytesseract.image_to_string(gray, lang="por")
    return {"texto": texto.strip(), "tempo_s": round(time.time() - t0, 1)}


def chamar_ollama(modelo: str, prompt: str, imagem: Path | None = None,
                 schema: dict | None = None, num_predict: int = 600) -> tuple[str, float]:
    msg = {"role": "user", "content": prompt}
    if imagem:
        msg["images"] = [base64.b64encode(imagem.read_bytes()).decode()]
    payload = {
        "model": modelo,
        "messages": [msg],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 6144, "num_predict": num_predict,
                    "repeat_penalty": 1.1},
    }
    if schema:
        payload["format"] = schema
    t0 = time.time()
    r = requests.post(OLLAMA_URL, json=payload, timeout=1800)
    r.raise_for_status()
    return r.json()["message"]["content"], round(time.time() - t0, 1)


def ler_data_topo(img_path: Path, modelo: str, ano: str, mes: str) -> tuple[str, float]:
    """OpenCV recorta o topo da página (onde fica a data) e o modelo lê só ali."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    topo = img[: int(img.shape[0] * 0.18), :]
    topo_path = img_path.with_name(img_path.stem + "_topo.jpg")
    cv2.imwrite(str(topo_path), topo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    resposta, tempo = chamar_ollama(modelo, PROMPT_DATA, imagem=topo_path, num_predict=20)
    return data_por_regex(resposta, ano, mes) or resposta.strip()[:20], tempo


def transcrever(img_path: Path, modelo: str, impresso: bool = False) -> dict:
    """Etapa 1: modelo de visão transcreve a página em texto livre."""
    prompt = PROMPT_TRANSCRICAO_IMPRESSO if impresso else PROMPT_TRANSCRICAO
    texto, tempo = chamar_ollama(modelo, prompt, imagem=img_path,
                                 num_predict=1500 if impresso else 700)
    texto = re.sub(r"^\s*(aqui está|segue)[^\n]*:\s*\n", "", texto, flags=re.IGNORECASE)
    texto, cortado = cortar_repeticao(texto)
    return {"transcricao": texto, "loop_cortado": cortado, "tempo_transcricao_s": tempo}


def extrair(transcricao: str, modelo: str, ano: str, mes: str, data_topo: str = "") -> dict:
    """Etapa 2: só texto -> campos estruturados + validação da data."""
    prompt = PROMPT_EXTRACAO.format(mes=mes or "??", ano=ano or "????",
                                    categorias=", ".join(CATEGORIAS), texto=transcricao)
    conteudo, tempo = chamar_ollama(modelo, prompt, schema=SCHEMA, num_predict=500)
    try:
        dados = json.loads(conteudo)
    except json.JSONDecodeError:
        dados = {"data": "", "ocorrencias": [], "erro": "json_invalido", "saida_bruta": conteudo[:500]}

    # Data: regex na transcrição > leitura do recorte do topo > extração do modelo
    candidatos = [("regex", data_por_regex(transcricao, ano, mes)),
                  ("topo", data_topo),
                  ("llm", dados.get("data", ""))]
    dados["data_origem"], dados["data"] = "nenhuma", ""
    for origem, valor in candidatos:
        if valor and validar_data(valor, ano, mes)["data_valida"]:
            dados["data_origem"], dados["data"] = origem, valor
            break
    dados["data_topo"] = data_topo
    dados.update(validar_data(dados["data"], ano, mes))

    # Regra de consistência: "sem novidades" é derivado das ocorrências
    dados["sem_novidades"] = len(dados.get("ocorrencias", [])) == 0
    dados["tempo_extracao_s"] = tempo
    return dados


def rodar_llm(img_path: Path, modelo: str, ano: str, mes: str) -> dict:
    t = transcrever(img_path, modelo)
    data_topo, tempo_data = ler_data_topo(img_path, modelo, ano, mes)
    return {**t, **extrair(t["transcricao"], modelo, ano, mes, data_topo),
            "tempo_data_s": tempo_data, "modelo": modelo}


def reextrair(res_dir: Path, modelo: str, filtro: str):
    saida = res_dir.parent
    """Refaz só a etapa 2 nos JSONs existentes (ajuste de prompt sem retranscrever)."""
    for arq in sorted(res_dir.glob("*.json")):
        if filtro not in arq.name:
            continue
        r = json.loads(arq.read_text())
        llm = r.get("llm")
        if not llm or not llm.get("transcricao"):
            continue
        if "data_topo" in llm:
            data_topo, tempo_data = llm["data_topo"], llm.get("tempo_data_s")
        else:
            data_topo, tempo_data = ler_data_topo(saida / r["imagem"], modelo, r["ano"], r["mes"])
        novos = extrair(llm["transcricao"], modelo, r["ano"], r["mes"], data_topo)
        novos["tempo_data_s"] = tempo_data
        r["llm"] = {k: llm[k] for k in ("transcricao", "loop_cortado", "tempo_transcricao_s", "modelo") if k in llm}
        r["llm"].update(novos)
        arq.write_text(json.dumps(r, ensure_ascii=False, indent=2))
        print(f"{arq.name}: data {novos.get('data') or '?'} ({novos['data_origem']}) | "
              f"{'sem novidades' if novos.get('sem_novidades') else str(len(novos.get('ocorrencias', []))) + ' ocorr.'} "
              f"| {novos['tempo_extracao_s']}s")


# ---------------------------------------------------------------------------
# Orquestração
# ---------------------------------------------------------------------------

def processar_pagina(png: Path, pdf: Path, n: int, saida: Path, args) -> dict:
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)

    angulo = estimar_inclinacao(gray)
    gray = girar(gray, angulo)
    qualidade = analisar_qualidade(gray)
    qualidade["inclinacao_graus"] = angulo

    # Imagem corrigida e reduzida (usada pelo modelo e pela demo)
    img_dir = saida / "imagens" / pdf.stem
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f"p{n:03d}.jpg"
    cv2.imwrite(str(img_path), preparar_para_modelo(gray, args.lado_max),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    resultado = {
        "arquivo": pdf.name,
        "pagina": n,
        **info_do_arquivo(pdf),
        "imagem": str(img_path.relative_to(saida)),
        "qualidade": qualidade,
    }

    if qualidade["em_branco"]:
        resultado["tesseract"] = None
        resultado["llm"] = None
        return resultado

    resultado["tesseract"] = rodar_tesseract(gray)
    if args.sem_llm:
        resultado["llm"] = None
    elif args.so_transcricao:  # documentos impressos: só transcrição, sem campos de ata
        resultado["llm"] = {**transcrever(img_path, args.modelo, impresso=True), "modelo": args.modelo}
    else:
        resultado["llm"] = rodar_llm(img_path, args.modelo, resultado["ano"], resultado["mes"])
    return resultado


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tipo", choices=["atas", "impressos"],
                   help="atas: extração completa dos campos | impressos: só transcrição")
    p.add_argument("--modelo", default="qwen2.5vl:3b")
    p.add_argument("--limite", type=int, default=0, help="máx. de páginas novas a processar (0 = todas)")
    p.add_argument("--arquivo", default="", help="só PDFs cujo nome contém este texto")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--lado-max", type=int, default=1280, help="lado maior da imagem enviada ao modelo")
    p.add_argument("--sem-llm", action="store_true", help="só OpenCV + Tesseract (rápido)")
    p.add_argument("--reextrair", action="store_true",
                   help="(atas) refaz só a extração de campos nas transcrições já salvas")
    args = p.parse_args()

    entrada = RAIZ / args.tipo
    args.saida = RAIZ / "saidas" / args.tipo
    args.so_transcricao = args.tipo == "impressos"
    res_dir = args.saida / "resultados"

    if args.reextrair:
        reextrair(res_dir, args.modelo, args.arquivo)
        return

    pdfs = sorted(pdf for pdf in entrada.rglob("*.pdf") if args.arquivo in pdf.name)
    if not pdfs:
        sys.exit(f"Nenhum PDF encontrado em {entrada}")
    res_dir.mkdir(parents=True, exist_ok=True)

    feitas = 0
    for pdf in pdfs:
        paginas = extrair_paginas(pdf, args.saida / "paginas" / pdf.stem, args.dpi)
        for n, png in enumerate(paginas, start=1):
            destino = res_dir / f"{pdf.stem}_p{n:03d}.json"
            if destino.exists():
                continue
            if args.limite and feitas >= args.limite:
                print(f"\nLimite de {args.limite} páginas atingido.")
                return

            print(f"[{feitas + 1}] {pdf.name} pág. {n} ... ", end="", flush=True)
            try:
                resultado = processar_pagina(png, pdf, n, args.saida, args)
            except Exception as e:  # não perde o lote por causa de uma página
                print(f"ERRO: {e}")
                continue

            destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
            feitas += 1

            q, llm = resultado["qualidade"], resultado["llm"] or {}
            if q["em_branco"]:
                print("em branco (pulada)")
            elif args.so_transcricao:
                print(f"tesseract {resultado['tesseract']['tempo_s']}s | "
                      f"transcr. {llm.get('tempo_transcricao_s', '-')}s")
            else:
                print(f"incl. {q['inclinacao_graus']:+.2f}° | "
                      f"transcr. {llm.get('tempo_transcricao_s', '-')}s"
                      f"{' (loop cortado)' if llm.get('loop_cortado') else ''} | "
                      f"data {llm.get('tempo_data_s', '-')}s | extr. {llm.get('tempo_extracao_s', '-')}s | "
                      f"data: {llm.get('data') or '?'} ({llm.get('data_origem', '-')}) | "
                      f"{'sem novidades' if llm.get('sem_novidades') else str(len(llm.get('ocorrencias', []))) + ' ocorrências'}")

    print(f"\nConcluído: {feitas} páginas novas processadas.")


if __name__ == "__main__":
    main()
