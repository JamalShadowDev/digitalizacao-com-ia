"""
Demo: Atas de portaria digitalizadas -> dados estruturados com IA 100% local.

Lê os resultados gerados pelo processar.py (pasta saida/) e o gabarito manual
(pasta gabarito/) e mostra: visão geral, página a página, ocorrências e a
avaliação do modelo (acurácia dos campos e CER da transcrição vs Tesseract).

Uso (a partir da raiz do projeto):  streamlit run src/app.py
"""

import json
import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saidas" / "atas"
SAIDA_IMPRESSOS = RAIZ / "saidas" / "impressos"
GABARITO = RAIZ / "gabaritos" / "atas"
GABARITO_IMPRESSOS = RAIZ / "gabaritos" / "impressos"

st.set_page_config(page_title="Atas de Portaria · IA local", layout="wide")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def normalizar(txt: str) -> str:
    """minúsculas, sem acento, só letras/números/espaço (para comparar textos)."""
    txt = unicodedata.normalize("NFKD", txt or "").encode("ascii", "ignore").decode()
    txt = re.sub(r"[^a-z0-9 ]", " ", txt.lower())
    return re.sub(r"\s+", " ", txt).strip()


def levenshtein(a: str, b: str) -> int:
    anterior = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        atual = [i]
        for j, cb in enumerate(b, 1):
            atual.append(min(anterior[j] + 1, atual[j - 1] + 1, anterior[j - 1] + (ca != cb)))
        anterior = atual
    return anterior[-1]


def cer(predito: str, referencia: str) -> float:
    """Character Error Rate: edições necessárias / tamanho da referência."""
    p, r = normalizar(predito), normalizar(referencia)
    return levenshtein(p, r) / max(len(r), 1)


@st.cache_data
def carregar_vigilantes() -> dict[str, str]:
    arq = GABARITO / "vigilantes.csv"
    if not arq.exists():
        return {}
    df = pd.read_csv(arq, dtype=str)
    return dict(zip(df["re"], df["nome"]))


def resolver_pessoa(texto: str, cadastro: dict[str, str]) -> str | None:
    """
    Resolução de entidades: liga o nome lido pela IA (com erros) a um RE do
    cadastro, somando semelhança do nome + presença do número do RE.
    """
    if not texto or not cadastro:
        return None
    numeros = set(re.findall(r"\d{3}", texto))
    nome_lido = normalizar(re.sub(r"\d", " ", texto))
    nome_lido = re.sub(r"\b(re|rc|eu|ev|sr|vigilante|senhor)\b", " ", nome_lido).strip()

    melhor, melhor_score = None, 0.0
    for re_num, nome in cadastro.items():
        nome_n = normalizar(nome)
        partes = nome_n.split()
        sim = max(
            SequenceMatcher(None, nome_lido, nome_n).ratio(),
            SequenceMatcher(None, nome_lido, f"{partes[0]} {partes[-1]}").ratio(),
            SequenceMatcher(None, nome_lido.split()[0] if nome_lido else "", partes[0]).ratio() * 0.9,
        )
        score = sim + (0.35 if re_num in numeros else 0)
        if score > melhor_score:
            melhor, melhor_score = re_num, score
    return melhor if melhor_score >= 0.5 else None


def turno(horario: str) -> str:
    h = re.match(r"\s*(\d{1,2})", horario or "")
    if not h:
        return "?"
    return "diurno" if 12 <= int(h[1]) <= 20 else "noturno"  # passa às 18h = trabalhou de dia


@st.cache_data
def carregar_resultados() -> pd.DataFrame:
    cadastro = carregar_vigilantes()
    linhas = []
    for arq in sorted((SAIDA / "resultados").glob("*.json")):
        r = json.loads(arq.read_text())
        llm = r.get("llm") or {}
        linhas.append({
            "id": arq.stem,
            "arquivo": r["arquivo"],
            "pagina": r["pagina"],
            "imagem": r["imagem"],
            "data": llm.get("data", ""),
            "data_valida": llm.get("data_valida", False),
            "data_origem": llm.get("data_origem", ""),
            "turno": turno(llm.get("horario_passagem", "")),
            "vigilante_lido": llm.get("vigilante", ""),
            "recebeu_de_lido": llm.get("recebeu_de", ""),
            "passou_para_lido": llm.get("passou_para", ""),
            "vigilante_re": resolver_pessoa(llm.get("vigilante", ""), cadastro),
            "recebeu_de_re": resolver_pessoa(llm.get("recebeu_de", ""), cadastro),
            "passou_para_re": resolver_pessoa(llm.get("passou_para", ""), cadastro),
            "horario_passagem": llm.get("horario_passagem", ""),
            "ocorrencias": llm.get("ocorrencias", []),
            "qtd_ocorrencias": len(llm.get("ocorrencias", [])),
            "transcricao_ia": llm.get("transcricao", ""),
            "transcricao_tesseract": (r.get("tesseract") or {}).get("texto", ""),
            "t_transcricao": llm.get("tempo_transcricao_s"),
            "t_data": llm.get("tempo_data_s"),
            "t_extracao": llm.get("tempo_extracao_s"),
            "t_tesseract": (r.get("tesseract") or {}).get("tempo_s"),
            "em_branco": r["qualidade"]["em_branco"],
            "inclinacao": r["qualidade"]["inclinacao_graus"],
            "nitidez": r["qualidade"]["nitidez"],
            "loop_cortado": llm.get("loop_cortado", False),
        })
    df = pd.DataFrame(linhas)
    if df.empty:
        return df

    df["data_dt"] = pd.to_datetime(df["data"], format="%d/%m/%Y", errors="coerce")
    partes = [corrigir_por_consistencia(g.sort_values("pagina")) for _, g in df.groupby("arquivo")]
    return pd.concat(partes).sort_values(["arquivo", "pagina"]).reset_index(drop=True)


def maior_subsequencia_crescente(datas: list) -> set[int]:
    """Índices da maior subsequência não-decrescente de datas. Quem fica de fora
    está fora de ordem. Um único erro não contamina as páginas vizinhas."""
    validos = [i for i, d in enumerate(datas) if pd.notna(d)]
    if not validos:
        return set()
    melhor = {i: 1 for i in validos}
    anterior = {i: None for i in validos}
    for x, i in enumerate(validos):
        for j in validos[:x]:
            if datas[j] <= datas[i] and melhor[j] + 1 > melhor[i]:
                melhor[i], anterior[i] = melhor[j] + 1, j
    fim = max(validos, key=lambda i: melhor[i])
    caminho = set()
    while fim is not None:
        caminho.add(fim)
        fim = anterior[fim]
    return caminho


def votar(*votos):
    """Maioria entre os votos não nulos; empate fica com o primeiro voto (a leitura da própria página)."""
    validos = [v for v in votos if v is not None and not pd.isna(v)]
    if not validos:
        return None
    contagem = {v: validos.count(v) for v in validos}
    maximo = max(contagem.values())
    return next(v for v in validos if contagem[v] == maximo)


def corrigir_por_consistencia(g: pd.DataFrame) -> pd.DataFrame:
    """
    Regras do domínio aplicadas sobre a saída da IA:
    - Datas: fora de ordem ou ausentes são reconstruídas pelas páginas vizinhas
      (duas páginas por dia: turno diurno e noturno).
    - Passagem de serviço encadeada: quem passa o serviço numa página é quem
      recebe na seguinte. Cada vigilante é decidido por votação entre três leituras
      independentes: a própria página, o "passou para" da anterior e o
      "recebeu de" da seguinte.
    """
    g = g.copy().reset_index(drop=True)
    n = len(g)

    # --- datas
    datas = [d if v else pd.NaT for d, v in zip(g["data_dt"], g["data_valida"])]
    em_ordem = maior_subsequencia_crescente(datas)
    g["fora_sequencia"] = [pd.notna(d) and i not in em_ordem for i, d in enumerate(datas)]
    confiaveis = [datas[i] if i in em_ordem else pd.NaT for i in range(n)]
    corrigidas = list(confiaveis)
    for i in range(n):
        if pd.notna(corrigidas[i]):
            continue
        ant = next((corrigidas[j] for j in range(i - 1, -1, -1) if pd.notna(corrigidas[j])), pd.NaT)
        prox = next((confiaveis[j] for j in range(i + 1, n) if pd.notna(confiaveis[j])), pd.NaT)
        if pd.notna(ant) and pd.notna(prox) and ant == prox:
            corrigidas[i] = ant
        elif pd.notna(ant):
            # duas páginas por dia: se a data anterior já tem 2 páginas, é o dia seguinte
            usadas = sum(1 for j in range(i) if corrigidas[j] == ant)
            corrigidas[i] = ant if usadas < 2 else ant + pd.Timedelta(days=1)
        elif pd.notna(prox):
            corrigidas[i] = prox
    g["data_bruto"] = g["data"]
    g["data_corr"] = [d.strftime("%d/%m/%Y") if pd.notna(d) else "" for d in corrigidas]

    # --- passagem de serviço encadeada
    v, r, p = list(g["vigilante_re"]), list(g["recebeu_de_re"]), list(g["passou_para_re"])
    v_corr = [votar(v[i], p[i - 1] if i > 0 else None, r[i + 1] if i < n - 1 else None) for i in range(n)]
    r_corr = [votar(v_corr[i - 1], r[i]) if i > 0 else r[i] for i in range(n)]
    p_corr = [votar(v_corr[i + 1], p[i]) if i < n - 1 else p[i] for i in range(n)]
    for campo, corr in [("vigilante_re", v_corr), ("recebeu_de_re", r_corr), ("passou_para_re", p_corr)]:
        g[f"{campo}_bruto"] = g[campo]
        g[f"{campo}_corr"] = corr
    return g


def nome(re_num, cadastro, ocultar) -> str:
    if re_num is None or pd.isna(re_num):
        return "—"
    if ocultar or re_num not in cadastro:
        return f"RE {re_num}"
    return f"{cadastro[re_num]} (RE {re_num})"


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

df = carregar_resultados()
cadastro = carregar_vigilantes()

st.title("Atas de Portaria → Dados estruturados com IA local")
st.caption("Visão computacional (OpenCV) + modelo de visão-linguagem Qwen2.5-VL 3B rodando "
           "100% offline via Ollama · nenhum dado sai da máquina (LGPD)")

if df.empty:
    st.error("Nenhum resultado em saidas/atas/resultados. Rode: python src/processar.py atas")
    st.stop()

with st.sidebar:
    arquivos = sorted(df["arquivo"].unique())
    arq_sel = st.selectbox("Arquivo", arquivos, index=len(arquivos) - 1)
    ocultar = st.toggle("Ocultar nomes (mostrar só RE)", value=False)
    corrigir = st.toggle("Correção por consistência entre páginas", value=True,
                         help="Usa a regra 'quem passa o serviço é quem recebe na página seguinte' "
                              "e a ordem das datas para corrigir a saída da IA.")
    st.divider()
    st.markdown("**Pipeline por página**\n\n"
                "1. PDF → imagem (`pdftoppm`)\n"
                "2. OpenCV: inclinação, página em branco, nitidez\n"
                "3. Tesseract (baseline)\n"
                "4. Qwen2.5-VL: transcrição\n"
                "5. OpenCV recorta o topo → Qwen lê a data\n"
                "6. Qwen (só texto): extrai campos e classifica ocorrências\n"
                "7. Regras: regex de data, calendário, cadastro de vigilantes\n"
                "8. Consistência entre páginas: ordem das datas e passagem encadeada")

d = df[df["arquivo"] == arq_sel].sort_values("pagina").reset_index(drop=True)
versao = "corr" if corrigir else "bruto"
for campo in ["data", "vigilante_re", "recebeu_de_re", "passou_para_re"]:
    d[campo] = d[f"{campo}_{versao}"]
if corrigir:
    d["data_valida"] = d["data"] != ""
    d["fora_sequencia"] = False

aba_geral, aba_pag, aba_oc, aba_aval, aba_imp = st.tabs(
    ["Visão geral", "Página a página", "Ocorrências", "Avaliação do modelo", "Manuscrito × impresso"])

# ---- Visão geral ----------------------------------------------------------
with aba_geral:
    validas = d["data_valida"] & ~d["fora_sequencia"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Páginas processadas", len(d))
    c2.metric("Datas válidas (após regras)" if corrigir else "Datas lidas e validadas (IA pura)",
              f"{validas.mean():.0%}")
    c3.metric("Vigilantes identificados", f"{d['vigilante_re'].notna().mean():.0%}")
    c4.metric("Ocorrências extraídas", int(d["qtd_ocorrencias"].sum()))
    tempo_pag = d[["t_transcricao", "t_data", "t_extracao"]].sum(axis=1).mean()
    c5.metric("Tempo médio / página (CPU)", f"{tempo_pag / 60:.1f} min")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Ocorrências por categoria")
        cats = [o.get("categoria", "outro") for lst in d["ocorrencias"] for o in lst]
        if cats:
            st.bar_chart(pd.Series(cats).value_counts(), horizontal=True)
        else:
            st.info("Nenhuma ocorrência extraída.")
    with col_b:
        st.subheader("Turnos registrados por vigilante")
        vc = d["vigilante_re"].map(lambda r: nome(r, cadastro, ocultar)).value_counts()
        st.bar_chart(vc, horizontal=True)

    st.subheader("Livro de atas estruturado")
    tabela = pd.DataFrame({
        "Pág.": d["pagina"],
        "Data": d["data"].where(d["data"] != "", "—"),
        "Turno": d["turno"],
        "Vigilante": d["vigilante_re"].map(lambda r: nome(r, cadastro, ocultar)),
        "Recebeu de": d["recebeu_de_re"].map(lambda r: nome(r, cadastro, ocultar)),
        "Passou para": d["passou_para_re"].map(lambda r: nome(r, cadastro, ocultar)),
        "Ocorrências": d["qtd_ocorrencias"],
        "Alertas": [
            ", ".join(a for a, cond in [
                ("data inválida", not v), ("data fora de sequência", s),
                ("vigilante não identificado", pd.isna(vr)), ("loop cortado", lc),
            ] if cond) or "ok"
            for v, s, vr, lc in zip(d["data_valida"], d["fora_sequencia"], d["vigilante_re"], d["loop_cortado"])
        ],
    })
    st.dataframe(tabela, hide_index=True, width="stretch")
    st.download_button("Baixar livro de atas (CSV)", tabela.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"livro_atas_{arq_sel.removesuffix('.pdf')}.csv", mime="text/csv")

# ---- Página a página ------------------------------------------------------
with aba_pag:
    pag = st.select_slider("Página", options=list(d["pagina"]))
    p = d[d["pagina"] == pag].iloc[0]

    col_img, col_dados = st.columns([1, 1])
    with col_img:
        img = SAIDA / p["imagem"]
        if img.exists():
            st.image(str(img), width="stretch")
        q1, q2, q3 = st.columns(3)
        q1.metric("Inclinação corrigida", f"{p['inclinacao']:+.2f}°")
        q2.metric("Nitidez", f"{p['nitidez']:.0f}")
        q3.metric("Em branco", "sim" if p["em_branco"] else "não")

    with col_dados:
        topo = img.with_name(img.stem + "_topo.jpg")
        if topo.exists():
            st.caption("Recorte do topo usado para ler a data")
            st.image(str(topo), width="stretch")
        status = "✅" if p["data_valida"] and not p["fora_sequencia"] else "⚠️"
        st.markdown(f"**Data:** {p['data'] or '—'} {status} · origem: `{p['data_origem']}`  \n"
                    f"**Turno:** {p['turno']} (passagem às {p['horario_passagem'] or '?'})")
        st.markdown(
            f"| Campo | Lido pela IA | Identificado |\n|---|---|---|\n"
            f"| Vigilante | {'•••' if ocultar else p['vigilante_lido']} | {nome(p['vigilante_re'], cadastro, ocultar)} |\n"
            f"| Recebeu de | {'•••' if ocultar else p['recebeu_de_lido']} | {nome(p['recebeu_de_re'], cadastro, ocultar)} |\n"
            f"| Passou para | {'•••' if ocultar else p['passou_para_lido']} | {nome(p['passou_para_re'], cadastro, ocultar)} |")
        st.markdown("**Ocorrências**")
        if p["ocorrencias"]:
            for o in p["ocorrencias"]:
                st.markdown(f"- `{o.get('categoria')}` {o.get('descricao')}")
        else:
            st.markdown("_Sem novidades_")
        st.caption(f"Tempos: transcrição {p['t_transcricao']}s · data {p['t_data']}s · "
                   f"extração {p['t_extracao']}s · Tesseract {p['t_tesseract']}s")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Transcrição — Qwen2.5-VL**")
        st.text(p["transcricao_ia"] or "—")
    with t2:
        st.markdown("**Transcrição — Tesseract (OCR clássico)**")
        st.text(p["transcricao_tesseract"] or "—")

# ---- Ocorrências ----------------------------------------------------------
with aba_oc:
    linhas = [
        {"Data": r["data"] or "—", "Pág.": r["pagina"], "Turno": r["turno"],
         "Vigilante": nome(r["vigilante_re"], cadastro, ocultar),
         "Categoria": o.get("categoria", ""), "Descrição": o.get("descricao", "")}
        for _, r in d.iterrows() for o in r["ocorrencias"]
    ]
    oc = pd.DataFrame(linhas)
    if oc.empty:
        st.info("Nenhuma ocorrência extraída.")
    else:
        f1, f2 = st.columns([1, 2])
        cats_sel = f1.multiselect("Categorias", sorted(oc["Categoria"].unique()))
        busca = f2.text_input("Buscar na descrição")
        if cats_sel:
            oc = oc[oc["Categoria"].isin(cats_sel)]
        if busca:
            oc = oc[oc["Descrição"].map(normalizar).str.contains(normalizar(busca), regex=False)]
        st.dataframe(oc, hide_index=True, width="stretch")

# ---- Avaliação ------------------------------------------------------------
with aba_aval:
    gab_arq = GABARITO / "gabarito.csv"
    if not gab_arq.exists():
        st.info("Crie gabaritos/atas/gabarito.csv para ver as métricas.")
    else:
        gab = pd.read_csv(gab_arq, dtype=str)
        gab["pagina"] = gab["pagina"].astype(int)
        m = gab.merge(d, on="pagina", suffixes=("_real", "_ia"))

        st.subheader(f"Acurácia dos campos extraídos ({len(m)} páginas conferidas manualmente)")

        def acc(campo, versao):
            return (m[f"{campo}_real"] == m[f"{campo}_{versao}"]).mean()

        comparativo = pd.DataFrame({
            "Campo": ["Data", "Vigilante", "Recebeu de", "Passou para"],
            "IA pura": [acc(c, "bruto") for c in ["data", "vigilante_re", "recebeu_de_re", "passou_para_re"]],
            "IA + regras de consistência": [acc(c, "corr") for c in ["data", "vigilante_re", "recebeu_de_re", "passou_para_re"]],
        }).set_index("Campo")
        st.bar_chart(comparativo, stack=False, horizontal=True)
        st.dataframe(comparativo.map(lambda x: f"{x:.0%}"), width="stretch")
        st.caption("A tabela abaixo segue a chave 'Correção por consistência' da barra lateral.")

        campos = {
            "Data": (m["data_real"] == m["data_ia"]),
            "Vigilante": (m["vigilante_re_real"] == m["vigilante_re_ia"]),
            "Recebeu de": (m["recebeu_de_re_real"] == m["recebeu_de_re_ia"]),
            "Passou para": (m["passou_para_re_real"] == m["passou_para_re_ia"]),
            "Qtd. ocorrências": (m["qtd_ocorrencias_real"].astype(int) == m["qtd_ocorrencias_ia"]),
            "Tem/não tem ocorrência": ((m["qtd_ocorrencias_real"].astype(int) > 0) == (m["qtd_ocorrencias_ia"] > 0)),
        }
        cols = st.columns(len(campos))
        for col, (rotulo, acertos) in zip(cols, campos.items()):
            col.metric(rotulo, f"{acertos.mean():.0%}")

        detalhe = pd.DataFrame({"Pág.": m["pagina"]})
        for rotulo, acertos in campos.items():
            detalhe[rotulo] = acertos.map({True: "✅", False: "❌"})
        st.dataframe(detalhe, hide_index=True, width="stretch")

        # CER: IA vs Tesseract
        st.subheader("Taxa de erro de caracteres (CER) — quanto menor, melhor")
        cer_linhas = []
        for txt in sorted((GABARITO / "transcricoes").glob("*.txt")):
            linha = d[d["id"] == txt.stem]
            if linha.empty:
                continue
            ref = txt.read_text()
            r = linha.iloc[0]
            cer_linhas.append({"Página": r["pagina"],
                               "Qwen2.5-VL (IA local)": cer(r["transcricao_ia"], ref),
                               "Tesseract": cer(r["transcricao_tesseract"], ref)})
        if cer_linhas:
            tc = pd.DataFrame(cer_linhas).set_index("Página")
            a, b = st.columns(2)
            a.metric("CER médio — Qwen2.5-VL", f"{tc['Qwen2.5-VL (IA local)'].mean():.0%}")
            b.metric("CER médio — Tesseract", f"{tc['Tesseract'].mean():.0%}")
            st.bar_chart(tc, stack=False)
            st.caption("CER = distância de edição entre transcrição e gabarito ÷ tamanho do gabarito "
                       "(texto normalizado: minúsculas, sem acento e pontuação). Pode passar de 100%.")

        st.subheader("Custo computacional (CPU i7-1355U, sem GPU)")
        tempos = d[["t_tesseract", "t_transcricao", "t_data", "t_extracao"]].mean().rename({
            "t_tesseract": "Tesseract", "t_transcricao": "Qwen: transcrição",
            "t_data": "Qwen: data (recorte)", "t_extracao": "Qwen: extração (texto)"})
        st.dataframe(tempos.round(1).rename("segundos/página (média)"), width="stretch")

# ---- Manuscrito × impresso ------------------------------------------------
@st.cache_data
def carregar_impressos() -> list[dict]:
    pasta = SAIDA_IMPRESSOS / "resultados"
    return [json.loads(p.read_text()) | {"id": p.stem} for p in sorted(pasta.glob("*.json"))] if pasta.exists() else []


def concordancia(a: str, b: str) -> float:
    """1 - CER entre as duas transcrições: se dois métodos independentes
    concordam, o texto provavelmente está certo (validação sem gabarito)."""
    return max(0.0, 1 - cer(a, b))


with aba_imp:
    imp = [r for r in carregar_impressos() if r.get("llm") and r.get("tesseract")]
    if not imp:
        st.info("Rode: python src/processar.py impressos")
    else:
        conc_atas = [concordancia(a, b) for a, b in zip(d["transcricao_ia"], d["transcricao_tesseract"]) if a]
        conc_imp = [concordancia(r["llm"]["transcricao"], r["tesseract"]["texto"]) for r in imp]

        st.subheader("Concordância entre Qwen2.5-VL e Tesseract")
        st.caption("Validação sem gabarito: dois métodos independentes lendo a mesma página. "
                   "Concordância alta = os dois acertaram; baixa = pelo menos um errou.")
        c1, c2 = st.columns(2)
        c1.metric(f"Atas manuscritas ({len(conc_atas)} págs.)", f"{sum(conc_atas) / len(conc_atas):.0%}")
        c2.metric(f"Documentos impressos ({len(conc_imp)} págs.)", f"{sum(conc_imp) / len(conc_imp):.0%}")

        ref_dir = GABARITO_IMPRESSOS
        cer_imp = []
        for r in imp:
            ref = ref_dir / f"{r['id']}.txt"
            if ref.exists():
                txt = ref.read_text()
                rotulo = re.sub(r"\.pdf$", "", r["arquivo"]) + f" · p{r['pagina']}"
                cer_imp.append({"Documento": rotulo,
                                "Qwen2.5-VL": cer(r["llm"]["transcricao"], txt),
                                "Tesseract": cer(r["tesseract"]["texto"], txt)})
        if cer_imp:
            st.subheader("CER nos impressos (gabarito = texto digital do próprio PDF)")
            ti = pd.DataFrame(cer_imp).set_index("Documento")
            a, b = st.columns(2)
            a.metric("CER médio — Qwen2.5-VL", f"{ti['Qwen2.5-VL'].mean():.1%}")
            b.metric("CER médio — Tesseract", f"{ti['Tesseract'].mean():.1%}")
            st.bar_chart(ti, stack=False, horizontal=True)
            st.caption("Parte do 'erro' do Tesseract é texto real que ele leu e o gabarito não tem "
                       "(logotipo e rodapé são imagens no PDF original). Páginas com tabela "
                       "são as mais difíceis para os dois: a ordem de leitura das células varia.")

        st.subheader("Tempo por página")
        t_tes = sum(r["tesseract"]["tempo_s"] for r in imp) / len(imp)
        t_qwen = sum(r["llm"]["tempo_transcricao_s"] for r in imp) / len(imp)
        a, b, c = st.columns(3)
        a.metric("Tesseract", f"{t_tes:.1f} s")
        b.metric("Qwen2.5-VL", f"{t_qwen:.0f} s")
        c.metric("Qwen é mais lento", f"{t_qwen / max(t_tes, 0.1):.0f}×")
        st.success("Conclusão: no manuscrito, só o modelo de visão-linguagem consegue ler. "
                   "No impresso, os dois funcionam: o Qwen é mais preciso, o Tesseract é ~100× "
                   "mais rápido. Um sistema real escolhe o método por tipo de página.")

        st.subheader("Comparar uma página impressa")
        escolha = st.selectbox("Página", [f"{r['arquivo']} · pág. {r['pagina']}" for r in imp])
        r = imp[[f"{x['arquivo']} · pág. {x['pagina']}" for x in imp].index(escolha)]
        img = SAIDA_IMPRESSOS / r["imagem"]
        col_i, col_q, col_t = st.columns(3)
        if img.exists():
            col_i.image(str(img), width="stretch")
        col_q.markdown("**Qwen2.5-VL**")
        col_q.text(r["llm"]["transcricao"])
        col_t.markdown("**Tesseract**")
        col_t.text(r["tesseract"]["texto"])
