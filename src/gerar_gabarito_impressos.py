"""
Gera o gabarito dos documentos impressos a partir do texto digital do próprio PDF
(PDFs gerados pelo Word etc. já têm a camada de texto exata).

Para cada página de impressos/*.pdf cria gabaritos/impressos/<nome>_pNNN.txt.
PDFs escaneados (sem texto digital) são ignorados.

Uso (a partir da raiz do projeto):  python src/gerar_gabarito_impressos.py
"""

import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "impressos"
DESTINO = RAIZ / "gabaritos" / "impressos"


def paginas(pdf: Path) -> int:
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(next(l.split()[-1] for l in info.splitlines() if l.startswith("Pages:")))


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(ENTRADA.rglob("*.pdf")):
        for n in range(1, paginas(pdf) + 1):
            texto = subprocess.run(["pdftotext", "-layout", "-f", str(n), "-l", str(n), str(pdf), "-"],
                                   capture_output=True, text=True, check=True).stdout
            if len(texto.strip()) < 20:
                print(f"{pdf.name} p{n}: sem texto digital (escaneado), ignorado")
                continue
            (DESTINO / f"{pdf.stem}_p{n:03d}.txt").write_text(texto)
            print(f"{pdf.name} p{n}: ok")


if __name__ == "__main__":
    main()
