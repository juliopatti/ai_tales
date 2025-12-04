import os
import requests
import re
from pathlib import Path
import pandas as pd

def download_gutenberg_text():
    # 1. Definir URL e caminhos
    url = "https://www.gutenberg.org/cache/epub/69456/pg69456.txt"
    folder_path = os.path.join("data", "raw")
    file_path = os.path.join(folder_path, "pg69456.txt")

    # 2. Criar a pasta (o parâmetro exist_ok=True evita erro se a pasta já existir)
    os.makedirs(folder_path, exist_ok=True)
    print(f"Pasta '{folder_path}' verificada/criada.")

    # 3. Baixar o arquivo
    response = requests.get(url)

    # 4. Salvar no disco
    if response.status_code == 200:
        with open(file_path, 'wb') as f:
            f.write(response.content)
        print(f"Sucesso! Arquivo salvo em: {file_path}")
    else:
        print(f"Erro ao baixar. Status: {response.status_code}")


def extrair_contos_txt_69456(caminho_txt, debug=False):
    """
    Lê o TXT do Gutenberg (pg69456.txt) e retorna:
      - contos: lista de strings
          contos[0] = frontmatter/índice/etc.
          contos[i] = texto do i-ésimo conto (i >= 1)
      - titulos: lista de títulos (mesmo comprimento de contos)
          titulos[0] = 'FRONTMATTER / ÍNDICE'
          titulos[i] = título do conto i

    A lógica é:
      - usar o trecho entre "*** START" e "*** END" do eBook
      - pegar o bloco do índice ("Inhalt ... Seite ...")
      - extrair os títulos a partir do índice
      - localizar onde cada título aparece no corpo do texto
      - fatiar o texto entre esses pontos.
    """

    # Ler texto bruto
    texto = Path(caminho_txt).read_text(encoding="utf-8")
    texto = texto.lstrip("\ufeff")  # remove BOM se existir
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")

    # Delimitar o corpo principal entre START e END do Gutenberg
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"

    i0 = texto.find(start_marker)
    if i0 != -1:
        # pula até o fim da linha do marcador
        i0 = texto.find("\n", i0)
    else:
        i0 = 0

    i1 = texto.find(end_marker)
    if i1 == -1:
        i1 = len(texto)

    main = texto[i0:i1]

    # Índice ("Inhalt") e primeira história ("Der Huldrekönig auf Selö")
    idx_inhalt = main.index("Inhalt")
    first_title_body = "Der Huldrekönig auf Selö"
    idx_first_story = main.index(first_title_body)

    # Trecho que contém o índice apenas
    toc_segment = main[idx_inhalt:idx_first_story]

    # Limpar palavras fixas do índice e extrair títulos + páginas
    toc_clean = toc_segment.replace("Inhalt", "").replace("Seite", "")

    # Padrão: bloco de texto (começando em maiúscula) seguido de um número (página)
    matches = re.findall(r'([A-ZÄÖÜ][^0-9\n]+?)\s+(\d{1,3})', toc_clean)
    # Exemplo de matches: [("Der Huldrekönig von Selö", "7"),
    #                      ("Das Sätermädchen", "16"),
    #                      ... ]

    titulo_pagina = [(t.strip(), int(p)) for t, p in matches]

    # A primeira entrada do índice é "Der Huldrekönig von Selö" (com "von"),
    # mas o corpo usa "Der Huldrekönig auf Selö".
    # Vamos ignorar essa primeira entrada e usar manualmente o título do corpo.
    titulos_toc = [tp[0] for tp in titulo_pagina]  # só os títulos
    if debug:
        print("Títulos no índice:")
        for t, p in titulo_pagina[:10]:
            print(f"  {t} -> pág. {p}")

    # Construir lista de (título, posição) no corpo do texto
    story_positions = []

    # Primeiro conto: título fixo
    story_positions.append((first_title_body, idx_first_story))

    # Demais contos: usar títulos do índice a partir do 2º em diante
    # (o 1º é o "von Selö", que tratamos à parte)
    for title in titulos_toc[1:]:
        try:
            pos = main.index(title, idx_first_story)
            story_positions.append((title, pos))
        except ValueError:
            if debug:
                print("Não encontrei no corpo:", title)

    # Ordenar por posição no texto
    story_positions.sort(key=lambda x: x[1])

    # Agora construímos contos[0] (frontmatter) e contos[1..N] (histórias)
    contos = []
    titulos = []

    # conto[0] = tudo antes da primeira história
    contos.append(main[:story_positions[0][1]].strip())
    titulos.append("FRONTMATTER / ÍNDICE")

    # conto[1..N] = blocos entre cada título e o próximo
    for idx, (titulo, pos_ini) in enumerate(story_positions):
        if idx + 1 < len(story_positions):
            pos_fim = story_positions[idx + 1][1]
        else:
            pos_fim = len(main)

        story_text = main[pos_ini:pos_fim].strip()
        contos.append(story_text)
        titulos.append(titulo)

    if debug:
        print(f"Total de contos (incluindo [0]): {len(contos)}")

    return contos, titulos


def criar_df_contos(contos, titulos):
    registros = []
    for i, (titulo, texto) in enumerate(zip(titulos, contos)):
        texto_str = "" if texto is None else str(texto)
        registros.append({
            "indice": i,
            "titulo": titulo,
            "texto": texto_str,
            "n_palavras": len(texto_str.split()),
            "n_caracteres": len(texto_str),
        })
    return pd.DataFrame(registros)

def _contar_palavras(texto: str) -> int:
    return len(texto.split())

def _dividir_paragrafos(texto: str):
    """
    Divide o texto em parágrafos usando linhas em branco como separador.
    """
    texto = texto.replace('\r\n', '\n').strip()
    paragrafos = re.split(r'\n\s*\n+', texto)
    paragrafos = [p.strip() for p in paragrafos if p.strip()]
    return paragrafos


def criar_chunks_conto(
    texto: str,
    indice: int,
    titulo: str,
    alvo_palavras: int = 1500,
    min_palavras: int = 1200,
    max_palavras: int = 2000,
) -> pd.DataFrame:
    """
    Cria chunks de um conto, tentando terminar em parágrafos completos.
    Caso um parágrafo seja grande demais para encaixar no limite de max_palavras,
    quebra dentro dele na pontuação mais próxima (., ?, !) logo acima do alvo,
    respeitando o limite de max_palavras.

    Retorna um DataFrame com colunas: indice, titulo, parte, texto.
    """
    paragrafos = _dividir_paragrafos(texto)
    chunks = []

    i = 0  # índice do parágrafo atual
    n_paragrafos = len(paragrafos)

    while i < n_paragrafos:
        chunk_paragrafos = []
        cont_palavras = 0

        # 1) tentar montar o chunk só com parágrafos inteiros
        while i < n_paragrafos:
            p = paragrafos[i]
            w = _contar_palavras(p)

            # se este parágrafo completo estourar o limite, paramos
            if cont_palavras + w > max_palavras:
                break

            chunk_paragrafos.append(p)
            cont_palavras += w
            i += 1

            # se já passamos do alvo (e acima do mínimo), podemos fechar aqui
            if cont_palavras >= alvo_palavras and cont_palavras >= min_palavras:
                break

        # Caso tenhamos consumido todos os parágrafos
        if i >= n_paragrafos:
            if chunk_paragrafos:
                chunks.append("\n\n".join(chunk_paragrafos))
            break

        # Se já temos um chunk razoável (>= min_palavras), finaliza
        if cont_palavras >= min_palavras or (i == n_paragrafos and cont_palavras > 0):
            if chunk_paragrafos:
                chunks.append("\n\n".join(chunk_paragrafos))
            continue

        # 2) Fallback: precisamos quebrar dentro do próximo parágrafo,
        # porque ele é grande demais para caber inteiro.
        proximo_paragrafo = paragrafos[i]
        tokens = proximo_paragrafo.split()

        # quantas palavras ainda podemos adicionar sem estourar o limite
        restantes = max_palavras - cont_palavras
        # mínimo de palavras que precisamos pegar desse parágrafo
        min_extra = max(min_palavras - cont_palavras, 1)
        if restantes < min_extra:
            # situação extrema: mesmo pegando o mínimo já estoura.
            # Forçamos a usar tudo que cabe (restantes).
            min_extra = restantes

        max_index = min(restantes, len(tokens))

        # procura, de trás pra frente, a última palavra com pontuação final
        corte_idx = None
        for idx in range(max_index - 1, -1, -1):
            if tokens[idx].rstrip().endswith(('.', '!', '?')):
                corte_idx = idx + 1
                break

        # se não encontrou pontuação, corta simplesmente no limite
        if corte_idx is None:
            corte_idx = max_index

        # garante pelo menos min_extra palavras
        if corte_idx < min_extra:
            corte_idx = min_extra

        chunk_tokens = tokens[:corte_idx]
        resto_tokens = tokens[corte_idx:]

        trecho_quebrado = " ".join(chunk_tokens).strip()
        resto_paragrafo = " ".join(resto_tokens).strip()

        if chunk_paragrafos:
            chunk_texto = "\n\n".join(chunk_paragrafos + [trecho_quebrado])
        else:
            chunk_texto = trecho_quebrado

        chunks.append(chunk_texto)

        # atualiza o parágrafo atual com o restante (se ainda houver texto)
        if resto_paragrafo:
            paragrafos[i] = resto_paragrafo
        else:
            i += 1

    # monta o DataFrame final
    registros = []
    for parte, chunk in enumerate(chunks, start=1):
        registros.append(
            {
                "indice": indice,
                "titulo": titulo,
                "parte": parte,
                "texto": chunk,
            }
        )

    return pd.DataFrame(registros)
