# # rollout_llm_tasks.py

# from pathlib import Path
# import glob
# import os

# import numpy as np
# import pandas as pd

# from prepross import (
#     download_gutenberg_text,
#     extrair_contos_txt_69456,
#     criar_df_contos,
#     criar_chunks_conto,
# )

# from resumir import (
#     get_df_resumo_chunk,
#     gerar_resumos_historia_df,
# )

# from adapt_translate import (
#     get_first_roteiro,
#     get_outros_roteiros,
#     build_traducao_titulo_chain,
#     chain_som,
# )

# from aux import (
#     adicionar_titulo_em_segmentos,
#     formatar_segmentos_parte,
#     combinar_segmentos_com_pausas,
#     get_desc_intern_images,
#     build_imagem_principal_chain,
# )

# from desc_image import chain_fig, chain_img
# from fonema import gerar_fonemas_conto


# # -------------------------------------------------------------------------
# # Helpers de preparação de base (download + CSVs)
# # -------------------------------------------------------------------------


# def _prepare_base_data_for_index(index: int) -> None:
#     """
#     Garante que:
#     - data/raw/contos_islandische.csv existe
#     - data/processed/chunks_conto_{index}.csv existe

#     Se faltar, faz:
#     - download do txt do Gutenberg
#     - extração dos contos/títulos
#     - criação do df_contos
#     - criação dos chunks para o índice informado
#     """

#     base_dir = Path(".").resolve()
#     raw_dir = base_dir / "data" / "raw"
#     proc_dir = base_dir / "data" / "processed"
#     raw_dir.mkdir(parents=True, exist_ok=True)
#     proc_dir.mkdir(parents=True, exist_ok=True)

#     contos_csv = raw_dir / "contos_islandische.csv"
#     chunks_csv = proc_dir / f"chunks_conto_{index}.csv"
#     txt_path = raw_dir / "pg69456.txt"

#     # 1) Se ainda não temos o txt, baixa
#     if not txt_path.exists():
#         download_gutenberg_text()  # salva em data/raw/pg69456.txt (pela sua função)

#     # 2) Se ainda não temos o CSV de contos, extrai tudo e salva
#     if not contos_csv.exists():
#         contos, titulos = extrair_contos_txt_69456(str(txt_path), debug=False)
#         df_contos = criar_df_contos(contos, titulos)
#         df_contos.to_csv(contos_csv, index=False)
#     else:
#         df_contos = pd.read_csv(contos_csv)

#     # 3) Garante os chunks do index
#     if not chunks_csv.exists():
#         # pega o texto do conto pelo índice
#         linha = df_contos.loc[df_contos["indice"] == index].iloc[0]
#         df_chunks_index = criar_chunks_conto(
#             texto=linha["texto"],
#             indice=int(linha["indice"]),
#             titulo=linha["titulo"],
#         )
#         df_chunks_index.to_csv(chunks_csv, index=False)


# # -------------------------------------------------------------------------
# # Pipeline de LLM para um índice
# # -------------------------------------------------------------------------


# def rollout_llm_for_index(index: int) -> dict:
#     """
#     Executa TODAS as etapas de LLM para um conto específico (index):

#     0) Garante base local (download + contos + chunks).
#     1) Lê contos e chunks.
#     2) Gera resumos por chunk.
#     3) Gera resumo longo/curto da história.
#     4) Gera roteiro de áudio (todas as partes).
#     5) Traduz o título para pt-BR e injeta no roteiro.
#     6) Gera pausas de som de fundo e combina no roteiro.
#     7) Gera descrições de imagens internas + imagem principal.
#     8) Gera fonemas (texto_fonema) e roteiro final.

#     Grava tudo em results/tale_{index}/ e retorna um dicionário
#     com os principais DataFrames.
#     """

#     base_dir = Path(".").resolve()

#     # 0) Garante a base pronta para este index
#     _prepare_base_data_for_index(index)

#     # ------------------------------------------------------------------
#     # paths de saída
#     # ------------------------------------------------------------------
#     path_tale_resumes = base_dir / f"results/tale_{index}/resumes"
#     path_tale_resumes.mkdir(parents=True, exist_ok=True)

#     path_tale_root = base_dir / f"results/tale_{index}"
#     path_tale_root.mkdir(parents=True, exist_ok=True)

#     # ------------------------------------------------------------------
#     # 1) Lê contos e chunks já garantidos
#     # ------------------------------------------------------------------
#     df_contos = pd.read_csv(base_dir / "data/raw/contos_islandische.csv")
#     df_chunks_index = pd.read_csv(base_dir / f"data/processed/chunks_conto_{index}.csv")

#     # ------------------------------------------------------------------
#     # 2) Resumos por chunk
#     # ------------------------------------------------------------------
#     df_resumo_chunk = get_df_resumo_chunk(df_chunks_index)
#     df_resumo_chunk.to_csv(
#         path_tale_resumes / f"resumos_chunks_conto_{index}.csv",
#         index=False,
#     )

#     # ------------------------------------------------------------------
#     # 3) Resumo da história
#     # ------------------------------------------------------------------
#     df_resumo = gerar_resumos_historia_df(df_resumo_chunk, df_contos, indice=index)
#     df_resumo.to_csv(
#         path_tale_resumes / f"resumo_historia_conto_{index}.csv",
#         index=False,
#     )

#     # ------------------------------------------------------------------
#     # 4) Roteiro de áudio
#     # ------------------------------------------------------------------
#     df_tale = (
#         df_resumo_chunk[df_resumo_chunk["indice"] == index]
#         .sort_values("parte")
#         .reset_index(drop=True)
#         .copy()
#     )
#     n_chunks = df_tale.shape[0]

#     first_roteiro = get_first_roteiro(index, df_contos, df_resumo, df_tale)

#     df_segmentos = get_outros_roteiros(
#         n_chunks=n_chunks,
#         index=index,
#         df_contos=df_contos,
#         df_resumo=df_resumo,
#         df_tale=df_tale,
#         first_roteiro=first_roteiro,
#     )

#     roteiro_path = path_tale_root / f"roteiro_audio_conto_{index}.csv"
#     df_segmentos.to_csv(roteiro_path, index=False)
#     for fname in glob.glob(str(path_tale_root / f"roteiro_audio_conto_{index}_partial_*.csv")):
#         os.remove(fname)

#     # ------------------------------------------------------------------
#     # 5) Título em pt-BR
#     # ------------------------------------------------------------------
#     titulo_conto = df_contos.loc[df_contos["indice"] == index, "titulo"].values[0]
#     resumo_historia = df_resumo.loc[df_resumo["indice"] == index, "resumo"].values[0]

#     chain_titulo = build_traducao_titulo_chain()
#     out_tit = chain_titulo.invoke(
#         {
#             "titulo_original": titulo_conto,
#             "resumo_conto": resumo_historia,
#         }
#     )
#     titulo_pt = getattr(out_tit, "titulo_pt", out_tit["titulo_pt"])

#     df_segmentos = adicionar_titulo_em_segmentos(df_segmentos, titulo_pt)
#     df_resumo["titulo_pt"] = titulo_pt

#     df_segmentos.to_csv(roteiro_path, index=False)
#     df_resumo.to_csv(
#         path_tale_resumes / f"resumo_historia_conto_{index}.csv",
#         index=False,
#     )

#     # ------------------------------------------------------------------
#     # 6) Pausas de som de fundo
#     # ------------------------------------------------------------------
#     resultados_pausas = []

#     for parte in sorted(df_segmentos["parte"].unique()):
#         df_parte = df_segmentos[df_segmentos["parte"] == parte].copy()
#         segmentos_fmt = formatar_segmentos_parte(df_parte)

#         entrada = {"segmentos_formatados": segmentos_fmt}
#         out = chain_som.invoke(entrada)

#         justificativa = getattr(out, "justificativa", out["justificativa"])
#         lista_pausas = getattr(out, "lista_pausas", out["lista_pausas"])

#         resultados_pausas.append(
#             {
#                 "parte": parte,
#                 "justificativa": justificativa,
#                 "lista_pausas": lista_pausas,
#             }
#         )

#     rows_pausas = [
#         {
#             "parte": int(r["parte"]),
#             "ordem": p["ordem_pausa"],
#             "descricao": p["descricao"],
#             "justificativa": r["justificativa"],
#         }
#         for r in resultados_pausas
#         for p in (r.get("lista_pausas") or [])
#     ]

#     df_pausas = pd.DataFrame(rows_pausas)
#     df_pausas.to_csv(
#         path_tale_root / f"pausas_som_fundo_conto_{index}.csv",
#         index=False,
#     )

#     if not df_pausas.empty:
#         df_pausas["ordem"] = df_pausas["ordem"].astype(float)
#         df_pausas["canal"] = "pausa_fala"
#         df_pausas["sexo_canal"] = "M/F"
#         df_pausas["texto"] = ""
#         df_pausas["nota"] = np.nan
#         columns = df_segmentos.columns.tolist()
#         df_pausas = df_pausas[columns]
#     else:
#         df_pausas = pd.DataFrame(columns=df_segmentos.columns)

#     df_segmentos_com_pausas = combinar_segmentos_com_pausas(df_segmentos, df_pausas)
#     df_segmentos_com_pausas.fillna("", inplace=True)
#     df_segmentos_com_pausas.to_csv(
#         path_tale_root / f"roteiro_audio_com_pausas_conto_{index}.csv",
#         index=False,
#     )

#     # ------------------------------------------------------------------
#     # 7) Imagens internas + principal
#     # ------------------------------------------------------------------
#     resumo_curto = df_resumo.loc[df_resumo["indice"] == index, "resumo_curto"].values[0]
#     resumo_historia = df_resumo.loc[df_resumo["indice"] == index, "resumo"].values[0]
#     titulo_pt = df_resumo["titulo_pt"].values[0]

#     df_figuras_internas = get_desc_intern_images(
#         df_segmentos_com_pausas, chain_fig, resumo_curto
#     )
#     df_imagem_principal = build_imagem_principal_chain(
#         titulo_pt, resumo_historia, chain_img
#     )

#     df_figuras = pd.concat(
#         [df_imagem_principal, df_figuras_internas],
#         ignore_index=True,
#     )
#     df_figuras.to_csv(
#         path_tale_root / f"descricoes_imagens_conto_{index}.csv",
#         index=False,
#     )

#     # ------------------------------------------------------------------
#     # 8) Fonemas e roteiro final
#     # ------------------------------------------------------------------
#     df_segmentos_finais, df_fonemas_conto, dict_fonema_global = gerar_fonemas_conto(
#         index,
#         df_resumo,
#         df_segmentos_com_pausas,
#     )

#     df_segmentos_finais.to_csv(
#         path_tale_root / f"roteiro_audio_final_conto_{index}.csv",
#         index=False,
#     )
#     df_fonemas_conto.to_csv(
#         path_tale_root / f"fonemas_conto_{index}.csv",
#         index=False,
#     )

#     return {
#         "df_contos": df_contos,
#         "df_chunks_index": df_chunks_index,
#         "df_resumo_chunk": df_resumo_chunk,
#         "df_resumo": df_resumo,
#         "df_segmentos": df_segmentos,
#         "df_pausas": df_pausas,
#         "df_segmentos_com_pausas": df_segmentos_com_pausas,
#         "df_figuras": df_figuras,
#         "df_segmentos_finais": df_segmentos_finais,
#         "df_fonemas_conto": df_fonemas_conto,
#         "dict_fonema_global": dict_fonema_global,
#     }


# rollout_llm_tasks.py

from pathlib import Path
import glob
import os

import numpy as np
import pandas as pd

from prepross import (
    download_gutenberg_text,
    extrair_contos_txt_69456,
    criar_df_contos,
    criar_chunks_conto,
)

from resumir import (
    get_df_resumo_chunk,
    gerar_resumos_historia_df,
)

from adapt_translate import (
    get_first_roteiro,
    get_outros_roteiros,
    build_traducao_titulo_chain,
    chain_som,
)

from aux import (
    adicionar_titulo_em_segmentos,
    formatar_segmentos_parte,
    combinar_segmentos_com_pausas,
    get_desc_intern_images,
    build_imagem_principal_chain,
)

from desc_image import chain_fig, chain_img
from fonema import gerar_fonemas_conto


# -------------------------------------------------------------------------
# Helpers de preparação de base (download + CSVs)
# -------------------------------------------------------------------------


def _prepare_base_data_for_index(index: int) -> None:
    """
    Garante que:
    - data/raw/contos_islandische.csv existe
    - data/processed/chunks_conto_{index}.csv existe

    Se faltar, faz:
    - download do txt do Gutenberg
    - extração dos contos/títulos
    - criação do df_contos
    - criação dos chunks para o índice informado
    """

    base_dir = Path(".").resolve()
    raw_dir = base_dir / "data" / "raw"
    proc_dir = base_dir / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    contos_csv = raw_dir / "contos_islandische.csv"
    chunks_csv = proc_dir / f"chunks_conto_{index}.csv"
    txt_path = raw_dir / "pg69456.txt"

    # 1) Se ainda não temos o txt, baixa
    if not txt_path.exists():
        download_gutenberg_text()  # salva em data/raw/pg69456.txt (pela sua função)

    # 2) Se ainda não temos o CSV de contos, extrai tudo e salva
    if not contos_csv.exists():
        contos, titulos = extrair_contos_txt_69456(str(txt_path), debug=False)
        df_contos = criar_df_contos(contos, titulos)
        df_contos.to_csv(contos_csv, index=False)
    else:
        df_contos = pd.read_csv(contos_csv)

    # 3) Garante os chunks do index
    if not chunks_csv.exists():
        # pega o texto do conto pelo índice
        linha = df_contos.loc[df_contos["indice"] == index].iloc[0]
        df_chunks_index = criar_chunks_conto(
            texto=linha["texto"],
            indice=int(linha["indice"]),
            titulo=linha["titulo"],
        )
        df_chunks_index.to_csv(chunks_csv, index=False)


# -------------------------------------------------------------------------
# Pipeline de LLM para um índice
# -------------------------------------------------------------------------


def rollout_llm_for_index(
    index: int,
    resume_from_existing: bool = True,
) -> dict:
    """
    Executa TODAS as etapas de LLM para um conto específico (index):

    0) Garante base local (download + contos + chunks).
    1) Lê contos e chunks.
    2) Gera resumos por chunk.
    3) Gera resumo longo/curto da história.
    4) Gera roteiro de áudio (todas as partes).
    5) Traduz o título para pt-BR e injeta no roteiro.
    6) Gera pausas de som de fundo e combina no roteiro.
    7) Gera descrições de imagens internas + imagem principal.
    8) Gera fonemas (texto_fonema) e roteiro final.

    Grava tudo em results/tale_{index}/ e retorna um dicionário
    com os principais DataFrames.

    Se resume_from_existing=True e já existir
    results/tale_{index}/roteiro_audio_final_conto_{index}.csv,
    pula toda a execução de LLM e apenas carrega os artefatos do disco.
    """

    base_dir = Path(".").resolve()
    path_tale_root = base_dir / f"results/tale_{index}"
    path_tale_resumes = path_tale_root / "resumes"
    final_roteiro_path = path_tale_root / f"roteiro_audio_final_conto_{index}.csv"

    # ---------------- RESUME: se já tiver tudo pronto, não roda LLM de novo ----------------
    if resume_from_existing and final_roteiro_path.exists():
        print(
            f"[rollout_llm_for_index] Roteiro final já existe para conto {index}: "
            f"{final_roteiro_path}. Pulando pipeline de LLM (resume_from_existing=True)."
        )

        def _try_read_csv(path: Path):
            if path.exists():
                return pd.read_csv(path)
            return None

        df_contos = _try_read_csv(base_dir / "data/raw/contos_islandische.csv")
        df_chunks_index = _try_read_csv(base_dir / f"data/processed/chunks_conto_{index}.csv")
        df_resumo_chunk = _try_read_csv(
            path_tale_resumes / f"resumos_chunks_conto_{index}.csv"
        )
        df_resumo = _try_read_csv(
            path_tale_resumes / f"resumo_historia_conto_{index}.csv"
        )
        df_segmentos = _try_read_csv(
            path_tale_root / f"roteiro_audio_conto_{index}.csv"
        )
        df_pausas = _try_read_csv(
            path_tale_root / f"pausas_som_fundo_conto_{index}.csv"
        )
        df_segmentos_com_pausas = _try_read_csv(
            path_tale_root / f"roteiro_audio_com_pausas_conto_{index}.csv"
        )
        df_figuras = _try_read_csv(
            path_tale_root / f"descricoes_imagens_conto_{index}.csv"
        )
        df_segmentos_finais = _try_read_csv(final_roteiro_path)
        df_fonemas_conto = _try_read_csv(
            path_tale_root / f"fonemas_conto_{index}.csv"
        )

        # dict_fonema_global não é persistido em disco; no modo resume,
        # devolvemos None (se quiser salvar depois, dá pra adaptar).
        dict_fonema_global = None

        return {
            "df_contos": df_contos,
            "df_chunks_index": df_chunks_index,
            "df_resumo_chunk": df_resumo_chunk,
            "df_resumo": df_resumo,
            "df_segmentos": df_segmentos,
            "df_pausas": df_pausas,
            "df_segmentos_com_pausas": df_segmentos_com_pausas,
            "df_figuras": df_figuras,
            "df_segmentos_finais": df_segmentos_finais,
            "df_fonemas_conto": df_fonemas_conto,
            "dict_fonema_global": dict_fonema_global,
        }

    # ---------------- PIPELINE COMPLETO (sem resume ou primeira vez) ----------------

    # 0) Garante a base pronta para este index
    _prepare_base_data_for_index(index)

    # paths de saída
    path_tale_resumes.mkdir(parents=True, exist_ok=True)
    path_tale_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Lê contos e chunks já garantidos
    # ------------------------------------------------------------------
    df_contos = pd.read_csv(base_dir / "data/raw/contos_islandische.csv")
    df_chunks_index = pd.read_csv(base_dir / f"data/processed/chunks_conto_{index}.csv")

    # ------------------------------------------------------------------
    # 2) Resumos por chunk
    # ------------------------------------------------------------------
    df_resumo_chunk = get_df_resumo_chunk(df_chunks_index)
    df_resumo_chunk.to_csv(
        path_tale_resumes / f"resumos_chunks_conto_{index}.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # 3) Resumo da história
    # ------------------------------------------------------------------
    df_resumo = gerar_resumos_historia_df(df_resumo_chunk, df_contos, indice=index)
    df_resumo.to_csv(
        path_tale_resumes / f"resumo_historia_conto_{index}.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # 4) Roteiro de áudio
    # ------------------------------------------------------------------
    df_tale = (
        df_resumo_chunk[df_resumo_chunk["indice"] == index]
        .sort_values("parte")
        .reset_index(drop=True)
        .copy()
    )
    n_chunks = df_tale.shape[0]

    first_roteiro = get_first_roteiro(index, df_contos, df_resumo, df_tale)

    df_segmentos = get_outros_roteiros(
        n_chunks=n_chunks,
        index=index,
        df_contos=df_contos,
        df_resumo=df_resumo,
        df_tale=df_tale,
        first_roteiro=first_roteiro,
    )

    roteiro_path = path_tale_root / f"roteiro_audio_conto_{index}.csv"
    df_segmentos.to_csv(roteiro_path, index=False)
    for fname in glob.glob(str(path_tale_root / f"roteiro_audio_conto_{index}_partial_*.csv")):
        os.remove(fname)

    # ------------------------------------------------------------------
    # 5) Título em pt-BR
    # ------------------------------------------------------------------
    titulo_conto = df_contos.loc[df_contos["indice"] == index, "titulo"].values[0]
    resumo_historia = df_resumo.loc[df_resumo["indice"] == index, "resumo"].values[0]

    chain_titulo = build_traducao_titulo_chain()
    out_tit = chain_titulo.invoke(
        {
            "titulo_original": titulo_conto,
            "resumo_conto": resumo_historia,
        }
    )
    titulo_pt = getattr(out_tit, "titulo_pt", out_tit["titulo_pt"])

    df_segmentos = adicionar_titulo_em_segmentos(df_segmentos, titulo_pt)
    df_resumo["titulo_pt"] = titulo_pt

    df_segmentos.to_csv(roteiro_path, index=False)
    df_resumo.to_csv(
        path_tale_resumes / f"resumo_historia_conto_{index}.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # 6) Pausas de som de fundo
    # ------------------------------------------------------------------
    resultados_pausas = []

    for parte in sorted(df_segmentos["parte"].unique()):
        df_parte = df_segmentos[df_segmentos["parte"] == parte].copy()
        segmentos_fmt = formatar_segmentos_parte(df_parte)

        entrada = {"segmentos_formatados": segmentos_fmt}
        out = chain_som.invoke(entrada)

        justificativa = getattr(out, "justificativa", out["justificativa"])
        lista_pausas = getattr(out, "lista_pausas", out["lista_pausas"])

        resultados_pausas.append(
            {
                "parte": parte,
                "justificativa": justificativa,
                "lista_pausas": lista_pausas,
            }
        )

    rows_pausas = [
        {
            "parte": int(r["parte"]),
            "ordem": p["ordem_pausa"],
            "descricao": p["descricao"],
            "justificativa": r["justificativa"],
        }
        for r in resultados_pausas
        for p in (r.get("lista_pausas") or [])
    ]

    df_pausas = pd.DataFrame(rows_pausas)
    df_pausas.to_csv(
        path_tale_root / f"pausas_som_fundo_conto_{index}.csv",
        index=False,
    )

    if not df_pausas.empty:
        df_pausas["ordem"] = df_pausas["ordem"].astype(float)
        df_pausas["canal"] = "pausa_fala"
        df_pausas["sexo_canal"] = "M/F"
        df_pausas["texto"] = ""
        df_pausas["nota"] = np.nan
        columns = df_segmentos.columns.tolist()
        df_pausas = df_pausas[columns]
    else:
        df_pausas = pd.DataFrame(columns=df_segmentos.columns)

    df_segmentos_com_pausas = combinar_segmentos_com_pausas(df_segmentos, df_pausas)
    df_segmentos_com_pausas.fillna(" ", inplace=True)
    df_segmentos_com_pausas.to_csv(
        path_tale_root / f"roteiro_audio_com_pausas_conto_{index}.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # 7) Imagens internas + principal
    # ------------------------------------------------------------------
    resumo_curto = df_resumo.loc[df_resumo["indice"] == index, "resumo_curto"].values[0]
    resumo_historia = df_resumo.loc[df_resumo["indice"] == index, "resumo"].values[0]
    titulo_pt = df_resumo["titulo_pt"].values[0]

    df_figuras_internas = get_desc_intern_images(
        df_segmentos_com_pausas, chain_fig, resumo_curto
    )
    df_imagem_principal = build_imagem_principal_chain(
        titulo_pt, resumo_historia, chain_img
    )

    df_figuras = pd.concat(
        [df_imagem_principal, df_figuras_internas],
        ignore_index=True,
    )
    df_figuras.to_csv(
        path_tale_root / f"descricoes_imagens_conto_{index}.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # 8) Fonemas e roteiro final
    # ------------------------------------------------------------------
    df_segmentos_finais, df_fonemas_conto, dict_fonema_global = gerar_fonemas_conto(
        index,
        df_resumo,
        df_segmentos_com_pausas,
    )

    df_segmentos_finais.to_csv(
        path_tale_root / f"roteiro_audio_final_conto_{index}.csv",
        index=False,
    )
    df_fonemas_conto.to_csv(
        path_tale_root / f"fonemas_conto_{index}.csv",
        index=False,
    )

    return {
        "df_contos": df_contos,
        "df_chunks_index": df_chunks_index,
        "df_resumo_chunk": df_resumo_chunk,
        "df_resumo": df_resumo,
        "df_segmentos": df_segmentos,
        "df_pausas": df_pausas,
        "df_segmentos_com_pausas": df_segmentos_com_pausas,
        "df_figuras": df_figuras,
        "df_segmentos_finais": df_segmentos_finais,
        "df_fonemas_conto": df_fonemas_conto,
        "dict_fonema_global": dict_fonema_global,
    }
