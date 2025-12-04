from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import List, Optional, Any
from langchain_core.messages import SystemMessage
import pandas as pd
from prompts.tales.module import (
    SYSTEM_PROMPT,
    parser,  # JsonOutputParser de ChunkResumo
    INFO_PREVIA_SYSTEM_PROMPT,
    INFO_PREVIA_HUMAN_PROMPT,
    info_previa_parser,
    RESUMO_HISTORIA_HUMAN,
    RESUMO_HISTORIA_SYSTEM,
    resumo_historia_parser
)
from aux import format_human_prompt
from dotenv import load_dotenv
load_dotenv()


################################ Cadeia para gerar info prévia ##################################
def build_info_previa_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=INFO_PREVIA_SYSTEM_PROMPT),
            ("human", INFO_PREVIA_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        response_mime_type="application/json",
    )

    return prompt | model | info_previa_parser


def gerar_info_previa(
    resumos_anteriores: List[str],
    chain_info: Optional[Any] = None,
) -> str:
    if not resumos_anteriores:
        return ""

    if len(resumos_anteriores) == 1:
        return f"Resumo parte 1: {resumos_anteriores[0]}"

    if chain_info is None:
        chain_info = build_info_previa_chain()

    resumos_formatados = "\n".join(
        f"Resumo parte {i+1}: {r}"
        for i, r in enumerate(resumos_anteriores)
    )

    out = chain_info.invoke({"resumos_formatados": resumos_formatados})
    info_previa = getattr(out, "info_previa", out["info_previa"])
    return info_previa.strip()

################################ Cadeia para gerar resumo do chunk ##################################
def build_tales_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            ("human", "{human_prompt}"),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        response_mime_type="application/json",
    )

    return prompt | model | parser

################################ Gera o DataFrame de resumos por chunk ##################################
def get_df_resumo_chunk(df_chunks_index: pd.DataFrame) -> pd.DataFrame:
    chain_chunk = build_tales_chain()
    chain_info = build_info_previa_chain()

    df = df_chunks_index.sort_values("parte").copy()

    resumos_anteriores = []
    info_previa_atual = ""          # parte 1 começa sem info_previa
    info_contorno_anterior = ""

    total_partes = int(df["parte"].max())

    resumos_chunk = []
    infos_contorno = []
    infos_previas_usadas = []      

    for _, row in df.iterrows():
        parte_atual = int(row["parte"])
        hide_previous_info = (parte_atual == 1)
        print(f"Parte {parte_atual}/{total_partes}")

        human_prompt = format_human_prompt(
            titulo=row["titulo"],
            parte_atual=parte_atual,
            total_partes=total_partes,
            trecho_atual=row["texto"],
            info_previa=info_previa_atual,
            info_contorno_anterior=info_contorno_anterior,
            hide_previous_info=hide_previous_info,
        )

        # guarda a info_previa que FOI usada para esta parte
        infos_previas_usadas.append(info_previa_atual)

        out = chain_chunk.invoke({"human_prompt": human_prompt})
        resumo_chunk = getattr(out, "resumo_chunk", out["resumo_chunk"])
        info_contorno = getattr(out, "info_contorno", out["info_contorno"])

        resumos_chunk.append(resumo_chunk)
        infos_contorno.append(info_contorno)

        # contexto para próxima parte
        resumos_anteriores.append(resumo_chunk)
        info_contorno_anterior = info_contorno

        if parte_atual < total_partes:
            info_previa_atual = gerar_info_previa(resumos_anteriores, chain_info)

    df["resumo_chunk"] = resumos_chunk
    df["info_contorno"] = infos_contorno
    df["info_previa_usada"] = infos_previas_usadas

    return df


############################ Cadeia para gerar resumo completo da história ############################
def build_resumo_historia_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=RESUMO_HISTORIA_SYSTEM),
            ("human", RESUMO_HISTORIA_HUMAN),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        response_mime_type="application/json",
    )

    return prompt | model | resumo_historia_parser

def contar_palavras_caracteres(texto: str) -> tuple[int, int]:
    if not isinstance(texto, str) or not texto.strip():
        return 0, 0
    n_palavras = len(texto.split())
    n_caracteres = len(texto)
    return n_palavras, n_caracteres

def gerar_resumos_historia_df(
    df_chunks: pd.DataFrame,
    df_contos: pd.DataFrame,
    indice: int,
) -> pd.DataFrame:
    """
    df_chunks: contém vários contos em partes (inclui coluna 'indice')
               precisa ter: ['indice', 'titulo', 'parte', 'resumo_chunk']
    df_contos: contém todos os contos inteiros
               precisa ter: ['indice', 'titulo', 'texto', 'n_palavras', 'n_caracteres']
    indice:   id do conto que queremos resumir
    """
    chain = build_resumo_historia_chain()

    # filtra pelo índice
    df_c = df_chunks[df_chunks["indice"] == indice].sort_values("parte").copy()
    df_t = df_contos[df_contos["indice"] == indice].copy()

    if df_c.empty or df_t.empty:
        raise ValueError(f"Índice {indice} não encontrado em df_chunks ou df_contos.")

    titulo = df_c["titulo"].iloc[0]

    # monta texto com resumos por parte
    resumos_formatados = "\n".join(
        f"Resumo parte {int(row.parte)}: {row.resumo_chunk}"
        for row in df_c.itertuples()
    )

    # chama LLM
    out = chain.invoke({"resumos_formatados": resumos_formatados})
    resumo_longo = getattr(out, "resumo_longo", out["resumo_longo"]).strip()
    resumo_curto = getattr(out, "resumo_curto", out["resumo_curto"]).strip()

    n_pal_resumo, n_car_resumo = contar_palavras_caracteres(resumo_longo)
    n_pal_resumo_curto, n_car_resumo_curto = contar_palavras_caracteres(resumo_curto)

    row_texto = df_t[["indice", "titulo", "texto", "n_palavras", "n_caracteres"]].iloc[0]

    dados = {
        "indice": int(row_texto["indice"]),
        "titulo": row_texto["titulo"],
        "texto": row_texto["texto"],
        "n_palavras": int(row_texto["n_palavras"]),
        "n_caracteres": int(row_texto["n_caracteres"]),
        "resumo": resumo_longo,
        "n_palavras_resumo": n_pal_resumo,
        "n_caracteres_resumo": n_car_resumo,
        "resumo_curto": resumo_curto,
        "n_palavras_resumo_curto": n_pal_resumo_curto,
        "n_caracteres_resumo_curto": n_car_resumo_curto,
    }

    return pd.DataFrame([dados])
