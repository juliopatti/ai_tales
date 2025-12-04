from prompts.tales.module import (
    ROTEIRO_AUDIO_SYSTEM_PROMPT,
    ROTEIRO_AUDIO_HUMAN_PROMPT,
    roteiro_audio_parser,
    ROTEIRO_AUDIO_SYSTEM_PROMPT_MULTI,
    ROTEIRO_AUDIO_HUMAN_MULTI,
    roteiro_audio_parser,
    TITULO_SYSTEM_PROMPT,
    TITULO_HUMAN_PROMPT,
    titulo_traduzido_parser,
    SOM_FUNDO_SYSTEM_PROMPT,
    SOM_FUNDO_HUMAN_PROMPT,
    som_fundo_parser,
)
from aux import formatar_segmentos_parte
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import pandas as pd
from typing import Any, List
import os


def get_tale_data(index: int, 
                  df_contos: pd.DataFrame, 
                  df_resumo: pd.DataFrame, 
                  df_resumo_chunks: pd.DataFrame, 
                  parte: int=None):
    titulo = df_contos.loc[df_contos["indice"] == index, "titulo"].values[0]
    resumo_breve = df_resumo.loc[df_resumo["indice"] == index, "resumo_curto"].values[0]
    if parte:
        df_tale = df_resumo_chunks[df_resumo_chunks["indice"] == index]
        resumo_ate_agora = df_tale.loc[parte,'info_previa_usada']
        texto_original = df_resumo_chunks.loc[df_resumo_chunks["indice"] == index, "texto"].values[parte]
        return titulo, resumo_breve, texto_original, resumo_ate_agora
    texto_original = df_resumo_chunks.loc[df_resumo_chunks["indice"] == index, "texto"].values[0]
    return titulo, resumo_breve, texto_original

def build_roteiro_audio_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=ROTEIRO_AUDIO_SYSTEM_PROMPT),
            ("human", ROTEIRO_AUDIO_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        response_mime_type="application/json",
    )

    return prompt | model | roteiro_audio_parser

def get_first_roteiro(index, df_contos, df_resumo, df_resumo_chunks):
    titulo, resumo_breve, texto_original = get_tale_data(index, df_contos, df_resumo, df_resumo_chunks)
    chain_roteiro = build_roteiro_audio_chain()

    roteiro = chain_roteiro.invoke(
    {
        "titulo": titulo,
        "resumo_breve": resumo_breve,
        "trecho_original": texto_original, # 1 chunk por enquanto
    }
    )
    return roteiro

def build_roteiro_audio_chain_multi():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=ROTEIRO_AUDIO_SYSTEM_PROMPT_MULTI),
            ("human", ROTEIRO_AUDIO_HUMAN_MULTI),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        response_mime_type="application/json",
    )

    return prompt | model | roteiro_audio_parser

def calcular_ordem_inicial(roteiros_anteriores: List[Any]) -> int:
    """
    Dado uma lista de roteiros anteriores (RoteiroAudio ou dict equivalente),
    devolve o próximo número de ordem a ser usado.
    """
    if not roteiros_anteriores:
        return 1

    max_ordem = 0
    for r in roteiros_anteriores:
        segmentos = r.segmentos if hasattr(r, "segmentos") else r["segmentos"]
        for seg in segmentos:
            if hasattr(seg, "ordem"):
                o = seg.ordem
            else:
                o = seg["ordem"]
            if o > max_ordem:
                max_ordem = o

    return max_ordem + 1

def formatar_canais_anteriores(roteiros_anteriores: List[Any]) -> str:
    """
    Retorna uma string com os nomes dos canais que já apareceram, um por linha,
    na ordem de primeira aparição.
    """
    canais_primeira_ordem = {}
    idx = 0

    for r in roteiros_anteriores:
        segmentos = r.segmentos if hasattr(r, "segmentos") else r["segmentos"]
        for seg in segmentos:
            if hasattr(seg, "canal"):
                canal = seg.canal
            else:
                canal = seg["canal"]

            if canal not in canais_primeira_ordem:
                canais_primeira_ordem[canal] = idx
                idx += 1

    if not canais_primeira_ordem:
        return "nenhum ainda"

    canais_ordenados = sorted(
        canais_primeira_ordem.keys(),
        key=lambda c: canais_primeira_ordem[c],
    )

    linhas = [f"- {canal}" for canal in canais_ordenados]
    return "\n".join(linhas)


def formatar_segmentos_recentes(roteiros_anteriores: List[Any], n_ultimos: int = 5) -> str:
    """
    Retorna uma string com os últimos N segmentos gerados, em ordem cronológica,
    cada um em uma linha.
    """
    todos_segmentos = []
    for r in roteiros_anteriores:
        segmentos = r.segmentos if hasattr(r, "segmentos") else r["segmentos"]
        todos_segmentos.extend(segmentos)

    if not todos_segmentos:
        return "nenhum ainda"

    ultimos = todos_segmentos[-n_ultimos:]

    linhas = []
    for seg in ultimos:
        if hasattr(seg, "ordem"):
            ordem = seg.ordem
            canal = seg.canal
            texto = seg.texto
        else:
            ordem = seg["ordem"]
            canal = seg["canal"]
            texto = seg["texto"]

        linhas.append(f"[ordem {ordem} | canal: {canal}] {texto}")

    return "\n".join(linhas)



def roteiros_para_dataframe(roteiros: List[Any]) -> pd.DataFrame:
    """
    Achata uma lista de roteiros (RoteiroAudio ou dict equivalente)
    em um DataFrame com os segmentos.

    Colunas:
      - parte           -> índice do roteiro na lista (1, 2, 3, ...)
      - ordem           -> ordem global do segmento
      - canal
      - sexo_canal
      - texto
      - nota
    """
    linhas = []

    for idx_parte, r in enumerate(roteiros):
        segmentos = r.segmentos if hasattr(r, "segmentos") else r["segmentos"]

        for seg in segmentos:
            if hasattr(seg, "ordem"):
                ordem = seg.ordem
                canal = seg.canal
                sexo = getattr(seg, "sexo_canal", "M/F")
                texto = seg.texto
                nota = seg.nota
            else:
                ordem = seg["ordem"]
                canal = seg["canal"]
                sexo = seg.get("sexo_canal", "M/F")
                texto = seg["texto"]
                nota = seg.get("nota")

            linhas.append(
                {
                    "parte": idx_parte,
                    "ordem": ordem,
                    "canal": canal,
                    "sexo_canal": sexo,
                    "texto": texto,
                    "nota": nota,
                }
            )

    df_seg = pd.DataFrame(linhas)
    return df_seg


def get_outros_roteiros(n_chunks: int, 
                        index: int, 
                        df_contos: pd.DataFrame, 
                        df_resumo: pd.DataFrame, 
                        df_tale: pd.DataFrame, 
                        first_roteiro: Any) -> pd.DataFrame:
    roteiros_anteriores = [first_roteiro]
    for parte in range(1, n_chunks):
        print(f"Parte {parte+1}/{n_chunks}")
        titulo, resumo_breve, texto_original, resumo_ate_agora = get_tale_data(
            index, df_contos, df_resumo, df_tale, parte
        )

        chain_multi = build_roteiro_audio_chain_multi()
        ordem_inicial = calcular_ordem_inicial(roteiros_anteriores)
        canais_anteriores = formatar_canais_anteriores(roteiros_anteriores)
        segmentos_recentes = formatar_segmentos_recentes(roteiros_anteriores, n_ultimos=5)

        roteiro_atual = chain_multi.invoke(
            {
                "titulo": titulo,
                "resumo_breve": resumo_breve,
                "resumo_ate_agora": resumo_ate_agora,
                "canais_anteriores": canais_anteriores,
                "segmentos_recentes": segmentos_recentes,
                "ordem_inicial": ordem_inicial,
                "trecho_original": texto_original,
            }
        )
        roteiros_anteriores.append(roteiro_atual)
        df_segmentos = roteiros_para_dataframe(roteiros_anteriores)

        # Persiste o progresso parcial
        os.makedirs(f"results/tale_{index}", exist_ok=True)
        df_segmentos.to_csv(f"results/tale_{index}/roteiro_audio_conto_{index}_partial_{parte}.csv", index=False)

    df_segmentos = roteiros_para_dataframe(roteiros_anteriores)
    return df_segmentos



# ------- construir a chain de tradução de título --------
def build_traducao_titulo_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=TITULO_SYSTEM_PROMPT),
            ("human", TITULO_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",          # usei a versão "normal", não lite
        response_mime_type="application/json",
    )

    return prompt | model | titulo_traduzido_parser



# ---------- construir a chain de som de pausa ----------
def build_som_fundo_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=SOM_FUNDO_SYSTEM_PROMPT),
            ("human", SOM_FUNDO_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",   # ou outro que você estiver usando
        response_mime_type="application/json",
    )

    return prompt | model | som_fundo_parser

chain_som = build_som_fundo_chain()




