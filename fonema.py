from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from prompts.tales.module import (
    FONEMA_SYSTEM_PROMPT,
    FONEMA_HUMAN_PROMPT,
    fonema_parser,
)
from aux import formatar_segmentos_parte 
import pandas as pd

def build_fonema_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=FONEMA_SYSTEM_PROMPT),
            ("human", FONEMA_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        response_mime_type="application/json",
    )

    return prompt | model | fonema_parser


def conta_chaves(d):
    if isinstance(d, dict):
        return len(d)
    return 0

def gerar_fonemas_conto(index: int,
                         df_resumo: pd.DataFrame,
                         df_segmentos: pd.DataFrame):
    df_segmentos_com_pausas = df_segmentos.copy()
    chain_fonema = build_fonema_chain()

    # resumo curto do conto
    resumo_curto = df_resumo.loc[df_resumo["indice"] == index, "resumo_curto"].values[0]

    dict_fonema_global: dict[str, str] = {}
    linhas_all_partes = []

    for parte in sorted(df_segmentos_com_pausas["parte"].unique()):
        df_parte = df_segmentos_com_pausas[df_segmentos_com_pausas["parte"] == parte].copy()

        # Ignorar pausas_fala (não têm texto útil):
        df_parte_texto = df_parte[df_parte["canal"] != "pausa_fala"].copy()

        segmentos_fmt = formatar_segmentos_parte(df_parte_texto)

        if dict_fonema_global:
            dict_prev_str = "\n".join(
                f"{orig} -> {fon}" for orig, fon in dict_fonema_global.items()
            )
        else:
            dict_prev_str = "Nenhum mapeamento definido ainda."

        entrada = {
            "resumo_curto": resumo_curto,
            "dict_fonema_prev": dict_prev_str,
            "segmentos_formatados": segmentos_fmt,
        }

        out = chain_fonema.invoke(entrada)
        linhas = getattr(out, "linhas", out["linhas"])

        for linha in linhas:
            # linha pode ser BaseModel ou dict
            if hasattr(linha, "dict"):
                linha_dict = linha.dict()
            else:
                linha_dict = linha

            ordem = int(linha_dict["ordem"])
            texto = linha_dict["texto"]
            texto_fonema = linha_dict["texto_fonema"]
            dict_fonema = linha_dict.get("dict_fonema", {}) or {}

            # guarda linha
            linhas_all_partes.append(
                {
                    "parte": parte,
                    "ordem": ordem,
                    "texto": texto,
                    "texto_fonema": texto_fonema,
                    "dict_fonema": dict_fonema,
                }
            )

            # atualiza dicionário global SEM sobrescrever mapeamentos antigos
            for orig, fon in dict_fonema.items():
                if orig not in dict_fonema_global:
                    dict_fonema_global[orig] = fon
                # se já existir, mantemos o fonema antigo

    # DataFrame final com todas as linhas
    df_fonemas = pd.DataFrame(linhas_all_partes).sort_values(["parte", "ordem"]).reset_index(drop=True)
    df_fonemas["n_chaves"] = df_fonemas["dict_fonema"].apply(conta_chaves)
    df_fonemas = df_fonemas[df_fonemas["n_chaves"] > 0].reset_index(drop=True)

    # mapa (parte, ordem) -> texto_fonema
    mapa_fonema = {
        (row.parte, row.ordem): row.texto_fonema
        for row in df_fonemas.itertuples()
    }

    # começa igual ao texto original
    df_segmentos_com_pausas["texto_fonema"] = df_segmentos_com_pausas["texto"].copy()

    # sobrescreve só onde houver entrada em df_fonemas
    df_segmentos_com_pausas["texto_fonema"] = [
        mapa_fonema.get((row.parte, row.ordem), row.texto)
        for row in df_segmentos_com_pausas.itertuples()
    ]

    df_segmentos_com_pausas["texto_fonema"] = (
        df_segmentos_com_pausas["texto_fonema"]
        .fillna(" ")
        .astype(str)
        .str.replace(r"[\-\u2013\u2014]", " ", regex=True)  # - , – , —
    )

    return df_segmentos_com_pausas, df_fonemas, dict_fonema_global

