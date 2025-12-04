from prompts.tales.module import (SYSTEM_PROMPT, HUMAN_PROMPT_HEAD, 
                                  HUMAN_PROMPT_PREVIOUS, HUMAN_PROMPT_TAIL)

from typing import Any, List, Dict
import pandas as pd
import numpy as np

def format_human_prompt(titulo: str, parte_atual: int,
                        total_partes: int, trecho_atual: str,
                        info_previa: str = "",
                        info_contorno_anterior: str = "",
                        hide_previous_info: bool = False
                        ) -> str:
    
    prompt = HUMAN_PROMPT_HEAD.format(
        titulo=titulo,
        parte_atual=parte_atual,
        total_partes=total_partes
    )

    if not hide_previous_info:
        prompt += HUMAN_PROMPT_PREVIOUS.format(
            info_previa=info_previa,
            info_contorno_anterior=info_contorno_anterior
        )
    prompt += HUMAN_PROMPT_TAIL.format(
        trecho_atual=trecho_atual
    )
    return prompt


def canais_unicos_por_ordem(roteiro: Any) -> List[Dict[str, Any]]:
    """
    Recebe um RoteiroAudio (Pydantic) ou dict equivalente e retorna
    uma lista de dicts com:
      - canal
      - sexo_canal (da primeira aparição)
      - count
      - primeira_aparicao (índice do primeiro segmento onde aparece)
    ordenada pela ordem de primeira aparição.
    """

    if hasattr(roteiro, "segmentos"):
        segmentos = roteiro.segmentos               # Pydantic
    else:
        segmentos = roteiro["segmentos"]            # dict

    primeira_aparicao: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    sexo_por_canal: Dict[str, str] = {}

    for i, seg in enumerate(segmentos):
        if hasattr(seg, "canal"):
            canal = seg.canal
            sexo = getattr(seg, "sexo_canal", "M/F")
        else:
            canal = seg["canal"]
            sexo = seg.get("sexo_canal", "M/F")

        if canal not in primeira_aparicao:
            primeira_aparicao[canal] = i
            counts[canal] = 0
            sexo_por_canal[canal] = sexo

        counts[canal] += 1

    canais_ordenados = sorted(
        primeira_aparicao.keys(),
        key=lambda c: primeira_aparicao[c],
    )

    resultado = [
        {
            "canal": canal,
            "sexo_canal": sexo_por_canal[canal],
            "count": counts[canal],
            "primeira_aparicao": primeira_aparicao[canal],
        }
        for canal in canais_ordenados
    ]

    return resultado


def adicionar_titulo_em_segmentos(
    df_segmentos: pd.DataFrame,
    titulo_pt: str,
    canal_titulo: str = "titulo",
    sexo_canal: str = "M/F",
    parte_titulo: int | None = None,
) -> pd.DataFrame:
    """
    Adiciona uma linha de título em df_segmentos.

    - parte: por padrão usa a menor parte do df (ex.: 0).
    - ordem: min(ordem) - 1
    - canal: canal_titulo (default "titulo")
    - sexo_canal: sexo_canal (default "M/F")
    - texto: titulo_pt
    - nota: NaN

    Retorna um NOVO DataFrame (não muda o original in-place).
    """
    if df_segmentos.empty:
        raise ValueError("df_segmentos está vazio, não há como calcular ordem mínima.")

    min_ordem = int(df_segmentos["ordem"].min())

    if parte_titulo is None:
        parte_titulo = int(df_segmentos["parte"].min())

    nova_linha = {
        "parte": parte_titulo,
        "ordem": min_ordem - 1,
        "canal": canal_titulo,
        "sexo_canal": sexo_canal,
        "texto": titulo_pt,
        "nota": np.nan,
    }

    df_out = pd.concat(
        [pd.DataFrame([nova_linha]), df_segmentos],
        ignore_index=True,
    )

    df_out = (
        df_out.sort_values(["parte", "ordem"], ascending=[True, True])
              .reset_index(drop=True)
    )

    return df_out


def formatar_segmentos_parte(df_parte: pd.DataFrame) -> str:
    """
    Recebe um df apenas com uma parte (colunas: parte, ordem, canal, texto, ...)
    e devolve um texto formatado para ser usado no prompt de som de fundo.

    Formato de cada linha:
    Ordem X | Canal: Y | Texto: ...
    """
    linhas = []
    df_parte_ordenado = df_parte.sort_values("ordem")

    for row in df_parte_ordenado.itertuples():
        linhas.append(
            f"Ordem {int(row.ordem)} | Canal: {row.canal} | Texto: {row.texto}"
        )

    return "\n".join(linhas)


def combinar_segmentos_com_pausas(
    df_segmentos: pd.DataFrame,
    df_pausas: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combina df_segmentos com df_pausas, garante:
    - pausa logo após o título (se a primeira linha for 'titulo' e não houver pausa em seguida);
    - pausa no fim (se a última linha não for 'pausa_fala');
    - 'ordem' é reatribuída como o índice final (0, 1, 2, ...).

    Retorna um NOVO DataFrame.
    """
    # junta e ordena por parte e ordem
    df_seg = df_segmentos.copy()
    df_pau = df_pausas.copy()

    df = (
        pd.concat([df_seg, df_pau], ignore_index=True)
          .sort_values(["parte", "ordem"])
          .reset_index(drop=True)
    )

    # pausa logo após o título
    if len(df) > 0 and df.loc[0, "canal"] == "titulo":
        if len(df) == 1 or df.loc[1, "canal"] != "pausa_fala":
            pausa_ini = df.iloc[[0]].copy()
            pausa_ini["canal"] = "pausa_fala"
            pausa_ini["sexo_canal"] = "M/F"
            pausa_ini["texto"] = ""
            pausa_ini["nota"] = np.nan
            df = pd.concat(
                [df.iloc[:1], pausa_ini, df.iloc[1:]],
                ignore_index=True,
            )

    # pausa no fim
    if len(df) > 0 and df.loc[len(df) - 1, "canal"] != "pausa_fala":
        pausa_fim = df.iloc[[-1]].copy()
        pausa_fim["canal"] = "pausa_fala"
        pausa_fim["sexo_canal"] = "M/F"
        pausa_fim["texto"] = ""
        pausa_fim["nota"] = np.nan
        df = pd.concat([df, pausa_fim], ignore_index=True)

    # reatribui 'ordem' como índice final
    df["ordem"] = df.index.astype(int)

    return df


def get_desc_intern_images(df_segmentos_com_pausas: pd.DataFrame,
                           chain_fig: Any,
                           resumo_curto: str) -> List[Dict[str, Any]]:
    """
    Para cada parte em df_segmentos_com_pausas, formata os segmentos
    e chama o chain_fig para obter a lista de figuras / descrições de imagem.

    Retorna uma lista de dicts com:
      - parte
      - lista_figuras (resultado do chain)
    """
    resultados_figuras = []

    for parte in sorted(df_segmentos_com_pausas["parte"].unique()):
        df_parte = df_segmentos_com_pausas[df_segmentos_com_pausas["parte"] == parte].copy()
        segmentos_fmt = formatar_segmentos_parte(df_parte)

        entrada = {
            "resumo_curto": resumo_curto,
            "segmentos_formatados": segmentos_fmt,
        }

        out = chain_fig.invoke(entrada)
        lista_figuras = getattr(out, "lista_figuras", out["lista_figuras"])

        resultados_figuras.append(
            {
                "parte": parte,
                "lista_figuras": lista_figuras,
            }
        )

    
    rows_fig = [
        {
            "parte": int(r["parte"]),
            "ordem": f["ordem_figura"],
            "descricao_figura": f["descricao_figura"],
        }
        for r in resultados_figuras
        for f in (r.get("lista_figuras") or [])
    ]

    df_figuras = pd.DataFrame(rows_fig)
    return df_figuras

################################ Cadeia para gerar imagem principal ##################################
def build_imagem_principal_chain(titulo_pt_in: str, resumo_conto: str, chain_img: Any):
    entrada = {
        "titulo_pt": titulo_pt_in,
        "resumo_conto": resumo_conto,
    }

    out = chain_img.invoke(entrada)

    # titulo_pt_final = getattr(out, "titulo_pt", out["titulo_pt"])
    descricao_figura = getattr(out, "descricao_figura", out["descricao_figura"])
    parte = 0
    ordem = 0
    row = pd.DataFrame([{
        "parte": parte,
        "ordem": ordem,
        "descricao_figura": descricao_figura,
    }])

    return row
