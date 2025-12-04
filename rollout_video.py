from __future__ import annotations

import base64
from pathlib import Path
from typing import List

import ffmpeg
import pandas as pd
import soundfile as sf
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI, Modality

# =====================================================================
# CONFIG BÁSICA
# =====================================================================

PROJECT_DIR = Path(__file__).resolve().parent


# =====================================================================
# 1) GEMINI: GERAR IMAGEM A PARTIR DE PROMPT
# =====================================================================

def _load_api_key(env_path: str | Path = PROJECT_DIR / ".env") -> str:
    load_dotenv(env_path)
    import os

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY não encontrado. "
            "Defina no seu .env (na raiz do projeto) ou no ambiente."
        )
    return api_key


def _get_image_base64_from_response(response: AIMessage) -> str:
    """
    Procura no response.content um bloco com 'image_url'
    e retorna apenas a parte base64.
    """
    for block in response.content:
        if isinstance(block, dict) and block.get("image_url"):
            url = block["image_url"].get("url", "")
            return url.split(",")[-1]

    raise RuntimeError(
        f"Não foi possível encontrar 'image_url' na resposta:\n{response.content}"
    )


def generate_image_from_prompt(
    prompt: str,
    output_path: str | Path,
    model_name: str = "gemini-2.5-flash-image",
) -> Path:
    """
    Gera uma imagem a partir de um prompt usando Gemini e salva em PNG.
    """
    api_key = _load_api_key()

    model = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.7,
        max_retries=2,
        google_api_key=api_key,
    )

    message = {
        "role": "user",
        "content": prompt,
    }

    response = model.invoke(
        [message],
        response_modalities=[Modality.TEXT, Modality.IMAGE],
    )

    image_base64 = _get_image_base64_from_response(response)

    img_bytes = base64.b64decode(image_base64)
    output_path = Path(output_path)
    output_path.write_bytes(img_bytes)

    print(f"Imagem salva em: {output_path}")
    return output_path


# =====================================================================
# 2) GERAR IMAGENS PARA UM INDEX
# =====================================================================

def generate_images_for_index(index: int, show: bool = False) -> List[Path]:
    """
    Gera uma imagem por linha de
    results/tale_{index}/descricoes_imagens_conto_{index}.csv
    usando generate_image_from_prompt.

    Se show=True, imprime a descrição e plota a imagem gerada (notebook).
    """
    csv_path = PROJECT_DIR / f"results/tale_{index}/descricoes_imagens_conto_{index}.csv"
    images_dir = PROJECT_DIR / f"results/tale_{index}/images"
    images_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    if show:
        from IPython.display import display, Image as IPyImage  # só se precisar mostrar

    paths_gerados: List[Path] = []

    for row in df.itertuples():
        parte = int(row.parte)
        ordem = int(row.ordem)
        descricao = str(row.descricao_figura)

        prompt = (
            "Ilustração em estilo pintura digital, cinematográfica, "
            "baseada na seguinte descrição de cena em português. "
            "Atenção: NÃO inclua nenhum texto, letras, legendas, números "
            "ou palavras na imagem. Apenas a cena visual.\n"
            f"{descricao}"
        )

        out_name = f"fig_t{index}_parte{parte}_ordem{ordem}.png"
        out_path = images_dir / out_name

        generate_image_from_prompt(
            prompt=prompt,
            output_path=out_path,
            model_name="gemini-2.5-flash-image",
        )

        paths_gerados.append(out_path)

        if show:
            print(f"\nparte={parte}, ordem={ordem}")
            print("descrição:", descricao)
            display(IPyImage(filename=str(out_path)))

    return paths_gerados


# =====================================================================
# 3) SRT – LEGENDAS A PARTIR DE TIMELINE + ROTEIRO
# =====================================================================

def _sec_to_srt_time(t: float) -> str:
    """Converte segundos (float) para HH:MM:SS,mmm (formato SRT)."""
    if t < 0:
        t = 0.0
    h = int(t // 3600)
    t -= h * 3600
    m = int(t // 60)
    t -= m * 60
    s = int(t)
    ms = int(round((t - s) * 1000))
    if ms >= 1000:
        ms -= 1000
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def create_subtitles_srt_for_index(index: int) -> Path:
    """
    Gera um arquivo SRT em:
      results/tale_{index}/subtitles_conto_{index}.srt

    Usa:
      - timeline_audio_conto_{index}.csv (ordem, inicio_seg, fim_seg)
      - roteiro_audio_final_conto_{index}.csv (ordem, texto, canal)
    """
    tale_dir = PROJECT_DIR / f"results/tale_{index}"

    timeline_path = tale_dir / f"timeline_audio_conto_{index}.csv"
    roteiro_path = tale_dir / f"roteiro_audio_final_conto_{index}.csv"

    if not timeline_path.exists():
        raise FileNotFoundError(f"Timeline não encontrada: {timeline_path}")
    if not roteiro_path.exists():
        raise FileNotFoundError(f"Roteiro não encontrado: {roteiro_path}")

    df_timeline = pd.read_csv(timeline_path)
    df_roteiro = pd.read_csv(roteiro_path)

    df_timeline = df_timeline[["ordem", "inicio_seg", "fim_seg"]]
    df_roteiro = df_roteiro[["ordem", "canal", "texto"]]

    df = df_timeline.merge(df_roteiro, on="ordem", how="left")

    df = df[
        (df["canal"] != "pausa_fala")
        & df["texto"].astype(str).str.strip().ne("")
    ].copy()

    df = df.sort_values("inicio_seg").reset_index(drop=True)

    srt_path = tale_dir / f"subtitles_conto_{index}.srt"

    with srt_path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(df.itertuples(), start=1):
            start = float(row.inicio_seg)
            end = float(row.fim_seg)

            start_str = _sec_to_srt_time(start)
            end_str = _sec_to_srt_time(end)

            text = str(row.texto).replace("\r", " ").replace("\n", " ").strip()

            f.write(f"{i}\n")
            f.write(f"{start_str} --> {end_str}\n")
            f.write(text + "\n\n")

    print(f"SRT gerado em: {srt_path}")
    return srt_path


# =====================================================================
# 4) VÍDEO: SLIDESHOW + ÁUDIO + LEGENDAS
# =====================================================================

def create_video_slideshow_for_index(
    index: int,
    audio_filename: str | None = None,
    fade_duration: float = 1.0,
    fps: int = 5,
    resolution: tuple[int, int] | None = (1920, 1080),
    add_subtitles: bool = True,
) -> Path:
    tale_dir = PROJECT_DIR / f"results/tale_{index}"
    images_dir = tale_dir / "images"

    # áudio
    if audio_filename is None:
        audio_path = tale_dir / f"audiobook_conto_{index}_com_musica.wav"
    else:
        audio_path = tale_dir / audio_filename

    if not audio_path.exists():
        raise FileNotFoundError(f"Áudio não encontrado: {audio_path}")

    # timeline
    timeline_path = tale_dir / f"timeline_audio_conto_{index}.csv"
    if not timeline_path.exists():
        raise FileNotFoundError(f"Timeline não encontrada: {timeline_path}")
    df_timeline = pd.read_csv(timeline_path)

    # descrições / imagens
    desc_path = tale_dir / f"descricoes_imagens_conto_{index}.csv"
    if not desc_path.exists():
        raise FileNotFoundError(f"Descrições não encontradas: {desc_path}")
    df_desc = pd.read_csv(desc_path)

    ordem_to_img: dict[int, Path] = {}
    for r in df_desc.itertuples():
        parte = int(r.parte)
        ordem = int(r.ordem)
        img_path = images_dir / f"fig_t{index}_parte{parte}_ordem{ordem}.png"
        if img_path.exists():
            ordem_to_img[ordem] = img_path

    if not ordem_to_img:
        raise RuntimeError(f"Nenhuma imagem encontrada em {images_dir} para conto {index}.")

    # duração do áudio
    info = sf.info(str(audio_path))
    audio_duration = float(info.duration)

    # slides
    slides = []
    df_ord = (
        df_timeline[df_timeline["ordem"].isin(ordem_to_img.keys())]
        .sort_values("inicio_seg")
        .reset_index(drop=True)
    )

    for i, row in enumerate(df_ord.itertuples()):
        ordem = int(row.ordem)
        start = float(row.inicio_seg)

        if i < len(df_ord) - 1:
            next_start = float(df_ord.iloc[i + 1].inicio_seg)
            end = next_start
        else:
            end = audio_duration

        if start >= audio_duration:
            continue

        end = min(end, audio_duration)
        if end <= start:
            continue

        img_path = ordem_to_img[ordem]
        slides.append((img_path, start, end))

    if not slides:
        raise RuntimeError("Nenhum slide válido (checando tempos vs duração do áudio).")

    video_streams = []
    for img_path, start, end in slides:
        duration = end - start
        if duration <= 0:
            continue

        inp = ffmpeg.input(str(img_path), loop=1, t=duration, framerate=fps)

        if resolution is not None:
            w, h = resolution
            inp = inp.filter("scale", w, -2)

        fade_d = min(fade_duration, duration / 2.0)
        if fade_d > 0:
            inp = inp.filter("fade", type="in", start_time=0, duration=fade_d)
            inp = inp.filter("fade", type="out", start_time=duration - fade_d, duration=fade_d)

        video_streams.append(inp)

    if not video_streams:
        raise RuntimeError("Nenhum vídeo gerado a partir dos slides.")

    # concatena somente vídeo
    vcat = ffmpeg.concat(*video_streams, v=1, a=0).node
    vfinal = vcat[0]

    # gera / usa SRT e queima legenda no vídeo
    if add_subtitles:
        sub_path = tale_dir / f"subtitles_conto_{index}.srt"
        if not sub_path.exists():
            sub_path = create_subtitles_srt_for_index(index)
        vfinal = vfinal.filter("subtitles", str(sub_path))

    # áudio original
    audio_in = ffmpeg.input(str(audio_path))

    out_path = tale_dir / f"video_conto_{index}.mp4"

    out = ffmpeg.output(
        vfinal,
        audio_in,
        str(out_path),
        vcodec="libx264",
        acodec="aac",
        pix_fmt="yuv420p",
        shortest=None,
    )

    ffmpeg.run(out, overwrite_output=True)
    print(f"Vídeo gerado em: {out_path}")
    return out_path


# =====================================================================
# 5) PIPELINE SIMPLES: TUDO JUNTO
# =====================================================================

def rollout_video_for_index(
    index: int,
    generate_images: bool = True,
    add_subtitles: bool = True,
    show_images: bool = False,
) -> Path:
    """
    Pipeline simples:
      1) (opcional) gerar imagens
      2) gerar SRT
      3) criar vídeo com áudio + imagens + legendas
    """
    if generate_images:
        print(f"== Gerando imagens para tale_{index} ==")
        generate_images_for_index(index=index, show=show_images)

    print(f"== Gerando SRT para tale_{index} ==")
    create_subtitles_srt_for_index(index)

    print(f"== Gerando vídeo para tale_{index} ==")
    out_path = create_video_slideshow_for_index(
        index=index,
        add_subtitles=add_subtitles,
    )
    return out_path



