# # from __future__ import annotations

# # import os
# # import re
# # import time
# # from pathlib import Path
# # from typing import Dict, Tuple

# # import numpy as np
# # import pandas as pd
# # import soundfile as sf
# # import torch
# # import torchaudio
# # from TTS.tts.configs.xtts_config import XttsConfig
# # from TTS.tts.models.xtts import Xtts

# # # ================== CONFIG BÁSICA ==================

# # # Assume que este arquivo está dentro de ai_tales/
# # PROJECT_DIR = Path(__file__).resolve().parent

# # # Caminhos relativos a partir de ai_tales
# # CHECKPOINT_DIR = PROJECT_DIR / "XTTS-CML-TTS-ptbr-checkpoints"
# # CONFIG_PATH = CHECKPOINT_DIR / "config.json"

# # REF_AUDIOS: Dict[str, Path] = {
# #     "gabriela": PROJECT_DIR / "sample_loc" / "sample_gabriela.webm",
# #     "colab":    PROJECT_DIR / "sample_loc" / "sample_colab.wav",
# # }


# # # ================== FUNÇÕES AUXILIARES ==================

# # def carregar_roteiro(index: int) -> tuple[pd.DataFrame, str]:
# #     """
# #     Carrega o CSV final do conto e decide qual coluna de texto usar.
# #     Retorna (df_roteiros, texto_col).
# #     """
# #     roteiro_path = PROJECT_DIR / f"results/tale_{index}/roteiro_audio_final_conto_{index}.csv"
# #     if not roteiro_path.exists():
# #         raise FileNotFoundError(f"Roteiro não encontrado: {roteiro_path}")

# #     df_roteiros = pd.read_csv(roteiro_path)

# #     # coluna de texto a ser lida
# #     texto_col = "texto_fonema" if "texto_fonema" in df_roteiros.columns else "texto"
# #     print(f"Usando coluna de texto: {texto_col}")
# #     return df_roteiros, texto_col


# # def escolher_voz(canal: str, sexo_canal: str | float) -> str | None:
# #     """
# #     Retorna o 'nome da voz' (chave em REF_AUDIOS) ou None para pausa.
# #     Regras:
# #       - canal == 'pausa_fala'  -> None  (gera silêncio)
# #       - canal == 'titulo'      -> 'gabriela'
# #       - sexo_canal == 'F'      -> 'gabriela'
# #       - demais                 -> 'colab'
# #     """
# #     if canal == "pausa_fala":
# #         return None
# #     if canal == "titulo":
# #         return "gabriela"
# #     if isinstance(sexo_canal, str) and sexo_canal.strip().upper() == "F":
# #         return "gabriela"
# #     return "colab"


# # def carregar_modelo() -> tuple[Xtts, XttsConfig, int, str]:
# #     """
# #     Carrega o modelo XTTS e devolve (model, config, sample_rate, device).
# #     """
# #     config = XttsConfig()
# #     config.load_json(str(CONFIG_PATH))

# #     model = Xtts.init_from_config(config)
# #     model.load_checkpoint(config, checkpoint_dir=str(CHECKPOINT_DIR), eval=True)
# #     model.eval()
# #     for p in model.parameters():
# #         p.requires_grad = False

# #     device = "cuda" if torch.cuda.is_available() else "cpu"
# #     model = model.to(device=device, dtype=torch.float32)

# #     sr = config.audio["sample_rate"]
# #     print("Sample rate do modelo:", sr, "| device:", device)

# #     return model, config, sr, device


# # def preparar_voz(
# #     model: Xtts,
# #     caminho_audio: str | Path,
# #     gpt_cond_len: int = 30,
# #     max_ref_length: int = 60,
# # ) -> tuple[torch.Tensor, torch.Tensor]:
# #     """
# #     Extrai latentes de condicionamento (gpt_cond_latent, speaker_embedding)
# #     para um áudio de referência.
# #     """
# #     with torch.inference_mode():
# #         gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
# #             audio_path=str(caminho_audio),
# #             gpt_cond_len=gpt_cond_len,
# #             max_ref_length=max_ref_length,
# #         )
# #     return gpt_cond_latent, speaker_embedding


# # def preparar_texto_para_tts(texto: str) -> str:
# #     """
# #     Limpa o texto e garante que termina com pontuação de frase.
# #     Se não terminar com . ! ? … adiciona um ponto final.
# #     """
# #     if not isinstance(texto, str):
# #         return ""
# #     t = texto.strip()
# #     if not t:
# #         return ""
# #     if not t.endswith((".", "!", "?", "…")):
# #         t += "."
# #     return t


# # def tts_para_numpy(
# #     model: Xtts,
# #     texto: str,
# #     gpt_cond_latent: torch.Tensor,
# #     speaker_embedding: torch.Tensor,
# #     temperature: float = 0.1,  # menor => voz menos trêmula
# # ) -> np.ndarray:
# #     texto_tts = preparar_texto_para_tts(texto)
# #     if not texto_tts:
# #         return np.zeros(1, dtype=np.float32)

# #     model.eval()
# #     with torch.inference_mode():
# #         out = model.inference(
# #             text=texto_tts,
# #             language="pt",
# #             gpt_cond_latent=gpt_cond_latent,
# #             speaker_embedding=speaker_embedding,
# #             temperature=temperature,
# #         )
# #         wav = out["wav"]
# #         if isinstance(wav, torch.Tensor):
# #             wav_np = wav.detach().cpu().numpy()
# #         else:
# #             wav_np = np.asarray(wav)

# #     del out, wav
# #     torch.cuda.empty_cache()
# #     return wav_np.astype(np.float32)


# # # ================== 4) GERAR ÁUDIOS (TODAS AS ROWS) ==================

# # def gerar_audios_por_linha(
# #     index: int,
# #     df_roteiros: pd.DataFrame,
# #     texto_col: str,
# #     model: Xtts,
# #     sr: int,
# #     time_sleep: float = 0.5,
# # ) -> Path:
# #     """
# #     Gera os áudios por linha em results/tale_{index}/audio_rows.
# #     Usa as vozes definidas em df_roteiros["voz_key"].
# #     Adiciona um time.sleep(time_sleep) entre as gerações de fala.
# #     """
# #     base_dir = PROJECT_DIR / f"results/tale_{index}/audio_rows"
# #     base_dir.mkdir(parents=True, exist_ok=True)

# #     # silêncio de 7s para pausas
# #     dur_silencio = 7.0
# #     silencio = np.zeros(int(sr * dur_silencio), dtype=np.float32)

# #     # 2) Condicionamento por voz
# #     latents_por_voz: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
# #     vozes_ativas = sorted(v for v in df_roteiros["voz_key"].unique() if v is not None)
# #     for voz in vozes_ativas:
# #         ref_path = REF_AUDIOS[voz]
# #         print(f"Preparando condicionamento para voz '{voz}' em {ref_path}...")
# #         latents_por_voz[voz] = preparar_voz(model, ref_path)

# #     # 4.1 – gera áudios de fala, agrupados por voz
# #     for voz, df_voz in df_roteiros[df_roteiros["voz_key"].notna()].groupby("voz_key"):
# #         gpt_latent, spk_emb = latents_por_voz[voz]
# #         print(f"\nGerando áudios para voz '{voz}' ({len(df_voz)} linhas)...")

# #         for row in df_voz.itertuples():
# #             ordem = int(row.ordem)
# #             texto = getattr(row, texto_col)

# #             if not isinstance(texto, str) or not texto.strip():
# #                 continue

# #             out_path = base_dir / f"audio_{ordem}.wav"
# #             wav_np = tts_para_numpy(model, texto, gpt_latent, spk_emb)
# #             sf.write(out_path, wav_np, sr)
# #             print(f"  ordem {ordem} -> {out_path.name}")

# #             # sleep entre gerações de áudio (parametrizável pela main)
# #             if time_sleep and time_sleep > 0:
# #                 time.sleep(time_sleep)

# #     # 4.2 – gera áudios de pausa (silêncio)
# #     df_pausas = df_roteiros[df_roteiros["canal"] == "pausa_fala"]

# #     if not df_pausas.empty:
# #         print(f"\nGerando {len(df_pausas)} áudios de pausa (silêncio {dur_silencio}s)...")
# #         for row in df_pausas.itertuples():
# #             ordem = int(row.ordem)
# #             out_path = base_dir / f"audio_{ordem}.wav"
# #             sf.write(out_path, silencio, sr)
# #             print(f"  pausa ordem {ordem} -> {out_path.name}")

# #     print("\n✅ Geração de áudios por linha concluída.")
# #     return base_dir


# # # ================== 5) FUNÇÃO PARA JUNTAR ÁUDIOS DO CONTO ==================

# # def juntar_audios_tale(
# #     index: int,
# #     project_dir: str | Path = PROJECT_DIR,
# #     out_name: str | None = None,
# #     gap_seconds: float = 0.4,   # silêncio entre áudios (em segundos)
# # ) -> tuple[Path, pd.DataFrame]:
# #     """
# #     Junta todos os arquivos results/tale_{index}/audio_rows/audio_{ordem}.wav
# #     em um único WAV contínuo, adicionando um pequeno silêncio entre eles
# #     e salvando em float32.

# #     Além disso, gera um DataFrame com:
# #       - ordem
# #       - canal
# #       - inicio_seg
# #       - fim_seg

# #     contabilizando o gap entre os áudios.
# #     Retorna (out_path, df_timeline).
# #     """
# #     base = Path(project_dir)
# #     rows_dir = base / f"results/tale_{index}/audio_rows"
# #     rows_dir.mkdir(parents=True, exist_ok=True)

# #     if out_name is None:
# #         out_name = f"audiobook_conto_{index}.wav"

# #     out_path = base / f"results/tale_{index}" / out_name
# #     out_path.parent.mkdir(parents=True, exist_ok=True)

# #     # carregar roteiro para pegar o canal de cada ordem
# #     roteiro_csv = base / f"results/tale_{index}/roteiro_audio_final_conto_{index}.csv"
# #     if not roteiro_csv.exists():
# #         raise FileNotFoundError(f"Roteiro final não encontrado: {roteiro_csv}")

# #     df_roteiro = pd.read_csv(roteiro_csv)
# #     # dicionário ordem -> canal
# #     canal_por_ordem = (
# #         df_roteiro[["ordem", "canal"]]
# #         .drop_duplicates()
# #         .set_index("ordem")["canal"]
# #         .to_dict()
# #     )

# #     # listar todos os audio_*.wav e ordenar pela ordem numérica
# #     files = sorted(
# #         rows_dir.glob("audio_*.wav"),
# #         key=lambda p: int(re.search(r"audio_(\d+)\.wav", p.name).group(1)),
# #     )

# #     if not files:
# #         raise FileNotFoundError(f"Nenhum audio_*.wav encontrado em {rows_dir}")

# #     all_audio = []
# #     sr_ref = None

# #     timeline_rows = []
# #     current_time = 0.0  # em segundos

# #     for i, f in enumerate(files):
# #         # extrair ordem numérica
# #         m = re.search(r"audio_(\d+)\.wav", f.name)
# #         if not m:
# #             continue
# #         ordem = int(m.group(1))

# #         data, sr = sf.read(f, dtype="float32")
# #         if sr_ref is None:
# #             sr_ref = sr
# #         elif sr != sr_ref:
# #             raise ValueError(f"Sample rate diferente em {f}: {sr} vs {sr_ref}")

# #         dur = len(data) / sr_ref
# #         inicio = current_time
# #         fim = inicio + dur

# #         canal = canal_por_ordem.get(ordem, "")

# #         timeline_rows.append(
# #             {
# #                 "ordem": ordem,
# #                 "canal": canal,
# #                 "inicio_seg": inicio,
# #                 "fim_seg": fim,
# #             }
# #         )

# #         all_audio.append(data)
# #         current_time = fim

# #         # adiciona silêncio entre arquivos, exceto depois do último
# #         if i < len(files) - 1 and gap_seconds > 0:
# #             n_gap = int(sr_ref * gap_seconds)
# #             if n_gap > 0:
# #                 all_audio.append(np.zeros(n_gap, dtype=np.float32))
# #                 current_time += gap_seconds

# #     full_audio = np.concatenate(all_audio, axis=0)

# #     # normalização leve para evitar clipping
# #     max_abs = np.max(np.abs(full_audio)) if full_audio.size > 0 else 0.0
# #     if max_abs > 1.0:
# #         full_audio = full_audio / max_abs

# #     # salva em float32
# #     sf.write(out_path, full_audio, sr_ref, subtype="FLOAT")

# #     df_timeline = pd.DataFrame(timeline_rows).sort_values("ordem").reset_index(drop=True)

# #     print(f"Áudio final salvo em: {out_path}")
# #     return out_path, df_timeline


# # # ================== 6) ADICIONAR MÚSICA DE FUNDO ==================

# # def adicionar_musica_de_fundo(
# #     index: int,
# #     df_timeline: pd.DataFrame,
# #     audiobook_path: str | Path,
# #     project_dir: str | Path = PROJECT_DIR,
# #     musica_relpath: str = "sample_loc/Shadows in the Fog.mp3",
# #     base_gain: float = 0.12,   # volume de fundo (baixo)
# #     boost_gain: float = 0.22,  # volume nas pausas (mais alto)
# # ) -> Path:
# #     """
# #     Carrega o audiobook final e adiciona uma faixa de música de fundo
# #     em loop, com volume baixo constante.

# #     Para cada segmento com canal == 'pausa_fala':
# #       - aplica um envelope de ganho:
# #           sobe nos primeiros ~2s,
# #           mantém o ganho alto no meio,
# #           desce nos ~2s finais.
# #       (Se a pausa for menor que 4s, ajusta proporcionalmente).

# #     Retorna o Path do novo arquivo misturado.
# #     """
# #     base = Path(project_dir)
# #     audiobook_path = Path(audiobook_path)

# #     # 1) Carregar audiobook já concatenado
# #     audio_mix, sr = sf.read(audiobook_path, dtype="float32")
# #     if audio_mix.ndim > 1:
# #         # converte para mono, se vier estéreo
# #         audio_mix = audio_mix.mean(axis=1)

# #     num_samples = len(audio_mix)
# #     dur_total = num_samples / sr
# #     print(f"Audiobook: {dur_total:.1f}s, sr={sr}")

# #     # 2) Carregar música de fundo (relativa ao PROJECT_DIR)
# #     musica_path = base / musica_relpath
# #     if not musica_path.exists():
# #         raise FileNotFoundError(f"Música de fundo não encontrada: {musica_path}")

# #     bg_waveform, bg_sr = torchaudio.load(str(musica_path))  # [channels, time]
# #     if bg_waveform.ndim == 2 and bg_waveform.shape[0] > 1:
# #         bg_waveform = bg_waveform.mean(dim=0, keepdim=True)  # mono

# #     # resample se necessário
# #     if bg_sr != sr:
# #         resampler = torchaudio.transforms.Resample(bg_sr, sr)
# #         bg_waveform = resampler(bg_waveform)
# #         bg_sr = sr

# #     bg_np = bg_waveform.squeeze(0).numpy().astype(np.float32)
# #     if len(bg_np) == 0:
# #         raise ValueError("Música de fundo vazia após load/resample.")

# #     # 3) Loopar música para cobrir todo o audiobook
# #     reps = int(np.ceil(num_samples / len(bg_np)))
# #     bg_loop = np.tile(bg_np, reps)[:num_samples]

# #     # 4) Criar vetor de ganho base + envelope nas pausas
# #     gain = np.full(num_samples, base_gain, dtype=np.float32)

# #     # filtrar apenas pausas
# #     df_pausas = df_timeline[df_timeline["canal"] == "pausa_fala"].copy()

# #     for row in df_pausas.itertuples():
# #         inicio_s = float(row.inicio_seg)
# #         fim_s = float(row.fim_seg)

# #         start = int(inicio_s * sr)
# #         end = int(fim_s * sr)
# #         if end <= start or start >= num_samples:
# #             continue
# #         end = min(end, num_samples)

# #         seg_len = end - start
# #         if seg_len <= 0:
# #             continue

# #         # dividir a pausa em: subida, plateau, descida
# #         # alvo: ~2s subida, ~5s plateau, ~2s descida, mas ajustando
# #         # proporcionalmente se a pausa for < 9s
# #         total_seg_s = seg_len / sr
# #         up_s = min(2.0, total_seg_s / 3)
# #         down_s = min(2.0, total_seg_s / 3)
# #         mid_s = max(0.0, total_seg_s - up_s - down_s)

# #         up_n = int(up_s * sr)
# #         mid_n = int(mid_s * sr)
# #         down_n = seg_len - up_n - mid_n

# #         if up_n < 1:
# #             up_n = 1
# #         if down_n < 1:
# #             down_n = 1

# #         # refaz mid_n pra encaixar certinho
# #         mid_n = seg_len - up_n - down_n
# #         if mid_n < 0:
# #             mid_n = 0

# #         # envelope de ganho
# #         up_env = np.linspace(base_gain, boost_gain, up_n, endpoint=False, dtype=np.float32)
# #         mid_env = np.full(mid_n, boost_gain, dtype=np.float32)
# #         down_env = np.linspace(boost_gain, base_gain, down_n, endpoint=True, dtype=np.float32)

# #         env = np.concatenate([up_env, mid_env, down_env])
# #         if len(env) != seg_len:
# #             # ajuste de segurança
# #             env = np.resize(env, seg_len)

# #         gain[start:end] = env

# #     # 5) Aplicar ganho na música e somar ao audiobook
# #     bg_track = bg_loop * gain
# #     mixed = audio_mix + bg_track

# #     # normalização suave se passar de 1.0
# #     max_abs = np.max(np.abs(mixed))
# #     if max_abs > 1.0:
# #         mixed = mixed / max_abs

# #     out_path = audiobook_path.with_name(audiobook_path.stem + "_com_musica.wav")
# #     sf.write(out_path, mixed, sr, subtype="FLOAT")

# #     print(f"Mistura com música salva em: {out_path}")
# #     return out_path


# # # ================== 7) FUNÇÃO PRINCIPAL (PARA CHAMAR DA MAIN) ==================

# # def rollout_audio_gen(
# #     index: int,
# #     musica_de_fundo: str,
# #     time_sleep: float = 0.5,
# # ):
# #     """
# #     Pipeline completo:
# #       1) Carrega roteiro e define vozes.
# #       2) Carrega modelo XTTS.
# #       3) Gera áudios por linha (com time.sleep entre gerações).
# #       4) Junta tudo em um audiobook único.
# #       5) Adiciona música de fundo.

# #     Parâmetros:
# #       - index: índice do conto (tale_{index}).
# #       - musica_de_fundo: caminho relativo da música a partir de ai_tales
# #                          (ex: "sample_loc/Shadows in the Fog.mp3").
# #       - time_sleep: tempo (em segundos) entre as gerações de fala (default 0.5).
# #     """
# #     # 1) Roteiro
# #     df_roteiros, texto_col = carregar_roteiro(index)

# #     # 2) Escolha de voz por linha
# #     df_roteiros["voz_key"] = df_roteiros.apply(
# #         lambda r: escolher_voz(r["canal"], r["sexo_canal"]),
# #         axis=1,
# #     )
# #     print("Vozes usadas:", df_roteiros["voz_key"].unique())

# #     # 3) Modelo
# #     model, config, sr, device = carregar_modelo()

# #     # 4) Geração por linha
# #     gerar_audios_por_linha(
# #         index=index,
# #         df_roteiros=df_roteiros,
# #         texto_col=texto_col,
# #         model=model,
# #         sr=sr,
# #         time_sleep=time_sleep,
# #     )

# #     # 5) Juntar tudo em um audiobook
# #     out_path, df_timeline = juntar_audios_tale(
# #         index=index,
# #         project_dir=PROJECT_DIR,
# #         gap_seconds=0.4,
# #     )

# #     # 6) Adicionar música de fundo
# #     out_mix = adicionar_musica_de_fundo(
# #         index=index,
# #         df_timeline=df_timeline,
# #         audiobook_path=out_path,
# #         project_dir=PROJECT_DIR,
# #         musica_relpath=musica_de_fundo,
# #         base_gain=0.12,
# #         boost_gain=0.22,
# #     )

# #     return out_path, out_mix, df_timeline


# # if __name__ == "__main__":
# #     # Exemplo de uso direto (para teste local):
# #     # index=8, música na pasta sample_loc, time_sleep default 0.5
# #     rollout_audio_gen(
# #         index=8,
# #         musica_de_fundo="sample_loc/Shadows in the Fog.mp3",
# #         time_sleep=0.5,
# #     )



# from __future__ import annotations

# import os
# import re
# import time
# from pathlib import Path
# from typing import Dict, Tuple

# import numpy as np
# import pandas as pd
# import soundfile as sf
# import torch
# import torchaudio
# from TTS.tts.configs.xtts_config import XttsConfig
# from TTS.tts.models.xtts import Xtts

# # ================== CONFIG BÁSICA ==================

# # Assume que este arquivo está dentro de ai_tales/
# PROJECT_DIR = Path(__file__).resolve().parent

# # Caminhos relativos a partir de ai_tales
# CHECKPOINT_DIR = PROJECT_DIR / "XTTS-CML-TTS-ptbr-checkpoints"
# CONFIG_PATH = CHECKPOINT_DIR / "config.json"

# REF_AUDIOS: Dict[str, Path] = {
#     "gabriela": PROJECT_DIR / "sample_loc" / "sample_gabriela.webm",
#     "colab":    PROJECT_DIR / "sample_loc" / "sample_colab.wav",
# }


# # ================== FUNÇÕES AUXILIARES ==================

# def carregar_roteiro(index: int) -> tuple[pd.DataFrame, str]:
#     """
#     Carrega o CSV final do conto e decide qual coluna de texto usar.
#     Retorna (df_roteiros, texto_col).
#     """
#     roteiro_path = PROJECT_DIR / f"results/tale_{index}/roteiro_audio_final_conto_{index}.csv"
#     if not roteiro_path.exists():
#         raise FileNotFoundError(f"Roteiro não encontrado: {roteiro_path}")

#     df_roteiros = pd.read_csv(roteiro_path)

#     # coluna de texto a ser lida
#     texto_col = "texto_fonema" if "texto_fonema" in df_roteiros.columns else "texto"
#     print(f"Usando coluna de texto: {texto_col}")
#     return df_roteiros, texto_col


# def escolher_voz(canal: str, sexo_canal: str | float) -> str | None:
#     """
#     Retorna o 'nome da voz' (chave em REF_AUDIOS) ou None para pausa.
#     Regras:
#       - canal == 'pausa_fala'  -> None  (gera silêncio)
#       - canal == 'titulo'      -> 'gabriela'
#       - sexo_canal == 'F'      -> 'gabriela'
#       - demais                 -> 'colab'
#     """
#     if canal == "pausa_fala":
#         return None
#     if canal == "titulo":
#         return "gabriela"
#     if isinstance(sexo_canal, str) and sexo_canal.strip().upper() == "F":
#         return "gabriela"
#     return "colab"


# def carregar_modelo() -> tuple[Xtts, XttsConfig, int, str]:
#     """
#     Carrega o modelo XTTS e devolve (model, config, sample_rate, device).
#     """
#     config = XttsConfig()
#     config.load_json(str(CONFIG_PATH))

#     model = Xtts.init_from_config(config)
#     model.load_checkpoint(config, checkpoint_dir=str(CHECKPOINT_DIR), eval=True)
#     model.eval()
#     for p in model.parameters():
#         p.requires_grad = False

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model = model.to(device=device, dtype=torch.float32)

#     sr = config.audio["sample_rate"]
#     print("Sample rate do modelo:", sr, "| device:", device)

#     return model, config, sr, device


# def preparar_voz(
#     model: Xtts,
#     caminho_audio: str | Path,
#     gpt_cond_len: int = 30,
#     max_ref_length: int = 60,
# ) -> tuple[torch.Tensor, torch.Tensor]:
#     """
#     Extrai latentes de condicionamento (gpt_cond_latent, speaker_embedding)
#     para um áudio de referência.
#     """
#     with torch.inference_mode():
#         gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
#             audio_path=str(caminho_audio),
#             gpt_cond_len=gpt_cond_len,
#             max_ref_length=max_ref_length,
#         )
#     return gpt_cond_latent, speaker_embedding


# def preparar_texto_para_tts(texto: str) -> str:
#     """
#     Limpa o texto e garante que termina com pontuação de frase.
#     Se não terminar com . ! ? … adiciona um ponto final.
#     """
#     if not isinstance(texto, str):
#         return ""
#     t = texto.strip()
#     if not t:
#         return ""
#     if not t.endswith((".", "!", "?", "…")):
#         t += "."
#     return t


# def tts_para_numpy(
#     model: Xtts,
#     texto: str,
#     gpt_cond_latent: torch.Tensor,
#     speaker_embedding: torch.Tensor,
#     temperature: float = 0.4,  # menor => voz menos trêmula
# ) -> np.ndarray:
#     texto_tts = preparar_texto_para_tts(texto)
#     if not texto_tts:
#         return np.zeros(1, dtype=np.float32)

#     model.eval()
#     with torch.inference_mode():
#         out = model.inference(
#             text=texto_tts,
#             language="pt",
#             gpt_cond_latent=gpt_cond_latent,
#             speaker_embedding=speaker_embedding,
#             temperature=temperature,
#         )
#         wav = out["wav"]
#         if isinstance(wav, torch.Tensor):
#             wav_np = wav.detach().cpu().numpy()
#         else:
#             wav_np = np.asarray(wav)

#     del out, wav
#     torch.cuda.empty_cache()
#     return wav_np.astype(np.float32)


# # ================== 4) GERAR ÁUDIOS (TODAS AS ROWS) ==================

# def gerar_audios_por_linha(
#     index: int,
#     df_roteiros: pd.DataFrame,
#     texto_col: str,
#     model: Xtts,
#     sr: int,
#     time_sleep: float = 0.5,
#     resume_from_existing: bool = True,
# ) -> Path:
#     """
#     Gera os áudios por linha em results/tale_{index}/audio_rows.
#     Usa as vozes definidas em df_roteiros["voz_key"].

#     - time_sleep: pausa (segundos) entre cada geração de fala.
#     - resume_from_existing: se True, detecta o último audio_{ordem}.wav
#       existente e só gera a partir da ordem seguinte.
#     """
#     base_dir = PROJECT_DIR / f"results/tale_{index}/audio_rows"
#     base_dir.mkdir(parents=True, exist_ok=True)

#     # Descobre o último áudio já gerado (se existir)
#     max_ordem_done: int | None = None
#     existing_ordens: set[int] = set()

#     existing_files = list(base_dir.glob("audio_*.wav"))
#     for f in existing_files:
#         m = re.search(r"audio_(\d+)\.wav", f.name)
#         if m:
#             existing_ordens.add(int(m.group(1)))

#     if existing_ordens:
#         max_ordem_done = max(existing_ordens)

#     if resume_from_existing and max_ordem_done is not None:
#         print(
#             f"Modo resume ativo. Último áudio existente: ordem {max_ordem_done}. "
#             f"Novos áudios serão gerados apenas para ordem > {max_ordem_done}."
#         )
#     else:
#         print("Modo resume desativado ou nenhum áudio existente. Gerando tudo do zero.")

#     # silêncio de 7s para pausas
#     dur_silencio = 7.0
#     silencio = np.zeros(int(sr * dur_silencio), dtype=np.float32)

#     # 2) Condicionamento por voz
#     latents_por_voz: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
#     vozes_ativas = sorted(v for v in df_roteiros["voz_key"].unique() if v is not None)
#     for voz in vozes_ativas:
#         ref_path = REF_AUDIOS[voz]
#         print(f"Preparando condicionamento para voz '{voz}' em {ref_path}...")
#         latents_por_voz[voz] = preparar_voz(model, ref_path)

#     # 4.1 – gera áudios de fala, agrupados por voz
#     for voz, df_voz in df_roteiros[df_roteiros["voz_key"].notna()].groupby("voz_key"):
#         gpt_latent, spk_emb = latents_por_voz[voz]
#         print(f"\nGerando áudios para voz '{voz}' ({len(df_voz)} linhas)...")

#         for row in df_voz.itertuples():
#             ordem = int(row.ordem)
#             texto = getattr(row, texto_col)

#             # Se estamos em modo resume e essa ordem já foi gerada ou é anterior ao último,
#             # pulamos essa linha.
#             if resume_from_existing and max_ordem_done is not None and ordem <= max_ordem_done:
#                 continue

#             if not isinstance(texto, str) or not texto.strip():
#                 continue

#             out_path = base_dir / f"audio_{ordem}.wav"
#             wav_np = tts_para_numpy(model, texto, gpt_latent, spk_emb)
#             sf.write(out_path, wav_np, sr)
#             print(f"  ordem {ordem} -> {out_path.name}")

#             # sleep entre gerações de áudio (parametrizável pela main)
#             if time_sleep and time_sleep > 0:
#                 time.sleep(time_sleep)

#     # 4.2 – gera áudios de pausa (silêncio)
#     df_pausas = df_roteiros[df_roteiros["canal"] == "pausa_fala"]

#     if not df_pausas.empty:
#         print(f"\nGerando {len(df_pausas)} áudios de pausa (silêncio {dur_silencio}s)...")
#         for row in df_pausas.itertuples():
#             ordem = int(row.ordem)

#             if resume_from_existing and max_ordem_done is not None and ordem <= max_ordem_done:
#                 continue

#             out_path = base_dir / f"audio_{ordem}.wav"
#             sf.write(out_path, silencio, sr)
#             print(f"  pausa ordem {ordem} -> {out_path.name}")

#     print("\n✅ Geração de áudios por linha concluída.")
#     return base_dir


# # ================== 5) FUNÇÃO PARA JUNTAR ÁUDIOS DO CONTO ==================

# def juntar_audios_tale(
#     index: int,
#     project_dir: str | Path = PROJECT_DIR,
#     out_name: str | None = None,
#     gap_seconds: float = 0.4,   # silêncio entre áudios (em segundos)
# ) -> tuple[Path, pd.DataFrame]:
#     """
#     Junta todos os arquivos results/tale_{index}/audio_rows/audio_{ordem}.wav
#     em um único WAV contínuo, adicionando um pequeno silêncio entre eles
#     e salvando em float32.

#     Além disso, gera um DataFrame com:
#       - ordem
#       - canal
#       - inicio_seg
#       - fim_seg

#     contabilizando o gap entre os áudios.
#     Retorna (out_path, df_timeline).
#     """
#     base = Path(project_dir)
#     rows_dir = base / f"results/tale_{index}/audio_rows"
#     rows_dir.mkdir(parents=True, exist_ok=True)

#     if out_name is None:
#         out_name = f"audiobook_conto_{index}.wav"

#     out_path = base / f"results/tale_{index}" / out_name
#     out_path.parent.mkdir(parents=True, exist_ok=True)

#     # carregar roteiro para pegar o canal de cada ordem
#     roteiro_csv = base / f"results/tale_{index}/roteiro_audio_final_conto_{index}.csv"
#     if not roteiro_csv.exists():
#         raise FileNotFoundError(f"Roteiro final não encontrado: {roteiro_csv}")

#     df_roteiro = pd.read_csv(roteiro_csv)
#     # dicionário ordem -> canal
#     canal_por_ordem = (
#         df_roteiro[["ordem", "canal"]]
#         .drop_duplicates()
#         .set_index("ordem")["canal"]
#         .to_dict()
#     )

#     # listar todos os audio_*.wav e ordenar pela ordem numérica
#     files = sorted(
#         rows_dir.glob("audio_*.wav"),
#         key=lambda p: int(re.search(r"audio_(\d+)\.wav", p.name).group(1)),
#     )

#     if not files:
#         raise FileNotFoundError(f"Nenhum audio_*.wav encontrado em {rows_dir}")

#     all_audio = []
#     sr_ref = None

#     timeline_rows = []
#     current_time = 0.0  # em segundos

#     for i, f in enumerate(files):
#         # extrair ordem numérica
#         m = re.search(r"audio_(\d+)\.wav", f.name)
#         if not m:
#             continue
#         ordem = int(m.group(1))

#         data, sr = sf.read(f, dtype="float32")
#         if sr_ref is None:
#             sr_ref = sr
#         elif sr != sr_ref:
#             raise ValueError(f"Sample rate diferente em {f}: {sr} vs {sr_ref}")

#         dur = len(data) / sr_ref
#         inicio = current_time
#         fim = inicio + dur

#         canal = canal_por_ordem.get(ordem, "")

#         timeline_rows.append(
#             {
#                 "ordem": ordem,
#                 "canal": canal,
#                 "inicio_seg": inicio,
#                 "fim_seg": fim,
#             }
#         )

#         all_audio.append(data)
#         current_time = fim

#         # adiciona silêncio entre arquivos, exceto depois do último
#         if i < len(files) - 1 and gap_seconds > 0:
#             n_gap = int(sr_ref * gap_seconds)
#             if n_gap > 0:
#                 all_audio.append(np.zeros(n_gap, dtype=np.float32))
#                 current_time += gap_seconds

#     full_audio = np.concatenate(all_audio, axis=0)

#     # normalização leve para evitar clipping
#     max_abs = np.max(np.abs(full_audio)) if full_audio.size > 0 else 0.0
#     if max_abs > 1.0:
#         full_audio = full_audio / max_abs

#     # salva em float32
#     sf.write(out_path, full_audio, sr_ref, subtype="FLOAT")

#     df_timeline = pd.DataFrame(timeline_rows).sort_values("ordem").reset_index(drop=True)

#     timeline_path = base / f"results/tale_{index}/timeline_audio_conto_{index}.csv"
#     df_timeline.to_csv(timeline_path, index=False)
#     print(f"Timeline salva em: {timeline_path}")

#     print(f"Áudio final salvo em: {out_path}")
#     return out_path, df_timeline


# # ================== 6) ADICIONAR MÚSICA DE FUNDO ==================

# def adicionar_musica_de_fundo(
#     index: int,
#     df_timeline: pd.DataFrame,
#     audiobook_path: str | Path,
#     project_dir: str | Path = PROJECT_DIR,
#     musica_relpath: str = "sample_loc/Shadows in the Fog.mp3",
#     base_gain: float = 0.12,   # volume de fundo (baixo)
#     boost_gain: float = 0.22,  # volume nas pausas (mais alto)
# ) -> Path:
#     """
#     Carrega o audiobook final e adiciona uma faixa de música de fundo
#     em loop, com volume baixo constante.

#     Para cada segmento com canal == 'pausa_fala':
#       - aplica um envelope de ganho:
#           sobe nos primeiros ~2s,
#           mantém o ganho alto no meio,
#           desce nos ~2s finais.
#       (Se a pausa for menor que 4s, ajusta proporcionalmente).

#     Retorna o Path do novo arquivo misturado.
#     """
#     base = Path(project_dir)
#     audiobook_path = Path(audiobook_path)

#     # 1) Carregar audiobook já concatenado
#     audio_mix, sr = sf.read(audiobook_path, dtype="float32")
#     if audio_mix.ndim > 1:
#         # converte para mono, se vier estéreo
#         audio_mix = audio_mix.mean(axis=1)

#     num_samples = len(audio_mix)
#     dur_total = num_samples / sr
#     print(f"Audiobook: {dur_total:.1f}s, sr={sr}")

#     # 2) Carregar música de fundo (relativa ao PROJECT_DIR)
#     musica_path = base / musica_relpath
#     if not musica_path.exists():
#         raise FileNotFoundError(f"Música de fundo não encontrada: {musica_path}")

#     bg_waveform, bg_sr = torchaudio.load(str(musica_path))  # [channels, time]
#     if bg_waveform.ndim == 2 and bg_waveform.shape[0] > 1:
#         bg_waveform = bg_waveform.mean(dim=0, keepdim=True)  # mono

#     # resample se necessário
#     if bg_sr != sr:
#         resampler = torchaudio.transforms.Resample(bg_sr, sr)
#         bg_waveform = resampler(bg_waveform)
#         bg_sr = sr

#     bg_np = bg_waveform.squeeze(0).numpy().astype(np.float32)
#     if len(bg_np) == 0:
#         raise ValueError("Música de fundo vazia após load/resample.")

#     # 3) Loopar música para cobrir todo o audiobook
#     reps = int(np.ceil(num_samples / len(bg_np)))
#     bg_loop = np.tile(bg_np, reps)[:num_samples]

#     # 4) Criar vetor de ganho base + envelope nas pausas
#     gain = np.full(num_samples, base_gain, dtype=np.float32)

#     # filtrar apenas pausas
#     df_pausas = df_timeline[df_timeline["canal"] == "pausa_fala"].copy()

#     for row in df_pausas.itertuples():
#         inicio_s = float(row.inicio_seg)
#         fim_s = float(row.fim_seg)

#         start = int(inicio_s * sr)
#         end = int(fim_s * sr)
#         if end <= start or start >= num_samples:
#             continue
#         end = min(end, num_samples)

#         seg_len = end - start
#         if seg_len <= 0:
#             continue

#         # dividir a pausa em: subida, plateau, descida
#         # alvo: ~2s subida, ~5s plateau, ~2s descida, mas ajustando
#         # proporcionalmente se a pausa for < 9s
#         total_seg_s = seg_len / sr
#         up_s = min(2.0, total_seg_s / 3)
#         down_s = min(2.0, total_seg_s / 3)
#         mid_s = max(0.0, total_seg_s - up_s - down_s)

#         up_n = int(up_s * sr)
#         mid_n = int(mid_s * sr)
#         down_n = seg_len - up_n - mid_n

#         if up_n < 1:
#             up_n = 1
#         if down_n < 1:
#             down_n = 1

#         # refaz mid_n pra encaixar certinho
#         mid_n = seg_len - up_n - down_n
#         if mid_n < 0:
#             mid_n = 0

#         # envelope de ganho
#         up_env = np.linspace(base_gain, boost_gain, up_n, endpoint=False, dtype=np.float32)
#         mid_env = np.full(mid_n, boost_gain, dtype=np.float32)
#         down_env = np.linspace(boost_gain, base_gain, down_n, endpoint=True, dtype=np.float32)

#         env = np.concatenate([up_env, mid_env, down_env])
#         if len(env) != seg_len:
#             # ajuste de segurança
#             env = np.resize(env, seg_len)

#         gain[start:end] = env

#     # 5) Aplicar ganho na música e somar ao audiobook
#     bg_track = bg_loop * gain
#     mixed = audio_mix + bg_track

#     # normalização suave se passar de 1.0
#     max_abs = np.max(np.abs(mixed))
#     if max_abs > 1.0:
#         mixed = mixed / max_abs

#     out_path = audiobook_path.with_name(audiobook_path.stem + "_com_musica.wav")
#     sf.write(out_path, mixed, sr, subtype="FLOAT")

#     print(f"Mistura com música salva em: {out_path}")
#     return out_path


# # ================== 7) FUNÇÃO PRINCIPAL (PARA CHAMAR DA MAIN) ==================

# def rollout_audio_gen(
#     index: int,
#     musica_de_fundo: str,
#     time_sleep: float = 0.5,
#     resume_from_existing: bool = True,
# ):
#     """
#     Pipeline completo:
#       1) Carrega roteiro e define vozes.
#       2) Carrega modelo XTTS.
#       3) Gera áudios por linha (com time.sleep entre gerações, podendo retomar).
#       4) Junta tudo em um audiobook único.
#       5) Adiciona música de fundo.

#     Parâmetros:
#       - index: índice do conto (tale_{index}).
#       - musica_de_fundo: caminho relativo da música a partir de ai_tales
#                          (ex: "sample_loc/Shadows in the Fog.mp3").
#       - time_sleep: tempo (em segundos) entre as gerações de fala (default 0.5).
#       - resume_from_existing: se True, detecta o último audio_{ordem}.wav gerado
#         e só continua a partir da ordem seguinte.
#     """
#     # 1) Roteiro
#     df_roteiros, texto_col = carregar_roteiro(index)

#     # 2) Escolha de voz por linha
#     df_roteiros["voz_key"] = df_roteiros.apply(
#         lambda r: escolher_voz(r["canal"], r["sexo_canal"]),
#         axis=1,
#     )
#     print("Vozes usadas:", df_roteiros["voz_key"].unique())

#     # 3) Modelo
#     model, config, sr, device = carregar_modelo()

#     # 4) Geração por linha
#     gerar_audios_por_linha(
#         index=index,
#         df_roteiros=df_roteiros,
#         texto_col=texto_col,
#         model=model,
#         sr=sr,
#         time_sleep=time_sleep,
#         resume_from_existing=resume_from_existing,
#     )

#     # 5) Juntar tudo em um audiobook
#     out_path, df_timeline = juntar_audios_tale(
#         index=index,
#         project_dir=PROJECT_DIR,
#         gap_seconds=0.4,
#     )

#     # 6) Adicionar música de fundo
#     out_mix = adicionar_musica_de_fundo(
#         index=index,
#         df_timeline=df_timeline,
#         audiobook_path=out_path,
#         project_dir=PROJECT_DIR,
#         musica_relpath=musica_de_fundo,
#         base_gain=0.12,
#         boost_gain=0.22,
#     )

#     return out_path, out_mix, df_timeline


# if __name__ == "__main__":
#     # Exemplo de uso direto (para teste local):
#     rollout_audio_gen(
#         index=8,
#         musica_de_fundo="sample_loc/Shadows in the Fog.mp3",
#         time_sleep=0.5,
#         resume_from_existing=True,
#     )


from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

# ================== CONFIG BÁSICA ==================

# Assume que este arquivo está dentro de ai_tales/
PROJECT_DIR = Path(__file__).resolve().parent

# Caminhos relativos a partir de ai_tales
CHECKPOINT_DIR = PROJECT_DIR / "XTTS-CML-TTS-ptbr-checkpoints"
CONFIG_PATH = CHECKPOINT_DIR / "config.json"

REF_AUDIOS: Dict[str, Path] = {
    "gabriela": PROJECT_DIR / "sample_loc" / "sample_gabriela.webm",
    "colab": PROJECT_DIR / "sample_loc" / "sample_colab.wav",
}


# ================== FUNÇÕES AUXILIARES ==================

def carregar_roteiro(index: int) -> tuple[pd.DataFrame, str]:
    """
    Carrega o CSV final do conto e decide qual coluna de texto usar.
    Retorna (df_roteiros, texto_col).
    """
    roteiro_path = PROJECT_DIR / f"results/tale_{index}/roteiro_audio_final_conto_{index}.csv"
    if not roteiro_path.exists():
        raise FileNotFoundError(f"Roteiro não encontrado: {roteiro_path}")

    df_roteiros = pd.read_csv(roteiro_path).fillna("")

    # coluna de texto a ser lida
    texto_col = "texto_fonema" if "texto_fonema" in df_roteiros.columns else "texto"
    print(f"Usando coluna de texto: {texto_col}")
    return df_roteiros, texto_col


def escolher_voz(canal: str, sexo_canal: str | float) -> str | None:
    """
    Retorna o 'nome da voz' (chave em REF_AUDIOS) ou None para pausa.
    Regras:
      - canal == 'pausa_fala'  -> None  (gera silêncio)
      - canal == 'titulo'      -> 'gabriela'
      - sexo_canal == 'F'      -> 'gabriela'
      - demais                 -> 'colab'
    """
    if canal == "pausa_fala":
        return None
    if canal == "titulo":
        return "colab"
    if isinstance(sexo_canal, str) and sexo_canal.strip().upper() == "F":
        return "gabriela"
    if isinstance(sexo_canal, str) and sexo_canal.strip().upper() == "M":
        return "colab"
    return "gabriela"


def carregar_modelo() -> tuple[Xtts, XttsConfig, int, str]:
    """
    Carrega o modelo XTTS e devolve (model, config, sample_rate, device).
    """
    config = XttsConfig()
    config.load_json(str(CONFIG_PATH))

    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(CHECKPOINT_DIR), eval=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device=device, dtype=torch.float32)

    sr = config.audio["sample_rate"]
    print("Sample rate do modelo:", sr, "| device:", device)

    return model, config, sr, device


def preparar_voz(
    model: Xtts,
    caminho_audio: str | Path,
    gpt_cond_len: int = 30,
    max_ref_length: int = 60,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Extrai latentes de condicionamento (gpt_cond_latent, speaker_embedding)
    para um áudio de referência.
    """
    with torch.inference_mode():
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=str(caminho_audio),
            gpt_cond_len=gpt_cond_len,
            max_ref_length=max_ref_length,
        )
    return gpt_cond_latent, speaker_embedding


def preparar_texto_para_tts(texto: str) -> str:
    """
    Limpa o texto e garante que termina com pontuação de frase.
    Se não terminar com . ! ? … adiciona um ponto final.
    """
    if not isinstance(texto, str):
        return ""
    t = texto.strip()
    if not t:
        return ""
    if not t.endswith((".", "!", "?", "…")):
        t += "."
    return t


def tts_para_numpy(
    model: Xtts,
    texto: str,
    gpt_cond_latent: torch.Tensor,
    speaker_embedding: torch.Tensor,
    temperature: float = 0.05,  # menor => voz menos trêmula
) -> np.ndarray:
    texto_tts = preparar_texto_para_tts(texto)
    if not texto_tts:
        return np.zeros(1, dtype=np.float32)

    model.eval()
    with torch.inference_mode():
        out = model.inference(
            text=texto_tts,
            language="pt",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=temperature,
        )
        wav = out["wav"]
        if isinstance(wav, torch.Tensor):
            wav_np = wav.detach().cpu().numpy()
        else:
            wav_np = np.asarray(wav)

    del out, wav
    torch.cuda.empty_cache()
    return wav_np.astype(np.float32)


# ================== 4) GERAR ÁUDIOS (TODAS AS ROWS) ==================

def gerar_audios_por_linha(
    index: int,
    df_roteiros: pd.DataFrame,
    texto_col: str,
    model: Xtts,
    sr: int,
    time_sleep: float = 0.5,
    resume_from_existing: bool = True,
) -> Path:
    """
    Gera os áudios por linha em results/tale_{index}/audio_rows.
    Usa as vozes definidas em df_roteiros["voz_key"].

    - time_sleep: pausa (segundos) entre cada geração de fala.
    - resume_from_existing: se True, detecta quais audio_{ordem}.wav
      já existem e só gera para as ordens que ainda não têm arquivo.
    """
    base_dir = PROJECT_DIR / f"results/tale_{index}/audio_rows"
    base_dir.mkdir(parents=True, exist_ok=True)

    # Descobre todos os áudios já gerados (se existirem)
    existing_ordens: set[int] = set()
    existing_files = list(base_dir.glob("audio_*.wav"))
    for f in existing_files:
        m = re.search(r"audio_(\d+)\.wav", f.name)
        if m:
            existing_ordens.add(int(m.group(1)))

    if resume_from_existing and existing_ordens:
        max_ordem_done = max(existing_ordens)
        print(
            f"Modo resume ativo. Já existem {len(existing_ordens)} áudios "
            f"(maior ordem = {max_ordem_done}). "
            f"Novos áudios serão gerados apenas para ordens sem arquivo."
        )
    elif resume_from_existing:
        print("Modo resume ativo, mas nenhum audio_*.wav encontrado. Gerando tudo do zero.")
    else:
        print("Modo resume desativado. Ignorando áudios existentes e gerando todos (podem ser sobrescritos).")

    # silêncio de 7s para pausas
    dur_silencio = 7.0
    silencio = np.zeros(int(sr * dur_silencio), dtype=np.float32)

    # 2) Condicionamento por voz
    latents_por_voz: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    vozes_ativas = sorted(v for v in df_roteiros["voz_key"].unique() if v is not None)
    for voz in vozes_ativas:
        ref_path = REF_AUDIOS[voz]
        print(f"Preparando condicionamento para voz '{voz}' em {ref_path}...")
        latents_por_voz[voz] = preparar_voz(model, ref_path)

    # 4.1 – gera áudios de fala, agrupados por voz
    for voz, df_voz in df_roteiros[df_roteiros["voz_key"].notna()].groupby("voz_key"):
        gpt_latent, spk_emb = latents_por_voz[voz]
        print(f"\nGerando áudios para voz '{voz}' ({len(df_voz)} linhas)...")

        for row in df_voz.itertuples():
            ordem = int(row.ordem)
            texto = getattr(row, texto_col)

            # Modo resume: se já existe audio_{ordem}.wav, pula
            if resume_from_existing and ordem in existing_ordens:
                continue

            if not isinstance(texto, str) or not texto.strip():
                continue

            out_path = base_dir / f"audio_{ordem}.wav"
            wav_np = tts_para_numpy(model, texto, gpt_latent, spk_emb)
            sf.write(out_path, wav_np, sr)
            print(f"  ordem {ordem} -> {out_path.name}")

            # sleep entre gerações de áudio (parametrizável)
            if time_sleep and time_sleep > 0:
                time.sleep(time_sleep)

    # 4.2 – gera áudios de pausa (silêncio)
    df_pausas = df_roteiros[df_roteiros["canal"] == "pausa_fala"]

    if not df_pausas.empty:
        print(f"\nGerando {len(df_pausas)} áudios de pausa (silêncio {dur_silencio}s)...")
        for row in df_pausas.itertuples():
            ordem = int(row.ordem)

            if resume_from_existing and ordem in existing_ordens:
                continue

            out_path = base_dir / f"audio_{ordem}.wav"
            sf.write(out_path, silencio, sr)
            print(f"  pausa ordem {ordem} -> {out_path.name}")

    print("\n✅ Geração de áudios por linha concluída.")
    return base_dir


# ================== 5) FUNÇÃO PARA JUNTAR ÁUDIOS DO CONTO ==================

def juntar_audios_tale(
    index: int,
    project_dir: str | Path = PROJECT_DIR,
    out_name: str | None = None,
    gap_seconds: float = 0.4,   # silêncio entre áudios (em segundos)
) -> tuple[Path, pd.DataFrame]:
    """
    Junta todos os arquivos results/tale_{index}/audio_rows/audio_{ordem}.wav
    em um único WAV contínuo, adicionando um pequeno silêncio entre eles
    e salvando em float32.

    Além disso, gera um DataFrame com:
      - ordem
      - canal
      - inicio_seg
      - fim_seg

    contabilizando o gap entre os áudios.
    Retorna (out_path, df_timeline).
    """
    base = Path(project_dir)
    rows_dir = base / f"results/tale_{index}/audio_rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    if out_name is None:
        out_name = f"audiobook_conto_{index}.wav"

    out_path = base / f"results/tale_{index}" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # carregar roteiro para pegar o canal de cada ordem
    roteiro_csv = base / f"results/tale_{index}/roteiro_audio_final_conto_{index}.csv"
    if not roteiro_csv.exists():
        raise FileNotFoundError(f"Roteiro final não encontrado: {roteiro_csv}")

    df_roteiro = pd.read_csv(roteiro_csv)
    # dicionário ordem -> canal
    canal_por_ordem = (
        df_roteiro[["ordem", "canal"]]
        .drop_duplicates()
        .set_index("ordem")["canal"]
        .to_dict()
    )

    # listar todos os audio_*.wav e ordenar pela ordem numérica
    files = sorted(
        rows_dir.glob("audio_*.wav"),
        key=lambda p: int(re.search(r"audio_(\d+)\.wav", p.name).group(1)),
    )

    if not files:
        raise FileNotFoundError(f"Nenhum audio_*.wav encontrado em {rows_dir}")

    all_audio = []
    sr_ref = None

    timeline_rows = []
    current_time = 0.0  # em segundos

    for i, f in enumerate(files):
        # extrair ordem numérica
        m = re.search(r"audio_(\d+)\.wav", f.name)
        if not m:
            continue
        ordem = int(m.group(1))

        data, sr = sf.read(f, dtype="float32")
        if sr_ref is None:
            sr_ref = sr
        elif sr != sr_ref:
            raise ValueError(f"Sample rate diferente em {f}: {sr} vs {sr_ref}")

        dur = len(data) / sr_ref
        inicio = current_time
        fim = inicio + dur

        canal = canal_por_ordem.get(ordem, "")

        timeline_rows.append(
            {
                "ordem": ordem,
                "canal": canal,
                "inicio_seg": inicio,
                "fim_seg": fim,
            }
        )

        all_audio.append(data)
        current_time = fim

        # adiciona silêncio entre arquivos, exceto depois do último
        if i < len(files) - 1 and gap_seconds > 0:
            n_gap = int(sr_ref * gap_seconds)
            if n_gap > 0:
                all_audio.append(np.zeros(n_gap, dtype=np.float32))
                current_time += gap_seconds

    full_audio = np.concatenate(all_audio, axis=0)

    # normalização leve para evitar clipping
    max_abs = np.max(np.abs(full_audio)) if full_audio.size > 0 else 0.0
    if max_abs > 1.0:
        full_audio = full_audio / max_abs

    # salva em float32
    sf.write(out_path, full_audio, sr_ref, subtype="FLOAT")

    df_timeline = pd.DataFrame(timeline_rows).sort_values("ordem").reset_index(drop=True)

    # salva timeline em CSV
    timeline_path = base / f"results/tale_{index}/timeline_audio_conto_{index}.csv"
    df_timeline.to_csv(timeline_path, index=False)
    print(f"Timeline salva em: {timeline_path}")

    print(f"Áudio final salvo em: {out_path}")
    return out_path, df_timeline


# ================== 6) ADICIONAR MÚSICA DE FUNDO ==================

def adicionar_musica_de_fundo(
    index: int,
    df_timeline: pd.DataFrame,
    audiobook_path: str | Path,
    project_dir: str | Path = PROJECT_DIR,
    musica_relpath: str = "sample_loc/Shadows in the Fog.mp3",
    base_gain: float = 0.12,   # volume de fundo (baixo)
    boost_gain: float = 0.22,  # volume nas pausas (mais alto)
) -> Path:
    """
    Carrega o audiobook final e adiciona uma faixa de música de fundo
    em loop, com volume baixo constante.

    Para cada segmento com canal == 'pausa_fala':
      - aplica um envelope de ganho:
          sobe nos primeiros ~2s,
          mantém o ganho alto no meio,
          desce nos ~2s finais.
      (Se a pausa for menor que 4s, ajusta proporcionalmente).

    Retorna o Path do novo arquivo misturado.
    """
    base = Path(project_dir)
    audiobook_path = Path(audiobook_path)

    # 1) Carregar audiobook já concatenado
    audio_mix, sr = sf.read(audiobook_path, dtype="float32")
    if audio_mix.ndim > 1:
        # converte para mono, se vier estéreo
        audio_mix = audio_mix.mean(axis=1)

    num_samples = len(audio_mix)
    dur_total = num_samples / sr
    print(f"Audiobook: {dur_total:.1f}s, sr={sr}")

    # 2) Carregar música de fundo (relativa ao PROJECT_DIR)
    musica_path = base / musica_relpath
    if not musica_path.exists():
        raise FileNotFoundError(f"Música de fundo não encontrada: {musica_path}")

    bg_waveform, bg_sr = torchaudio.load(str(musica_path))  # [channels, time]
    if bg_waveform.ndim == 2 and bg_waveform.shape[0] > 1:
        bg_waveform = bg_waveform.mean(dim=0, keepdim=True)  # mono

    # resample se necessário
    if bg_sr != sr:
        resampler = torchaudio.transforms.Resample(bg_sr, sr)
        bg_waveform = resampler(bg_waveform)
        bg_sr = sr

    bg_np = bg_waveform.squeeze(0).numpy().astype(np.float32)
    if len(bg_np) == 0:
        raise ValueError("Música de fundo vazia após load/resample.")

    # 3) Loopar música para cobrir todo o audiobook
    reps = int(np.ceil(num_samples / len(bg_np)))
    bg_loop = np.tile(bg_np, reps)[:num_samples]

    # 4) Criar vetor de ganho base + envelope nas pausas
    gain = np.full(num_samples, base_gain, dtype=np.float32)

    # filtrar apenas pausas
    df_pausas = df_timeline[df_timeline["canal"] == "pausa_fala"].copy()

    for row in df_pausas.itertuples():
        inicio_s = float(row.inicio_seg)
        fim_s = float(row.fim_seg)

        start = int(inicio_s * sr)
        end = int(fim_s * sr)
        if end <= start or start >= num_samples:
            continue
        end = min(end, num_samples)

        seg_len = end - start
        if seg_len <= 0:
            continue

        # dividir a pausa em: subida, plateau, descida
        # alvo: ~2s subida, ~5s plateau, ~2s descida, mas ajustando
        # proporcionalmente se a pausa for < 9s
        total_seg_s = seg_len / sr
        up_s = min(2.0, total_seg_s / 3)
        down_s = min(2.0, total_seg_s / 3)
        mid_s = max(0.0, total_seg_s - up_s - down_s)

        up_n = int(up_s * sr)
        mid_n = int(mid_s * sr)
        down_n = seg_len - up_n - mid_n

        if up_n < 1:
            up_n = 1
        if down_n < 1:
            down_n = 1

        # refaz mid_n pra encaixar certinho
        mid_n = seg_len - up_n - down_n
        if mid_n < 0:
            mid_n = 0

        # envelope de ganho
        up_env = np.linspace(base_gain, boost_gain, up_n, endpoint=False, dtype=np.float32)
        mid_env = np.full(mid_n, boost_gain, dtype=np.float32)
        down_env = np.linspace(boost_gain, base_gain, down_n, endpoint=True, dtype=np.float32)

        env = np.concatenate([up_env, mid_env, down_env])
        if len(env) != seg_len:
            # ajuste de segurança
            env = np.resize(env, seg_len)

        gain[start:end] = env

    # 5) Aplicar ganho na música e somar ao audiobook
    bg_track = bg_loop * gain
    mixed = audio_mix + bg_track

    # normalização suave se passar de 1.0
    max_abs = np.max(np.abs(mixed))
    if max_abs > 1.0:
        mixed = mixed / max_abs

    out_path = audiobook_path.with_name(audiobook_path.stem + "_com_musica.wav")
    sf.write(out_path, mixed, sr, subtype="FLOAT")

    print(f"Mistura com música salva em: {out_path}")
    return out_path


# ================== 7) FUNÇÃO PRINCIPAL (PARA CHAMAR DA MAIN) ==================

def rollout_audio_gen(
    index: int,
    musica_de_fundo: str,
    time_sleep: float = 0.5,
    resume_from_existing: bool = True,
):
    """
    Pipeline completo:
      1) Carrega roteiro e define vozes.
      2) Carrega modelo XTTS.
      3) Gera áudios por linha (com time.sleep entre gerações, podendo retomar).
      4) Junta tudo em um audiobook único.
      5) Adiciona música de fundo.

    Parâmetros:
      - index: índice do conto (tale_{index}).
      - musica_de_fundo: caminho relativo da música a partir de ai_tales
                         (ex: "sample_loc/Shadows in the Fog.mp3").
      - time_sleep: tempo (em segundos) entre as gerações de fala (default 0.5).
      - resume_from_existing: se True, detecta audio_{ordem}.wav já existentes
        e só gera o que falta.
    """
    # 1) Roteiro
    df_roteiros, texto_col = carregar_roteiro(index)

    # 2) Escolha de voz por linha
    df_roteiros["voz_key"] = df_roteiros.apply(
        lambda r: escolher_voz(r["canal"], r["sexo_canal"]),
        axis=1,
    )
    print("Vozes usadas:", df_roteiros["voz_key"].unique())

    # 3) Modelo
    model, config, sr, device = carregar_modelo()

    # 4) Geração por linha
    gerar_audios_por_linha(
        index=index,
        df_roteiros=df_roteiros,
        texto_col=texto_col,
        model=model,
        sr=sr,
        time_sleep=time_sleep,
        resume_from_existing=resume_from_existing,
    )

    # 5) Juntar tudo em um audiobook
    out_path, df_timeline = juntar_audios_tale(
        index=index,
        project_dir=PROJECT_DIR,
        gap_seconds=0.4,
    )

    # 6) Adicionar música de fundo
    out_mix = adicionar_musica_de_fundo(
        index=index,
        df_timeline=df_timeline,
        audiobook_path=out_path,
        project_dir=PROJECT_DIR,
        musica_relpath=musica_de_fundo,
        base_gain=0.12,
        boost_gain=0.22,
    )

    return out_path, out_mix, df_timeline


if __name__ == "__main__":
    # Exemplo de uso direto (para teste local):
    rollout_audio_gen(
        index=8,
        musica_de_fundo="sample_loc/Shadows in the Fog.mp3",
        time_sleep=0.5,
        resume_from_existing=True,
    )
