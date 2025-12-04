# from __future__ import annotations

# import argparse
# from pathlib import Path

# from rollout_llm_tasks import rollout_llm_for_index
# from rollout_audio_gen import rollout_audio_gen


# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(
#         description="Pipeline completo: LLM -> áudios -> música de fundo."
#     )

#     parser.add_argument(
#         "--index",
#         type=int,
#         default=42,
#         help="Índice do conto (tale_{index}). Default: 42",
#     )

#     parser.add_argument(
#         "--musica_de_fundo",
#         type=str,
#         default="sample_loc/Shadows in the Fog.mp3",
#         help="Caminho relativo da música de fundo a partir de ai_tales.",
#     )

#     parser.add_argument(
#         "--time_sleep",
#         type=float,
#         default=0.5,
#         help="Tempo (segundos) de pausa entre gerações de fala. Default: 0.5",
#     )

#     parser.add_argument(
#         "--no_resume",
#         action="store_true",
#         help="Se passado, NÃO retoma de áudios existentes (força gerar tudo de novo).",
#     )

#     return parser.parse_args()


# def main():
#     args = parse_args()

#     index = args.index
#     musica_de_fundo = args.musica_de_fundo
#     time_sleep = args.time_sleep
#     resume_from_existing = not args.no_resume

#     print("=" * 80)
#     print(f"🚀 Iniciando pipeline completo para tale_{index}")
#     print("=" * 80)

#     # 1) Etapa LLM: gera roteiro, CSVs etc.
#     print("\n=== [1/2] Rodando LLM (rollout_llm_for_index) ===")
#     artefatos = rollout_llm_for_index(index=index)
#     print("✅ LLM concluído. Artefatos gerados:")
#     if isinstance(artefatos, dict):
#         for k, v in artefatos.items():
#             print(f"  - {k}: {v}")
#     else:
#         print(f"  {artefatos}")

#     # 2) Etapa áudio: TTS + concat + música de fundo
#     print("\n=== [2/2] Gerando áudios e adicionando música de fundo ===")
#     out_path, out_mix, df_timeline = rollout_audio_gen(
#         index=index,
#         musica_de_fundo=musica_de_fundo,
#         time_sleep=time_sleep,
#         resume_from_existing=resume_from_existing,
#     )

#     print("\n✅ Pipeline finalizado!")
#     print(f"  - Audiobook (sem música): {out_path}")
#     print(f"  - Audiobook (com música): {out_mix}")
#     print(f"  - Linhas na timeline: {len(df_timeline)}")


# if __name__ == "__main__":
#     main()


from __future__ import annotations

from rollout_llm_tasks import rollout_llm_for_index
from rollout_audio_gen import rollout_audio_gen
from rollout_video import rollout_video_for_index

# ================== CONFIGS SIMPLES ==================

INDEX = 17
MUSICA_DE_FUNDO = "sample_loc/Shadows in the Fog.mp3"
TIME_SLEEP = 0.5
RESUME_FROM_EXISTING = False  # Não esta funcionando TRUE ainda


def main():
    print("=" * 80)
    print(f"🚀 Iniciando pipeline completo para tale_{INDEX}")
    print("=" * 80)

    # 1) Etapa LLM: gera roteiro, CSVs etc. (com resume)
    print("\n=== [1/2] Rodando LLM (rollout_llm_for_index) ===")
    rollout_llm_for_index(
        index=INDEX,
        resume_from_existing=RESUME_FROM_EXISTING,
    )
    print("✅ Etapa LLM finalizada (ou pulada em modo resume).")

    # 2) Etapa áudio: TTS + concat + música de fundo (com resume)
    print("\n=== [2/2] Gerando áudios e adicionando música de fundo ===")
    out_path, out_mix, df_timeline = rollout_audio_gen(
        index=INDEX,
        musica_de_fundo=MUSICA_DE_FUNDO,
        time_sleep=TIME_SLEEP,
        resume_from_existing=RESUME_FROM_EXISTING,
    )

    print("\n✅ Pipeline finalizado!")
    print(f"  - Audiobook (sem música): {out_path}")
    print(f"  - Audiobook (com música): {out_mix}")
    print(f"  - Linhas na timeline: {len(df_timeline)}")

    print("Gerando Video...")
    rollout_video_for_index(index=INDEX, generate_images=True, add_subtitles=True)


if __name__ == "__main__":
    main()
