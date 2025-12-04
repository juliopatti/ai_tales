from __future__ import annotations

from rollout_llm_tasks import rollout_llm_for_index
from rollout_audio_gen import rollout_audio_gen
from rollout_video import rollout_video_for_index

# ================== CONFIGS SIMPLES ==================

INDEX = 12
MUSICA_DE_FUNDO = "sample_loc/Shadows in the Fog.mp3" 
# MUSICA_DE_FUNDO = "sample_loc/musica_fundo_35s.mp3"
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
