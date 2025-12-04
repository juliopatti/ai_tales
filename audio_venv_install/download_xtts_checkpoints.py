import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download


def main():
    # PROJECT_DIR = pasta ai_tales (um nível acima de audio_venv_install)
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoint_path = os.path.join(project_dir, "XTTS-CML-TTS-ptbr-checkpoints")

    # carrega .env na raiz do projeto (ai_tales/.env)
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")

    print("PROJECT_DIR:", project_dir)
    print("Checkpoint dir:", checkpoint_path)
    print("HF_TOKEN encontrado?", bool(hf_token))

    repo_id = "freds0/XTTS-CML-TTS-ptbr"

    print(f"Iniciando o download do repositório: {repo_id}")
    print(f"Arquivos serão salvos em: {os.path.abspath(checkpoint_path)}")

    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=checkpoint_path,
            local_dir_use_symlinks=False,
            token=hf_token,  # opcional se o repo for público
        )
        print("\n✅ Download concluído com sucesso!")
        print("Conteúdo da pasta:", os.listdir(checkpoint_path))
    except Exception as e:
        print("\n❌ Erro no download:", e)


if __name__ == "__main__":
    main()
