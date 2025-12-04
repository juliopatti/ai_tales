# audio_venv – Ambiente de Áudio (XTTS)

Passos para preparar o ambiente de áudio usando GPU.

## Pré-requisitos

- Estar na pasta do projeto: `~/Documentos/agents_pos/ai_tales`
- Ter a pasta `audio_venv_install` com:
  - `setup_audio_venv.sh`
  - `requirements_audio.txt`
  - `download_xtts_checkpoints.py`
- Ter um `.env` na raiz do projeto com:
  ```env
  HF_TOKEN=seu_token_da_huggingface
  ```

## 1. Dar permissão ao script de instalação

```bash
cd ~/Documentos/agents_pos/ai_tales
chmod +x audio_venv_install/setup_audio_venv.sh
```

## 2. Criar o ambiente `audio_venv`

```bash
cd ~/Documentos/agents_pos/ai_tales
./audio_venv_install/setup_audio_venv.sh
```

Isso cria o ambiente virtual `audio_venv/`, instala PyTorch com CUDA
e o `coqui-ai-TTS` na versão correta.

## 3. Ativar o ambiente

```bash
cd ~/Documentos/agents_pos/ai_tales
source audio_venv/bin/activate
```

## 4. Baixar os checkpoints do modelo XTTS

Com o ambiente ativado:

```bash
cd ~/Documentos/agents_pos/ai_tales
python audio_venv_install/download_xtts_checkpoints.py
```

Após esse passo, a pasta `XTTS-CML-TTS-ptbr-checkpoints/` estará criada
na raiz do projeto, e o ambiente `audio_venv` estará pronto para uso
nos seus scripts de TTS.
