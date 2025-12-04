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
  GOOGLE_API_KEY=sua_chave_da_google_api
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
nos scripts de TTS.

## 5. Geração básica de vídeo (main.py)

A forma básica de gerar um vídeo é:

```bash
cd ~/Documentos/agents_pos/ai_tales
python main.py
```

No arquivo `main.py`, o conto é definido pela constante:

```python
INDEX = 12  # exemplo: conto 12
```

A execução, do jeito que está configurada, supõe que exista um arquivo `.env`
na raiz do projeto contendo pelo menos:

```env
GOOGLE_API_KEY=sua_chave_da_google_api
HF_TOKEN=seu_token_da_huggingface
```

## Fontes de Dados

- **Fleurs** – corpora de fala multilíngue (licença CC BY 4.0).
- **Gabriela** – 1 pequeno áudio de voz da minha esposa, usado apenas neste projeto.
- **Projeto Gutenberg** – obras em domínio público.
- **FreePD** – músicas em domínio público.
- **Trilha híbrida:** "Shadows in the Fog.mp3" – combinações de faixa FreePD com material gerado via **Suno.AI**.