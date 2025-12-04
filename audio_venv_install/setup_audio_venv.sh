#!/usr/bin/env bash
set -e

# pasta do projeto = um nível acima desta pasta de install
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$PROJECT_DIR/audio_venv"

echo "PROJECT_DIR = $PROJECT_DIR"
echo "VENV_DIR    = $VENV_DIR"

echo "===> Criando venv audio_venv..."
python3.11 -m venv "$VENV_DIR"

# ativa venv
source "$VENV_DIR/bin/activate"

echo "===> Atualizando pip..."
pip install --upgrade pip

echo "===> Instalando PyTorch (CUDA 12.1)..."
pip install --no-cache-dir "torch==2.5.1" "torchaudio==2.5.1" "torchvision==0.20.1" \
  --index-url https://download.pytorch.org/whl/cu121

echo "===> Instalando libs auxiliares..."
pip install -r "$PROJECT_DIR/audio_venv_install/requirements_audio.txt"

echo "===> Clonando coqui-ai-TTS (se necessário)..."
cd "$PROJECT_DIR"
if [ ! -d "$PROJECT_DIR/coqui-ai-TTS" ]; then
  git clone https://github.com/idiap/coqui-ai-TTS.git
fi

cd "$PROJECT_DIR/coqui-ai-TTS"
git fetch
git checkout c0749fb6b7e99638cfc12abc8fce7433309923a2
git rev-parse HEAD

echo "===> Instalando coqui-ai-TTS em modo editable..."
pip install -e .

echo "✅ audio_venv pronto."
