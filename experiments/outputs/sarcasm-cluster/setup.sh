#!/bin/bash
set -euo pipefail
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda create -y -n ambiguity-sarcasm python=3.11 pip
conda activate ambiguity-sarcasm
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==4.56.2 accelerate==1.10.1 huggingface-hub==0.35.1 soundfile==0.13.1 librosa==0.11.0 scipy==1.16.2 numpy==2.2.6 scikit-learn==1.7.2 requests==2.32.5 'mistral-common[audio]==1.8.6'
python -m pip check
python -c 'from transformers import Qwen2AudioForConditionalGeneration, VoxtralForConditionalGeneration; import torch; print("Model classes available; CUDA runtime:", torch.version.cuda)'
python -m pip freeze > environment-resolved.txt
