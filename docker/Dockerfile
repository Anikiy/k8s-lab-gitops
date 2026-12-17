# Сборочный контекст: корень свежеклонированного GigaAM (в workflow — gigaam-src/)
# docker build -t ghcr.io/<owner>/gigaam-triton:<tag> gigaam-src/
FROM ghcr.io/anikiy/nvcr-mirror/nvidia/tritonserver:24.10-py3

# код gigaam нужен python-бэкенду dual_backend в рантайме (импортирует gigaam.onnx_utils)
ENV PYTHONPATH=/opt/gigaam_repo

# зависимости — как в официальном triton_scripts/Dockerfile GigaAM
RUN pip install --no-cache-dir \
    "torch>=2.6" \
    "torchaudio>=2.6" \
    "numpy==1.26.*" \
    hydra-core==1.3.* \
    soundfile==0.13.* \
    omegaconf==2.3.* \
    sentencepiece \
    onnx \
    onnxruntime-gpu \
    tqdm

COPY gigaam/ /opt/gigaam_repo/gigaam/

# репозиторий моделей: v4_ctc_dual_dynamic_cuda + mp3_decoder + asr_mp3 (ensemble)
COPY triton_scripts/repos/ /models/

ENTRYPOINT ["tritonserver"]
CMD ["--model-repository=/models"]