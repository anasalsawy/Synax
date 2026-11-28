FROM runpod/pytorch:2.1.0-cu1320-torch280-ubuntu2404
WORKDIR /root/synax
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/root/synax/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN python -m pip install --no-cache-dir transformers==5.24.0 accelerate==1.16.0 kernels==0.18.2 safetensors==0.8.0 huggingface_hub==2.4.0 fastapi==0.165.0 'uvicorn[standard]==0.54.0' sentencepiece protobuf einops
# The finegrained-fp8 hub kernel transformers 5.24 loads imports names that
# torch 2.8's triton lacks (JITFunction), which fails every generation.
RUN python -m pip install --no-cache-dir triton==3.5.1
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir .
ARG GIT_SHA=unknown
RUN printf '%s' "$GIT_SHA" > DEPLOYED_COMMIT && python -m compileall -q src
EXPOSE 8000
ENTRYPOINT ["python","-u","-m","synax.serverless"]
