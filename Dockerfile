# 默认镜像只装核心依赖，以 mock 后端运行（无 GPU 也能跑通接口）。
# 真实模型推理请使用 CUDA 基础镜像并安装 extras：
#   docker build --build-arg BASE_IMAGE=pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime \
#                --build-arg EXTRAS="[vl,embed]" -t medvlm:gpu .
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ARG EXTRAS=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEDVLM_SERVER_HOST=0.0.0.0 \
    MEDVLM_SERVER_PORT=8080

WORKDIR /app

# 先复制依赖声明，利用镜像层缓存
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --upgrade pip && pip install ".${EXTRAS}"

COPY data ./data
COPY configs ./configs

RUN useradd --create-home --uid 1000 medvlm && chown -R medvlm:medvlm /app
USER medvlm

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health').status==200 else 1)"

CMD ["medvlm", "serve", "--host", "0.0.0.0", "--port", "8080"]
