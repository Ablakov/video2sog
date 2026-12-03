# syntax=docker/dockerfile:1
#
# Видео квартиры → сцена SOG. Образ для сервера с видеокартой NVIDIA (облачная GPU).
#   docker build -t video2sog pipeline
#   docker run --rm --gpus all -v "$PWD/jobs:/jobs" video2sog /jobs/kv.mp4 --out /jobs/kv
# Подробности — pipeline/README.md. Готовый образ собирает GitHub Actions (.github/workflows/image.yml).
#
# Всё ставит install.sh — тот же рецепт используется на Vast.ai, где Docker внутри машины запрещён.
# Каждый шаг (install/ШАГ.sh) — отдельный слой: при повторной сборке неизменённые шаги берутся из кеша.

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04
# devel, а не runtime: gsplat и COLMAP собирают CUDA-код.
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}

# Видеокарты при сборке нет — собираем под список архитектур
# (7.5 — T4, 8.0 — A100, 8.6 — A10/RTX 30xx, 8.9 — L4/RTX 40xx, 9.0 — H100, 12.0 — RTX 50xx).
# Каждая архитектура заметно удлиняет сборку; готовый образ собирается под 8.6 и 8.9.
ARG CUDA_ARCHS="7.5;8.0;8.6;8.9;9.0"
# Параллельная компиляция: на машине с 16 ГБ памяти больше двух файлов gsplat одновременно не помещается.
ARG BUILD_JOBS=""
ENV CUDA_ARCHS=${CUDA_ARCHS} BUILD_JOBS=${BUILD_JOBS}

# Шаги копируются по одному: слой пересобирается, только если изменился его файл (или общий install.sh).
COPY install.sh /tmp/video2sog/
COPY install/apt.sh /tmp/video2sog/install/
RUN bash /tmp/video2sog/install.sh apt && rm -rf /var/lib/apt/lists/*
COPY install/colmap.sh /tmp/video2sog/install/
RUN bash /tmp/video2sog/install.sh colmap
COPY install/node.sh /tmp/video2sog/install/
RUN bash /tmp/video2sog/install.sh node
COPY install/gsplat.sh /tmp/video2sog/install/
RUN bash /tmp/video2sog/install.sh gsplat && rm -rf /root/.cache/pip
COPY install/moge.sh /tmp/video2sog/install/
RUN bash /tmp/video2sog/install.sh moge && rm -rf /root/.cache/pip
COPY install/script.sh install/check.sh /tmp/video2sog/install/
COPY video2sog.py deblur.py train.py /tmp/video2sog/
RUN bash /tmp/video2sog/install.sh script check && rm -rf /tmp/video2sog

# splat-transform: доступ к Vulkan-драйверу хоста (без «graphics» драйвер не пробрасывается).
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /jobs
ENTRYPOINT ["python", "/opt/video2sog/video2sog.py"]
