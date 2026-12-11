FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1-mesa-glx \
      libglib2.0-0 \
      libsm6 \
      libxext6 \
      libxrender-dev \
      libgomp1 \
      && rm -rf /var/lib/apt/lists/*

# 中文显示支持
RUN apt-get update && apt-get install -y --no-install-recommends \
    locales \
    fonts-wqy-microhei \
    && locale-gen zh_CN.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=zh_CN.UTF-8 \
    LC_ALL=zh_CN.UTF-8

RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python -m pip install --no-cache-dir \
    ultralytics \
    pandas \
    matplotlib \
    ipython \
    cleanlab \
    albumentations \
    "sahi>0.12.0" \
    pycocotools \
    imagededup \
    scipy \
    pyiqa \
    timm \
    scikit-learn \
    scikit-image \
    pillow \
    pyyaml \
    shapely \
    "hydra-core>=1.3.2" \
    "tqdm>=4.66.1" \
    fuzzywuzzy \
    python-Levenshtein \
    iopath \
    orjson \
    requests \
    einops \
    psutil \
    ftfy \
    regex \
    "transformers>=4.57.0" \
    accelerate \
    pillow \
    click \
    faiss-gpu \
    pretrainedmodels

RUN python -m pip uninstall -y opencv-python opencv-python-headless && \
    python -m pip install --no-cache-dir "opencv-python-headless>=4.12.0.88" && \
    python -c "import cv2; print('cv2', cv2.__version__, 'OK')" && \
    python -c "from ultralytics import YOLO; print('ultralytics import OK')"

# 添加模型
RUN python -c "import os; os.makedirs('/root/.cache/torch/hub/checkpoints', exist_ok=True)"
COPY weights/wide_resnet50_2-95faca4d.pth /root/.cache/torch/hub/checkpoints/

# 添加文件
COPY src /workspace/src
COPY bin /workspace/bin
COPY mvtec /workspace/mvtec
COPY mvtec_fake1 /workspace/mvtec_fake1

COPY fake_data_generate.py /workspace/fake_data_generate.py
COPY RECORD.md /workspace/RECORD.md
COPY train.sh /workspace/train.sh
COPY eval.sh /workspace/eval.sh

# 环境变量
ENV PYTHONPATH=/workspace/src

WORKDIR /workspace