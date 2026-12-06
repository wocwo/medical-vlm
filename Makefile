# MedVLM 常用命令（Windows 无 make 时直接复制下列命令）
PY ?= python
PORT ?= 8080

.PHONY: help install install-vl install-all test lint fmt index serve demo ui eval replay deid docker clean

help:
	@echo "install      安装核心依赖 + 开发工具（无需 GPU）"
	@echo "install-vl   额外安装 torch/transformers 等真实推理依赖"
	@echo "test         运行测试（mock 后端，无需 GPU）"
	@echo "lint         代码检查"
	@echo "index        重建知识库向量索引"
	@echo "serve        以 mock 后端启动 HTTP 服务（:$(PORT)）"
	@echo "demo         对内置合成影像跑一次 CLI 诊断"
	@echo "eval         在示例评估集上跑基准"
	@echo "replay       离线回放 reports 里的草稿（repair→verify，不加载模型）"
	@echo "clean        清理缓存与生成物"

install:
	$(PY) -m pip install -e ".[dev,workflow]"

install-vl:
	$(PY) -m pip install -e ".[dev,vl,embed,dicom]"

install-all:
	$(PY) -m pip install -e ".[vl,embed,faiss,dicom,ui,dev,workflow]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

fmt:
	$(PY) -m ruff format src tests

index:
	$(PY) -m medvlm index --rebuild

serve:
	$(PY) -m medvlm serve --mock --port $(PORT)

demo:
	$(PY) -m medvlm diagnose --mock --image data/samples/synthetic_ct.jpg

ui:
	$(PY) -m medvlm ui --mock --port $(PORT)

replay:
	$(PY) scripts/replay_batch.py --batch reports/review-batch-20

eval:
	$(PY) -m medvlm evaluate --mock --dataset data/eval/sample_eval.jsonl

deid:
	@echo "用法: python -m medvlm deid --input scan.dcm --output clean.dcm"

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache reports data/index data/workflow
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
