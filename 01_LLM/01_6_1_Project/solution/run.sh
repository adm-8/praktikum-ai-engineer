#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-},${no_proxy:-}"
export no_proxy="$NO_PROXY"

if [[ $# -gt 1 || ( $# == 1 && $1 != --api-only ) ]]; then
    echo "Использование: bash run.sh [--api-only]" >&2
    exit 2
fi
if [[ ${1:-} != --api-only ]]; then
    command -v nvidia-smi >/dev/null && nvidia-smi -L || {
        echo "Проверьте подключение GPU и драйвер NVIDIA." >&2
        exit 1
    }
fi
# Готовое окружение не изменяем. Для чистой ВМ используем отдельный venv.
python=python3
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
elif [[ -z ${VIRTUAL_ENV:-} && -x ~/cards-venv/bin/python ]]; then
    python="$HOME/cards-venv/bin/python"
fi
imports='import openai, transformers'
if [[ ${1:-} != --api-only ]]; then imports+=', torch, vllm'; fi
if ! "$python" -c "$imports" 2>/dev/null; then
    python3 -m venv .venv || {
        echo "Для Ubuntu установите пакет python3-venv и повторите запуск." >&2
        exit 1
    }
    python=.venv/bin/python
    # Установка по схеме учебной ВМ. Прокси для остальных сервисов сохраняется.
    export NO_PROXY="pypi.org,files.pythonhosted.org,$NO_PROXY"
    export no_proxy="$NO_PROXY"
    export PIP_DISABLE_PIP_VERSION_CHECK=1
    echo "Подготовка pip 24.0 и зависимостей проекта"
    "$python" -m pip install --no-cache-dir 'pip==24.0'
    if [[ ${1:-} == --api-only ]]; then
        "$python" -m pip install -r requirements.txt
    else
        "$python" -m pip install --no-cache-dir -r requirements.txt \
          'vllm==0.6.6' 'transformers==4.47.1' 'numpy==1.26.4' 'openai==1.59.9'
    fi
    "$python" -m pip check
fi
if [[ -z ${OPENROUTER_API_KEY:-} && -t 0 ]]; then
    read -rsp 'OPENROUTER_API_KEY (Enter — пропустить API): ' OPENROUTER_API_KEY
    echo
    export OPENROUTER_API_KEY
fi
exec "$python" run_vm.py "$@"
