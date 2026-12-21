# От пустой ВМ до результатов первого спринта

Сценарий рассчитан на **Ubuntu Server 22.04 LTS x86_64, одну NVIDIA T4, Bash, пользователя с sudo и SSH на порту 22**. Нужен исходящий HTTPS к репозиториям Ubuntu, PyPI, Hugging Face и OpenRouter. Желательно иметь около 30 ГБ свободного места под окружение, веса и временные файлы. Если образ ещё можно выбрать, берите Ubuntu 22.04. Для другой ОС сначала уточните команды установки драйвера и Python.

Команды с пометкой **Mac** выполняйте в локальном терминале. Остальные команды выполняйте **на ВМ**. Порт 8000 наружу открывать не нужно. Для переноса файлов достаточно SSH. Git и коммиты для этого не нужны.

## 1. Mac — подключиться

Для ssh и scp используется алиас `Host praktikum` из `~/.ssh/config`. Проверьте адрес, пользователя, путь к ключу и keepalive командой `ssh -G praktikum`. Если доступ к адресу ВМ идёт через учебный VPN, сначала подключите его на Mac по уроку 01_5_2.

```bash
PROJECT="$HOME/git_projects/praktikum-ai-engineer-projects/sprint_1_project_product_cards"
ssh praktikum
```

При первом входе сверьте отпечаток SSH с данными провайдера. Приватный ключ остаётся на Mac. В новом локальном терминале заново задайте PROJECT.

### Автоматический запуск с Mac на подготовленной ВМ

В локальном терминале выполните `caffeinate -i bash ~/git_projects/praktikum-ai-engineer-projects/run-cards-vm.sh`. Скрипт использует алиас praktikum, запускает GPU-этап в tmux и забирает результаты. Если есть файл .cards-vm-current, эта же команда подключится к сохранённому прогону. Без файла начнётся новый. Для просмотра логов используйте `bash ~/git_projects/praktikum-ai-engineer-projects/run-cards-vm.sh --logs`. Ручные команды ниже относятся к отдельному запуску в ~/cards.

## 2. Сразу после SSH — выяснить, что уже есть

### 2.1. Система, GPU и запущенные сервисы

Скопируйте блок целиком. Он ничего не устанавливает, не требует sudo, не запускает модель и не скачивает веса. Проверяется только локальный HTTP-адрес. Отсутствие отдельной команды на чистой машине нормально.

```bash
echo '=== Система и свободные ресурсы ==='
id
cat /etc/os-release
uname -mr
nproc
free -h
df -h "$HOME" /tmp

echo '=== Доступные команды ==='
for tool in sudo curl tmux nano python3 pip3 conda vllm nvidia-smi nvcc lspci ss docker tailscale; do
  command -v "$tool" || echo "$tool не найден в PATH"
done

echo '=== GPU, драйвер, занятая память и процессы ==='
if command -v lspci >/dev/null; then
  lspci | grep -i nvidia
else
  grep -il '^0x10de$' /sys/bus/pci/devices/*/vendor 2>/dev/null
fi
if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
if command -v nvcc >/dev/null; then nvcc --version; fi

echo '=== Сервисы ==='
if command -v tmux >/dev/null; then tmux ls; fi
if command -v docker >/dev/null; then docker ps --format '{{.Names}} {{.Image}} {{.Ports}}'; fi
if command -v ss >/dev/null; then ss -ltnp 'sport = :8000'; fi
if command -v curl >/dev/null; then
  curl --noproxy '*' --max-time 5 -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/v1/models
fi

echo '=== Окружения и предыдущие результаты ==='
echo "venv: ${VIRTUAL_ENV:-нет}, conda: ${CONDA_PREFIX:-нет}"
if command -v conda >/dev/null; then conda env list; fi
find "$HOME" /opt -maxdepth 5 -name pyvenv.cfg -print 2>/dev/null
ls -ld ~/cards ~/cards/outputs ~/cards/logs 2>/dev/null
du -sh "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Qwen--Qwen2.5-1.5B-Instruct" 2>/dev/null || echo 'Веса в стандартном кеше пользователя не найдены'
```

В nvidia-smi посмотрите название GPU, Memory-Usage и процессы. Поле CUDA Version показывает возможности драйвера. Отсутствие nvcc допустимо для готовой сборки. Если GPU занята, выясните, что запущено, прежде чем запускать ещё один сервер. Наличие каталога кеша не гарантирует, что скачаны все файлы.

### 2.2. Проверить Python и пакеты

Если python3 есть, выполните блок в текущей оболочке. Затем повторите его в подходящем окружении из предыдущего вывода. Например, для найденного `/home/ubuntu/llm_venv/pyvenv.cfg` выполните `source ~/llm_venv/bin/activate`. Для Conda используйте `conda activate ИМЯ`. Активируйте только знакомые окружения. Если python3 отсутствует, переходите к пункту 2.3.

```bash
python3 -V
python3 -m pip --version
command -v vllm
python3 - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

print("Python:", sys.executable)
for name in ("vllm", "torch", "transformers", "openai", "numpy"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "не установлен")
try:
    import torch
    print("CUDA сборки PyTorch:", torch.version.cuda)
    print("CUDA доступна:", torch.cuda.is_available())
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
except Exception as exc:
    print("Ошибка проверки PyTorch:", exc)
PY
```

### 2.3. Выбрать дальнейшие шаги

| Что обнаружили | Что делать |
|---|---|
| HTTP 200 и в data есть id `Qwen/Qwen2.5-1.5B-Instruct` | Если это ваш vLLM с известными настройками из шага 5, используйте его. Проверьте клиентские пакеты, затем выполните smoke. Второй сервер не запускайте. |
| HTTP 401/403, другая модель или порт занят без ответа | Уточните владельца, адрес и параметры сервиса. Скрипты ожидают localhost:8000 и ключ local. Не останавливайте чужой процесс. |
| Connection refused, порт свободен | Сервер не слушает порт. Если vLLM уже установлен, проверьте окружение в шаге 4 и запустите сервер в шаге 5. |
| nvidia-smi видит T4 и PyTorch видит CUDA | Драйвер и перезагрузка не нужны. Проверьте наличие системных утилит и переходите к 2.5. |
| nvidia-smi работает, но torch отсутствует или CUDA недоступна | Сначала проверьте выбранный Python и сборку PyTorch. Для нового окружения используйте шаг 4. |
| NVIDIA видна в PCI, но nvidia-smi отсутствует или выдаёт ошибку | Проверьте установленные драйверы командой `dpkg -l | grep nvidia`. Для чистого образа выполните 2.4. |
| NVIDIA не обнаружена даже в PCI | Проверьте подключение GPU в панели провайдера до установки драйвера. |
| Уже есть ~/cards, результаты или сессия cards | Перед копированием проверьте правки и сохраните результаты по шагу 9. К существующей сессии подключайтесь через `tmux attach -t cards`. |

### 2.4. Только если чего-то не хватает — системные пакеты и драйвер

Для Ubuntu 22.04 оставьте в команде установки только недостающие пакеты. Если всё есть, пропустите блок. Для уже работающего окружения не нужны пакеты сборки и создания venv.

```bash
sudo -v
sudo apt-get update
sudo apt-get install -y curl ca-certificates python3 python3-venv python3-dev build-essential tmux nano
```

Если драйвер работает, сразу переходите к 2.5. Остальные команды этого пункта нужны только для установки драйвера.

На чистой системе отсутствие nvidia-smi ожидаемо. Установите рекомендованный [серверный драйвер Ubuntu](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/).

```bash
sudo apt-get install -y ubuntu-drivers-common "linux-headers-$(uname -r)"
sudo ubuntu-drivers list --gpgpu
sudo ubuntu-drivers install --gpgpu
dpkg -l | grep 'nvidia-driver-'
```

Если nvidia-smi по-прежнему отсутствует, установите nvidia-utils той же ветки, что и установленный драйвер. Например, для nvidia-driver-535-server выполните `sudo apt-get install -y nvidia-utils-535-server`. Затем перезагрузите ВМ.

```bash
sudo reboot
```

**Mac.** После разрыва SSH дождитесь загрузки ВМ, при необходимости обновите HostName в ~/.ssh/config и снова выполните `ssh praktikum`.

### 2.5. Подготовить каталог для копирования

На ВМ проверьте GPU и Python. При ошибке остановитесь до выхода из SSH.

```bash
nvidia-smi
python3 --version
```

Если nvidia-smi не работает, остановитесь до установки Python-пакетов. Проверьте `lsmod | grep nvidia` и `sudo journalctl -k -b | grep -i nvidia`. При ошибке загрузки модуля проверьте соответствие заголовков текущему ядру и требования Secure Boot у провайдера.

Если проверки прошли, выполните на ВМ

```bash
mkdir -p ~/cards
exit
```

## 3. Mac — отправить проект и запустить все замеры

После проверки ВМ по шагам 1–2 скопируйте код, данные и зависимости в ~/cards. При повторном запуске проверьте, что в этой папке нет несохранённых правок скриптов.

```bash
cd "$PROJECT"
scp README.md run.sh run_vm.py run_batch.py check_metrics.py compare_api.py requirements.txt dev.jsonl benchmark.jsonl "praktikum:cards/"
ssh praktikum
```

**ВМ.** В рабочей оболочке или внутри tmux выполните одну команду.

```bash
cd ~/cards && bash run.sh
```

Скрипт проверит окружение, при необходимости создаст .venv, запустит vLLM, проведёт подбор параметров, замеры, benchmark и сравнение. При запросе вставьте ключ OpenRouter. Используется платная модель openai/gpt-oss-20b с лимитами цены из README проекта. Если API недоступен, после настройки сети или VPN повторите только этот этап командой `cd ~/cards && bash run.sh --api-only`. Сводка появится в ~/cards/outputs/summary.md.

**Mac.** После завершения заберите результаты в новую папку.

```bash
DEST="$HOME/git_projects/praktikum-ai-engineer-projects/cards-vm-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$DEST"
scp -r "praktikum:cards/outputs" "$DEST/"
cat "$DEST/outputs/summary.md"
```

Проверьте, что скачались report.json, predictions.jsonl и таблицы. После автоматического прогона шаги 4–9 ниже не нужны. Они оставлены для ручной диагностики. Повторный ручной benchmark заменит результаты. Запущенный скриптом сервер завершится автоматически, ВМ остановите в панели провайдера.

## 4. Выбрать или создать окружение на ВМ

Запустите tmux, чтобы загрузки и эксперименты продолжались при обрыве SSH.

```bash
tmux new -A -s cards
```

Внутри tmux выполните следующие команды. Для отключения нажмите Ctrl+B, отпустите и нажмите D. После нового подключения вернитесь командой `tmux attach -t cards`. После перезагрузки ВМ сессию и сервер придётся запустить заново.

```bash
cd ~/cards
wc -l dev.jsonl benchmark.jsonl
```

**Если окружение уже есть**, активируйте его той же командой, что в 2.2, и переходите к проверке ниже. После нового SSH активация обычно сбрасывается. При отличающихся версиях сначала проверьте импорты и smoke. Не обновляйте пакеты в общем окружении.

**Если подходящего окружения нет**, создайте отдельное. Если ~/cards-venv уже занято другим окружением, выберите новое имя и используйте его во всех командах.

```bash
python3 -m venv ~/cards-venv
source ~/cards-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir -r requirements.txt \
  'vllm==0.6.6' 'transformers==4.47.1' 'numpy==1.26.4' 'openai==1.59.9'
```

**Проверка окружения.** Когда сервер уже работает отдельно, например в Docker, клиенту достаточно `python -c 'import openai; from transformers import AutoTokenizer'`. Если клиентских пакетов нет, создайте отдельное окружение как выше и вместо установки vLLM выполните `python -m pip install -r requirements.txt 'transformers==4.47.1' 'openai==1.59.9'`. Для запуска собственного сервера проверьте весь стек.

```bash
command -v python
command -v vllm
python -m pip check
python - <<'PY'
import torch, vllm, transformers, openai
print(vllm.__version__, transformers.__version__, openai.__version__)
print(torch.__version__, torch.version.cuda)
assert torch.cuda.is_available(), "PyTorch не видит CUDA"
print(torch.cuda.get_device_name(0))
PY
```

Ожидаются 40 и 300 строк, отсутствие конфликтов пакетов и имя GPU. Версии vLLM, Transformers и NumPy взяты из урока 01_5_2. Для [готовой сборки vLLM 0.6.6](https://docs.vllm.ai/en/v0.6.6/getting_started/installation.html) отдельная установка CUDA Toolkit и предварительная установка PyTorch не требуются.

В каждой новой оболочке на ВМ выполните этот блок перед работой со скриптами. Замените строку source командой активации выбранного окружения, если используете другое.

```bash
cd ~/cards
source ~/cards-venv/bin/activate
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
set -o pipefail
mkdir -p logs
```

## 5. Запустить vLLM и проверить готовность

Если нужный сервер уже работает, пропустите блок с nohup и сразу выполните curl и smoke. Останавливайте в шаге 10 только сервер, который сами запустили.

```bash
nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype half --max-model-len 4096 \
  --gpu-memory-utilization 0.9 --enforce-eager > logs/vllm.log 2>&1 &
echo $! > logs/vllm.pid
tail -f logs/vllm.log
```

Первый запуск скачивает веса. Дождитесь сообщения о запуске HTTP-сервера. Ctrl+C завершит просмотр лога, сервер останется работать. При ошибке смотрите последние строки лога. Если не хватает памяти, проверьте процессы через nvidia-smi и убедитесь, что не запущена вторая копия vLLM.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python run_batch.py smoke
```

В списке моделей должна быть Qwen/Qwen2.5-1.5B-Instruct. Второй вызов прогреет модель и покажет карточку, ошибки и usage. При отказе соединения проверьте `tail -n 80 logs/vllm.log`. Пока smoke не получает ответ, дальнейшие замеры не запускайте.

## 6. Подобрать параметры и параллелизм

Запускайте этапы последовательно без другой нагрузки на GPU. Файлы в logs сохраняют вывод для таблиц README. Повтор команды с тем же именем файла заменяет предыдущий лог.

```bash
python run_batch.py grid | tee logs/grid.jsonl
wc -l logs/grid.jsonl
```

Должно быть 10 строк для первых 20 товаров dev. Первая строка задаёт базу, остальные меняют один параметр. Повторов при браке здесь нет. Сравните run.params, metrics.valid_rate, metrics.avg_description_length и run.output_tokens. При равной валидности отдайте предпочтение меньшему расходу токенов. Для top_k значение -1 снимает ограничение.

Откройте `nano run_batch.py`, поменяйте значения в строке PARAMS в начале файла. Сохраните Ctrl+O, Enter, выйдите Ctrl+X. Сервер перезапускать не требуется.

```bash
python run_batch.py dev | tee logs/dev.jsonl
```

Нужно ≥ 32 валидных из 40 с учётом одного разрешённого повтора. Если меньше, изучите metrics.errors_by_reason, уточните SYSTEM или PARAMS и повторите dev. При изменении промпта обновите замеры сетки для сопоставимости.

```bash
python run_batch.py speed | tee logs/speed.jsonl
```

Получите четыре строки для concurrency 1, 4, 16 и 32 на одних и тех же 40 товарах. Сравните metrics.throughput, run.avg_latency и metrics.valid_rate. Выберите точку с высокой скоростью при валидности ≥ 80% и приемлемой задержке. Для 300 товаров за 480 с нужно ≥ 0,625 товара/с. Для цены ВМ ≤ 25 ₽/1000 нужно ≥ 0,723 товара/с. Подтвердите результат полным прогоном.

## 7. Полный benchmark и локальная часть сравнения

Замените 16 выбранным значением. **Каждый benchmark перезаписывает оба файла outputs, включая уже внесённое сравнение с API.** Поэтому запускайте его до compare_api.py.

```bash
C=16
python run_batch.py benchmark --concurrency "$C" | tee logs/benchmark.jsonl
wc -l outputs/predictions.jsonl
python -m json.tool outputs/report.json
```

Проверьте 300 строк, run.n = 300, metrics.valid ≥ 240 и run.elapsed_sec ≤ 480. Если порог не достигнут, вернитесь к шагу 6. Для сравнения с OpenRouter отдельно выполните прогон на первых 20 товарах dev с одним одновременным запросом.

```bash
python run_batch.py compare --concurrency 1 | tee logs/compare.jsonl
```

Этот результат хранится в logs/compare.jsonl. Для расчёта итоговой цены ВМ используйте полный benchmark.

## 8. Сравнить с OpenRouter

Проверьте доступ из той среды, где запустите compare_api.py. VPN на Mac сам по себе не меняет маршрутизацию ВМ. Для учебной сети следуйте уроку 01_5_2. Если VPN нужен на Ubuntu, войдите в курс в браузере, установите [Tailscale для Ubuntu 22.04](https://pkgs.tailscale.com/stable/#ubuntu-jammy) командами ниже. Если доступ уже есть, пропустите этот блок. Не меняйте VPN на ВМ, если текущий SSH зависит от него.

```bash
curl -fsS https://pkgs.tailscale.com/stable/ubuntu/jammy.noarmor.gpg | sudo tee /usr/share/keyrings/tailscale-archive-keyring.gpg >/dev/null
curl -fsS https://pkgs.tailscale.com/stable/ubuntu/jammy.tailscale-keyring.list | sudo tee /etc/apt/sources.list.d/tailscale.list >/dev/null
sudo apt-get update
sudo apt-get install -y tailscale
sudo systemctl enable --now tailscaled
sudo tailscale up --shields-up --accept-routes --login-server https://vpn-ai-engineer.education-services.ru/
tailscale status
```

При первом входе откройте ссылку авторизации из терминала в браузере. Проверьте доступ и посмотрите актуальные бесплатные модели.

```bash
curl -fsS https://openrouter.ai/api/v1/models | python -c 'import json,sys; print(*(m["id"] for m in json.load(sys.stdin)["data"] if m["id"].endswith(":free")), sep="\n")'
```

Выберите обычную текстовую instruct-модель. Введите полный ID из списка, сохранив [суффикс :free](https://openrouter.ai/docs/guides/routing/model-variants/free). Ввод ключа скрыт, его значение не попадёт в историю команд. Не вставляйте ключ в файлы проекта.

```bash
read -rp 'ID модели OpenRouter: ' API_MODEL
read -rsp 'Ключ OpenRouter: ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
python compare_api.py "$API_MODEL"
unset OPENROUTER_API_KEY
```

Скрипт читает существующий outputs/report.json и добавляет api_comparison. Проверьте n = 20, ненулевые токены, valid_rate и api_errors. При массовых 429 дождитесь восстановления лимита. При 401 проверьте ключ, при 400 — ID и совместимость параметров. Если не было ни одного ответа с usage, отчёт не обновится. Повторите только шаг 8, когда проблема устранена.

## 9. Проверить результаты и забрать их на Mac

**ВМ.** Эта проверка сверяет карточки с входом в исходном порядке и пересчитывает стоимость по формулам задания.

```bash
python - <<'PY'
import json, math
from pathlib import Path
from check_metrics import validate, vllm_cost, api_cost

report = json.loads(Path("outputs/report.json").read_text())
run, metrics, api = (report[k] for k in ("run", "metrics", "api_comparison"))
items = Path("benchmark.jsonl").read_text().splitlines()
cards = Path("outputs/predictions.jsonl").read_text().splitlines()
assert len(items) == len(cards) == run["n"] == 300
valid = sum(not validate(raw, json.loads(item)["product_id"])[1]
            for item, raw in zip(items, cards))
assert valid == metrics["valid"] and math.isclose(valid / 300, metrics["valid_rate"])
assert api["n"] == 20 and api["input_tokens"] > 0
vm, external = vllm_cost(run), api_cost(api)
assert math.isclose(vm, metrics["cost_vllm_per_1000"])
assert math.isclose(external, api["cost_per_1000"])
print("Валидных", valid, "из 300, секунд", run["elapsed_sec"])
for name, price in [("ВМ", vm), ("API", external)]:
    print(name, "₽/1000", round(price, 2), "₽/50000", round(price * 50, 2))
assert valid >= 240 and run["elapsed_sec"] <= 480
assert min(vm, external) <= 25, "Оба варианта превышают бюджет"
PY
```

**Mac.** Откройте второй терминал и задайте PROJECT из шага 1. Сначала загрузите всё во временную папку, чтобы сохранить местные правки.

```bash
RESULTS=$(mktemp -d)
echo "$RESULTS"
scp -r "praktikum:cards/outputs" "praktikum:cards/logs" "praktikum:cards/run_batch.py" "$RESULTS/"
wc -l "$RESULTS/outputs/predictions.jsonl"
python3 -m json.tool "$RESULTS/outputs/report.json"
diff -u "$PROJECT/run_batch.py" "$RESULTS/run_batch.py"
```

Убедитесь, что файлы скачались и разница в коде соответствует подбору PARAMS и SYSTEM. Если на Mac были другие правки, перенесите изменения вручную. Иначе скопируйте финальную версию. Команды заменяют одноимённые файлы.

```bash
mkdir -p "$PROJECT/outputs"
cp "$RESULTS/outputs/predictions.jsonl" "$RESULTS/outputs/report.json" "$PROJECT/outputs/"
cp "$RESULTS/run_batch.py" "$PROJECT/"
```

Заполните README.md проекта до удаления временной папки.

| Данные для отчёта | Где взять |
|---|---|
| Параметры, длина описаний, выходные токены | logs/grid.jsonl |
| Проверка выбранного конфига | logs/dev.jsonl |
| Скорость, задержка и валидность при разном concurrency | logs/speed.jsonl |
| Сравнение на 20 товарах | logs/compare.jsonl и api_comparison в outputs/report.json |
| Время на 300, брак, итоговая цена ВМ | run и metrics в outputs/report.json |

В таблице сравнения разделите входные и выходные токены каждого прогона на 20. Для задержки возьмите avg_latency. Укажите сетевую задержку API и фактические ошибки. Для решения на 50 000 товаров используйте цены из шага 9, укажите выбранный вариант и проверьте именно его лимит 25 ₽/1000. Обоснуйте число часов простоя и рассчитайте точку окупаемости по формуле README.

## 10. Остановить ВМ

После проверки локальных копий вернитесь на ВМ. Если сервер ещё запущен, сверьте команду процесса с vllm serve перед остановкой.

```bash
cd ~/cards
ps -p "$(cat logs/vllm.pid)" -o pid,args
```

Если это запущенный вами сервер, выполните `kill "$(cat logs/vllm.pid)"`. Дождитесь освобождения GPU по nvidia-smi. Остановите ВМ в панели провайдера и проверьте статус аренды. Выход из SSH и остановка vLLM сами по себе не прекращают оплату ВМ.
