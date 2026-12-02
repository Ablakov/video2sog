#!/usr/bin/env bash
# Обработка видео на Vast.ai: найти видеокарту → арендовать → установить → обработать → забрать → удалить.
#
#   pipeline/vast.sh check                  CLI, ключ API, баланс
#   pipeline/vast.sh login                  вход с 2FA (без него Vast.ai не даёт арендовать через CLI)
#   pipeline/vast.sh offers                 подходящие видеокарты, самые дешёвые сверху
#   pipeline/vast.sh up [ID_ПРЕДЛОЖЕНИЯ]    арендовать (по умолчанию — самое дешёвое; платно с этого момента)
#   pipeline/vast.sh install                только с VAST_IMAGE=base: установить программы (40–90 мин)
#   pipeline/vast.sh run kv.mp4 [fast|standard] [--min-duration 8]   обработать видео
#   pipeline/vast.sh logs [install|ИМЯ]     снова показать ход установки или обработки
#   pipeline/vast.sh fetch ИМЯ              забрать scene.sog и report.json
#   pipeline/vast.sh status                 состояние, цена, сколько потрачено
#   pipeline/vast.sh ssh                    зайти на машину
#   pipeline/vast.sh down                   удалить машину (оплата прекращается)
#
# Настройки (переменные окружения): VAST_QUERY (фильтр поиска), VAST_DISK_GB (150),
# RESULTS_DIR (~/Desktop/video2sog-results).
#
# Docker внутри машин Vast.ai запрещён, поэтому вместо сборки образа install.sh ставит всё прямо
# в контейнер на основе nvidia/cuda:12.8.1-devel-ubuntu24.04 (тот же рецепт, что в Dockerfile).
# Vast.ai работает по предоплате: потратить больше баланса невозможно — кладите на счёт столько,
# сколько готовы потратить на тест.
set -euo pipefail

# По умолчанию — готовый образ со всеми программами (собирает GitHub Actions, см. publish.sh):
# машина поднимается за 5–10 минут, шаг install не нужен. VAST_IMAGE=base — чистый образ CUDA
# и установка install.sh (около часа), например чтобы проверить новые версии программ.
BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
READY_IMAGE=ghcr.io/ablakov/video2sog:latest
IMAGE="${VAST_IMAGE:-$READY_IMAGE}"
[[ "$IMAGE" == base ]] && IMAGE="$BASE_IMAGE"
DISK_GB="${VAST_DISK_GB:-150}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/Desktop/video2sog-results}"
# Одна видеокарта от 20 ГБ поколения Ampere и новее (RTX 30xx/40xx/50xx, A10, L4, A100…), драйвер с CUDA 12.8+, надёжный хост с прямыми портами и быстрым интернетом,
# недорогой трафик; без Китая — оттуда медленно или недоступно скачиваются GitHub и PyPI.
# Готовый образ собран под архитектуры 8.6 (RTX 30xx, A10, A5000) и 8.9 (RTX 40xx, L4) — ищем только их.
CAPS='compute_cap>=800'
[[ "$IMAGE" != "$BASE_IMAGE" ]] && CAPS='compute_cap in [860,890]'
QUERY="${VAST_QUERY:-num_gpus=1 gpu_ram>=20 $CAPS cuda_vers>=12.8 disk_space>=$DISK_GB reliability>0.98 direct_port_count>=2 inet_down>=500 inet_down_cost<=0.005 verified=true rentable=true geolocation notin [CN]}"
LABEL=video2sog

HERE="$(cd "$(dirname "$0")" && pwd)"
STATE="$HERE/.vast-state"  # id машины, адрес (в .gitignore)
KEY="$HOME/.ssh/video2sog-vast"
KNOWN="$HOME/.ssh/known_hosts_video2sog_vast"

say() { printf '\033[1m▸ %s\033[0m\n' "$*"; }
die() { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

state_get() { [[ -f "$STATE" ]] && grep -E "^$1=" "$STATE" | cut -d= -f2- || true; }
state_set() {
  touch "$STATE"
  grep -vE "^$1=" "$STATE" > "$STATE.tmp" || true
  echo "$1=$2" >> "$STATE.tmp"
  mv "$STATE.tmp" "$STATE"
}

# JSON из stdin → значение по выражению Python (d — разобранный JSON).
jq_() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
# Данные машины: show instance --raw отдаёт объект (или обёртку с instances) — приводим к одному объекту.
inst_json() { vastai show instance "$1" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); d=d.get('instances', d) if isinstance(d, dict) else d; d=d[0] if isinstance(d, list) else d; print(json.dumps(d))"; }

need_vast() {
  command -v vastai >/dev/null || die 'Не найден vastai. Установка: pipeline/README-vast.md, шаг 2.'
  vastai show user --raw >/dev/null 2>&1 || die 'Vast.ai не принимает ключ API. Выполните: vastai set api-key (README-vast.md, шаг 3).'
}

SSH_OPTS() { echo "-i $KEY -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KNOWN -o ServerAliveInterval=30 -o ConnectTimeout=10"; }
ssh_() { [[ -n "$(state_get host)" ]] || die 'Машина не арендована. Сначала: pipeline/vast.sh up'; ssh $(SSH_OPTS) -p "$(state_get port)" "root@$(state_get host)" "$@"; }
scp_() { scp $(SSH_OPTS) -P "$(state_get port)" "$@"; }
remote() { echo "root@$(state_get host)"; }

# Понятное сообщение об ошибке Vast.ai (2FA, баланс, занятое предложение).
vast_fail() {
  local out="$1"
  if grep -qi 'two factor\|2FA' <<<"$out"; then
    die $'В аккаунте Vast.ai включена двухфакторная защита: войдите с кодом и повторите команду.\n  Приложение-аутентификатор: vastai tfa login --method-type totp -c КОД\n  (подробнее — README-vast.md, шаг 3)'
  elif grep -qi 'credit\|balance\|insufficient' <<<"$out"; then
    die "Не хватает средств на балансе Vast.ai: $out"
  elif grep -qi 'unavailable\|no_such_ask\|not available\|already' <<<"$out"; then
    die "Предложение уже занято. Выберите другое: pipeline/vast.sh offers, затем pipeline/vast.sh up ID"
  fi
  die "Vast.ai вернул ошибку: $out"
}

balance() { vastai show user --raw 2>/dev/null | jq_ "round(float(d.get('credit', d.get('balance', 0)) or 0), 2)" 2>/dev/null || echo '?'; }

cmd_login() {
  command -v vastai >/dev/null || die 'Не найден vastai (README-vast.md, шаг 2).'
  echo 'Вход в Vast.ai с двухфакторной защитой.'
  echo '  1 — код из приложения-аутентификатора (Google Authenticator, 1Password…)'
  echo '  2 — код по почте'
  echo '  3 — код по SMS'
  local choice code secret
  read -r -p 'Способ [1]: ' choice
  case "${choice:-1}" in
    1)
      read -r -p 'Код из приложения: ' code
      vastai tfa login --method-type totp -c "$code" ;;
    2|3)
      local type=email; [[ "$choice" == 3 ]] && type=sms
      say 'Отправляю код…'
      vastai "tfa" "send-$type"
      read -r -p 'secret из строки выше: ' secret
      read -r -p 'Код из письма или SMS: ' code
      vastai tfa login --method-type "$type" --secret "$secret" -c "$code" ;;
    *) die 'Нужно 1, 2 или 3' ;;
  esac
  say 'Проверка: pipeline/vast.sh check'
}

cmd_check() {
  need_vast
  say "Vast.ai: ключ API принят, баланс \$$(balance)"
  if [[ -f "$KEY.pub" ]]; then echo "  SSH-ключ: $KEY.pub"; else echo '  SSH-ключ будет создан при первом up'; fi
  [[ -n "$(state_get instance)" ]] && echo "  Уже арендована машина $(state_get instance) — pipeline/vast.sh status"
  return 0
}

offers_json() { vastai search offers "$QUERY" -o 'dph' --limit "${1:-8}" --raw; }

cmd_offers() {
  say 'Подходящие видеокарты (цена — за машину с диском; трафик — за ГБ)'
  offers_json 8 | python3 -c "
import json, sys
d = json.load(sys.stdin)
d = d.get('offers', d) if isinstance(d, dict) else d
if not d:
    print('  ничего не найдено — ослабьте фильтр VAST_QUERY'); sys.exit()
print(f\"  {'ID':>10}  {'видеокарта':<12} {'\$/ч':>6}  {'трафик \$/ГБ':>11}  {'надёжн.':>7}  место\")
for o in d:
    print(f\"  {o['id']:>10}  {o['gpu_name']:<12} {o.get('dph_total', 0):>6.3f}  {o.get('inet_down_cost', 0):>11.4f}  {o.get('reliability', 0):>7.3f}  {o.get('geolocation', '')}\")
"
}

ensure_key() {
  if [[ ! -f "$KEY" ]]; then
    say "Создаю SSH-ключ $KEY"
    mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
    ssh-keygen -q -t ed25519 -N '' -C video2sog-vast -f "$KEY"
  fi
  local pub; pub="$(cut -d' ' -f2 "$KEY.pub")"
  if ! vastai show ssh-keys --raw 2>/dev/null | grep -q "$pub"; then
    say 'Добавляю публичный ключ в аккаунт Vast.ai (он подставляется в новые машины)'
    # Передаём содержимое ключа: vastai 1.12 с путём к файлу сохраняет в аккаунт сам путь.
    local out; out="$(vastai create ssh-key "$(cat "$KEY.pub")" -y 2>&1 || true)"
    vastai show ssh-keys --raw 2>/dev/null | grep -q "$pub" || vast_fail "$out"
  fi
}

# Адрес SSH: из ssh-url (ssh://root@host:port), иначе из данных машины.
ssh_addr() {
  local id="$1" url
  url="$(vastai ssh-url "$id" 2>/dev/null | grep -oE 'ssh://[^ ]+' | head -1 || true)"
  if [[ "$url" =~ ^ssh://[^@]+@([^:]+):([0-9]+) ]]; then
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"
    return
  fi
  inst_json "$id" | jq_ "(d.get('public_ipaddr') or d.get('ssh_host')) + ' ' + str((d.get('ports') or {}).get('22/tcp', [{}])[0].get('HostPort') or d.get('ssh_port'))"
}

cmd_up() {
  need_vast
  [[ -z "$(state_get instance)" ]] || die "Машина уже арендована: $(state_get instance). Удалить: pipeline/vast.sh down"
  ensure_key
  local offer="${1:-}"
  if [[ -z "$offer" ]]; then
    offer="$(offers_json 1 | jq_ "(d.get('offers', d) if isinstance(d, dict) else d)[0]['id']")" || die 'Подходящих видеокарт не нашлось — pipeline/vast.sh offers'
  fi
  local info; info="$(vastai search offers "id=$offer" --raw | jq_ "(lambda o: f\"{o['gpu_name']}, \${o.get('dph_total', 0):.3f}/ч, {o.get('geolocation', '')}\")((d.get('offers', d) if isinstance(d, dict) else d)[0])" 2>/dev/null || echo "предложение $offer")"
  say "Аренда: $info, диск $DISK_GB ГБ"
  local out id
  # NVIDIA_DRIVER_CAPABILITIES=all: без графической части драйвера в контейнере нет Vulkan,
  # и splat-transform сжимает SOG на одном ядре процессора (часами вместо минут).
  out="$(vastai create instance "$offer" --image "$IMAGE" --disk "$DISK_GB" --ssh --direct --label "$LABEL" --cancel-unavail \
        --env '-e NVIDIA_DRIVER_CAPABILITIES=all' \
        --onstart-cmd 'touch /root/.no_auto_tmux' --raw 2>&1 || true)"
  id="$(printf '%s' "$out" | jq_ "d['new_contract']" 2>/dev/null)" || vast_fail "$out"
  state_set instance "$id"
  state_set started "$(date +%s)"
  echo "  машина $id"

  say 'Ждём запуска (машина скачивает образ — обычно 5–10 минут)'
  local st=''
  for _ in $(seq 1 240); do
    st="$(inst_json "$id" 2>/dev/null | jq_ "d.get('actual_status') or ''" 2>/dev/null || true)"
    [[ "$st" == running ]] && break
    printf '  %s\r' "${st:-loading}"
    sleep 10
  done
  [[ "$st" == running ]] || die "Машина не запустилась за 40 минут (статус: ${st:-?}). Удалите её: pipeline/vast.sh down — и попробуйте другое предложение."
  read -r host port < <(ssh_addr "$id")
  state_set host "$host"
  state_set port "$port"
  # Адреса машин Vast.ai повторяются: старый ключ того же адреса мешал бы подключиться.
  ssh-keygen -R "[$host]:$port" -f "$KNOWN" >/dev/null 2>&1 || true
  echo "  SSH: root@$host -p $port"
  for _ in $(seq 1 30); do ssh_ true 2>/dev/null && break; sleep 5; done
  ssh_ 'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader' || die 'Машина не отвечает по SSH: pipeline/vast.sh status'
  if [[ "$IMAGE" == "$BASE_IMAGE" ]]; then
    say 'Готово. Дальше: pipeline/vast.sh install'
  else
    say 'Готово, программы уже в образе. Дальше: pipeline/vast.sh run ВИДЕО'
  fi
}

# Долгая команда на машине: в фоне через nohup (обрыв SSH её не прервёт), журнал — в файл.
remote_bg() {
  local log="$1"; shift
  ssh_ "nohup bash -c $(printf '%q' "$*; echo \"[код выхода \$?]\"") > $log 2>&1 < /dev/null & echo \$! > $log.pid"
  follow "$log"
}

follow() {
  local log="$1"
  echo "  журнал на машине: $log (Ctrl+C — перестать смотреть, работа продолжится; снова: pipeline/vast.sh logs)"
  ssh_ "tail -n +1 --pid=\$(cat $log.pid) -F $log 2>/dev/null" || true
}

cmd_install() {
  say 'Копирую скрипты на машину'
  tar -czf - -C "$HERE" install.sh install video2sog.py deblur.py train.py | ssh_ 'mkdir -p /root/pipeline /root/jobs && tar -xzf - -C /root/pipeline'
  say 'Установка (40–90 мин)'
  remote_bg /root/install.log 'bash /root/pipeline/install.sh'
}

cmd_run() {
  local video="${1:?Укажите видео: pipeline/vast.sh run kv.mp4 [fast|standard] [параметры video2sog]}" preset="${2:-fast}"
  shift; [[ $# -gt 0 ]] && shift
  local extra="$*"  # например --min-duration 8 для короткого тестового клипа
  [[ -f "$video" ]] || die "Нет файла $video"
  local base; base="$(basename "$video")"
  local job="${VAST_JOB:-${base%.*}-$preset}"  # VAST_JOB — своё имя задачи, чтобы не перезаписать прошлый результат
  say "Загружаю $base ($(du -h "$video" | cut -f1))"
  ssh_ 'mkdir -p /root/jobs /opt/video2sog'  # с готовым образом шага install нет — папки создаём здесь
  scp_ "$video" "$(remote):/root/jobs/$base"
  scp_ "$HERE/video2sog.py" "$HERE/deblur.py" "$HERE/train.py" "$(remote):/opt/video2sog/"  # свежие версии скриптов
  say "Обработка ($preset) → $job"
  remote_bg "/root/jobs/$job.log" "/opt/venv/bin/python /opt/video2sog/video2sog.py /root/jobs/$base --out /root/jobs/$job --preset $preset $extra"
  echo "  Забрать результат: pipeline/vast.sh fetch $job"
}

cmd_logs() {
  local what="${1:-install}"
  [[ "$what" == install ]] && follow /root/install.log || follow "/root/jobs/$what.log"
}

cmd_fetch() {
  local job="${1:?Укажите задачу: pipeline/vast.sh fetch kv-fast}"
  mkdir -p "$RESULTS_DIR/$job"
  scp_ "$(remote):/root/jobs/$job/report.json" "$RESULTS_DIR/$job/"
  scp_ "$(remote):/root/jobs/$job/scene.sog" "$RESULTS_DIR/$job/" 2>/dev/null || echo '  scene.sog нет — смотрите report.json'
  say "Результат: $RESULTS_DIR/$job"
  cat "$RESULTS_DIR/$job/report.json"
}

cmd_status() {
  need_vast
  local id; id="$(state_get instance)"
  [[ -n "$id" ]] || { echo "Машин нет. Баланс: \$$(balance)"; return; }
  local mins=$(( ($(date +%s) - $(state_get started)) / 60 ))
  inst_json "$id" | python3 -c "
import json, sys
d = json.load(sys.stdin); m = $mins
price = d.get('dph_total') or 0
print(f\"Машина $id: {d.get('gpu_name', '?')}, статус {d.get('actual_status', '?')}, \${price:.3f}/ч\")
print(f'  работает ~{m // 60} ч {m % 60} мин, примерно \${price * m / 60:.2f} без трафика')
"
  echo "  баланс: \$$(balance)"
  ssh_ "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  видеокарта: /'" 2>/dev/null || true
}

cmd_down() {
  need_vast
  local id; id="$(state_get instance)"
  if [[ -n "$id" ]]; then
    say "Удаляю машину $id вместе с диском"
    vastai destroy instance "$id" -y >/dev/null || die "Не удалось удалить $id — удалите в консоли vast.ai (Instances)."
  fi
  rm -f "$STATE"
  say "Готово, оплата остановлена. Баланс: \$$(balance)"
}

case "${1:-}" in
  check) cmd_check ;;
  login) cmd_login ;;
  offers) cmd_offers ;;
  up) shift; cmd_up "$@" ;;
  install) cmd_install ;;
  run) shift; cmd_run "$@" ;;
  logs) shift; cmd_logs "$@" ;;
  fetch) shift; cmd_fetch "$@" ;;
  status) cmd_status ;;
  ssh) ssh_ ;;
  down) cmd_down ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
