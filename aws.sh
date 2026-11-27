#!/usr/bin/env bash
# Обработка видео на AWS EC2 с видеокартой: поднять машину → собрать образ → обработать → забрать → удалить.
#
#   pipeline/aws.sh check                  доступ к AWS и лимит на машины с GPU
#   pipeline/aws.sh quota                  запросить лимит на машины с GPU (у новых аккаунтов он 0)
#   pipeline/aws.sh up                     создать машину (платно с этого момента)
#   pipeline/aws.sh build                  собрать Docker-образ на машине (40–90 мин)
#   pipeline/aws.sh run kv.mp4 [fast|standard]   обработать видео
#   pipeline/aws.sh logs [build|ИМЯ]       снова показать ход сборки или обработки
#   pipeline/aws.sh fetch ИМЯ              забрать scene.sog и report.json
#   pipeline/aws.sh status                 состояние машины и сколько она работает
#   pipeline/aws.sh extend [ЧАСЫ]          отодвинуть автоудаление
#   pipeline/aws.sh ssh                    зайти на машину
#   pipeline/aws.sh down                   удалить машину, ключ и правило доступа
#
# Сборщик образа (без видеокарты, обычная машина на 32 ядра): те же команды с AWS_BUILDER=1 —
#   AWS_BUILDER=1 pipeline/aws.sh up / build / logs / status / down
# Видеокарта для сборки не нужна; лимит — на обычные машины, а не на GPU. Состояние — отдельное
# (.aws-builder-state), поэтому сборщик и машина для обработки не мешают друг другу.
#
# Настройки (переменные окружения): AWS_REGION (по умолчанию — регион профиля AWS CLI, у нас ap-southeast-2), INSTANCE_TYPE (g6.2xlarge — L4 24 ГБ,
# 8 ядер, 32 ГБ), DISK_GB (200), AUTO_TERMINATE_HOURS (4), RESULTS_DIR (~/Desktop/video2sog-results).
#
# Страховка от забытой машины: при запуске ей назначается выключение через AUTO_TERMINATE_HOURS,
# а выключение = удаление (instance-initiated-shutdown-behavior terminate). Диск удаляется вместе с ней.
set -euo pipefail

REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || echo ap-southeast-2)}"
BUILDER="${AWS_BUILDER:-0}"
if [[ "$BUILDER" == 1 ]]; then
  INSTANCE_TYPE="${INSTANCE_TYPE:-c7i.8xlarge}"  # 32 ядра, 64 ГБ памяти
else
  INSTANCE_TYPE="${INSTANCE_TYPE:-g6.2xlarge}"
fi
DISK_GB="${DISK_GB:-200}"
AUTO_TERMINATE_HOURS="${AUTO_TERMINATE_HOURS:-4}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/Desktop/video2sog-results}"
if [[ "$BUILDER" == 1 ]]; then
  NAME=video2sog-builder
  AMI_PARAM=/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id
else
  NAME=video2sog
  AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id
fi
SSH_USER=ubuntu

HERE="$(cd "$(dirname "$0")" && pwd)"
STATE="$HERE/.aws-state"  # id машины, адрес и т. п. (в .gitignore)
[[ "$BUILDER" == 1 ]] && STATE="$HERE/.aws-builder-state"
KEY="$HOME/.ssh/$NAME-$REGION.pem"

say() { printf '\033[1m▸ %s\033[0m\n' "$*"; }
die() { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }
aws_() { aws --region "$REGION" "$@"; }

state_get() { [[ -f "$STATE" ]] && grep -E "^$1=" "$STATE" | cut -d= -f2- || true; }
state_set() {
  touch "$STATE"
  grep -vE "^$1=" "$STATE" > "$STATE.tmp" || true
  echo "$1=$2" >> "$STATE.tmp"
  mv "$STATE.tmp" "$STATE"
}

need_aws() {
  command -v aws >/dev/null || die 'Не найден AWS CLI. Установка: pipeline/README-aws.md, шаг 2.'
  aws_ sts get-caller-identity >/dev/null 2>&1 || die 'Нет входа в AWS. Выполните: aws login'
}

ip_of() {
  local id; id="$(state_get instance)"
  [[ -n "$id" ]] || die 'Машина не создана. Сначала: pipeline/aws.sh up'
  aws_ ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
}

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=10)
ssh_() { ssh -i "$KEY" "${SSH_OPTS[@]}" "$SSH_USER@$(state_get ip)" "$@"; }
scp_() { scp -i "$KEY" "${SSH_OPTS[@]}" "$@"; }

# Лимит в vCPU на одновременно работающие машины G и VT (у новых аккаунтов — 0);
# для сборщика — на обычные машины (A, C, D, H, I, M, R, T, Z).
GPU_QUOTA_CODE=L-DB2E81BA  # «Running On-Demand G and VT instances»
[[ "$BUILDER" == 1 ]] && GPU_QUOTA_CODE=L-1216C47A  # «Running On-Demand Standard instances»
gpu_quota() {
  local q
  q="$(aws_ service-quotas get-service-quota --service-code ec2 --quota-code "$GPU_QUOTA_CODE" --query Quota.Value --output text 2>/dev/null \
     || aws_ service-quotas get-aws-default-service-quota --service-code ec2 --quota-code "$GPU_QUOTA_CODE" --query Quota.Value --output text 2>/dev/null || true)"
  [[ "$q" =~ ^[0-9.]+$ ]] && echo "${q%.*}" || true
}

instance_vcpus() {
  aws_ ec2 describe-instance-types --instance-types "$INSTANCE_TYPE" --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text
}

cmd_check() {
  need_aws
  local who; who="$(aws_ sts get-caller-identity --query Arn --output text)"
  say "Вход в AWS: $who"
  say "Регион: $REGION, машина: $INSTANCE_TYPE"
  local q v; q="$(gpu_quota)"; v="$(instance_vcpus)"
  if [[ -z "$q" ]]; then
    echo "  Лимит на машины ($INSTANCE_TYPE) узнать не удалось — проверьте в консоли: Service Quotas → Amazon EC2."
  elif (( q < v )); then
    echo "  ✗ Лимит на машины ($INSTANCE_TYPE): $q vCPU, а нужно $v. Запросите увеличение (pipeline/README-aws.md, шаг 3)."
    return 1
  else
    echo "  ✓ Лимит на машины ($INSTANCE_TYPE): $q vCPU (нужно $v)."
  fi
  local ami; ami="$(aws_ ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)"
  local name; name="$(aws_ ec2 describe-images --image-ids "$ami" --query 'Images[0].Name' --output text)"
  echo "  ✓ Образ системы: $name ($ami)"
  [[ -n "$(state_get instance)" ]] && echo "  Уже создана машина: $(state_get instance) — pipeline/aws.sh status"
  return 0
}

cmd_quota() {
  need_aws
  local v code q
  v="$(instance_vcpus)"
  q="$(gpu_quota)"
  if [[ -n "$q" ]] && (( q >= v )); then say "Лимит уже достаточный: $q vCPU."; return; fi
  code="$GPU_QUOTA_CODE"
  say "Запрос: «Running On-Demand G and VT instances» = $v vCPU в регионе $REGION"
  aws_ service-quotas request-service-quota-increase --service-code ec2 --quota-code "$code" --desired-value "$v" \
    --query 'RequestedQuota.{Status:Status,Value:DesiredValue}' --output table
  echo '  Ответ AWS обычно приходит на почту аккаунта за несколько часов, иногда за 1–2 дня. Проверить: pipeline/aws.sh check'
}

cmd_up() {
  need_aws
  [[ -z "$(state_get instance)" ]] || die "Машина уже создана: $(state_get instance). Удалить: pipeline/aws.sh down"

  say 'Ключ SSH'
  if [[ ! -f "$KEY" ]]; then
    aws_ ec2 delete-key-pair --key-name "$NAME" >/dev/null 2>&1 || true
    mkdir -p "$HOME/.ssh"
    (umask 077; aws_ ec2 create-key-pair --key-name "$NAME" --query KeyMaterial --output text > "$KEY")
  fi
  echo "  $KEY"

  say 'Доступ по SSH только с вашего адреса'
  local myip; myip="$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')"
  local vpc; vpc="$(aws_ ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)"
  [[ "$vpc" != None ]] || die 'В регионе нет VPC по умолчанию. Создайте её в консоли (VPC → Actions → Create default VPC).'
  local sg; sg="$(aws_ ec2 describe-security-groups --filters Name=group-name,Values="$NAME" Name=vpc-id,Values="$vpc" --query 'SecurityGroups[0].GroupId' --output text)"
  if [[ "$sg" == None ]]; then
    sg="$(aws_ ec2 create-security-group --group-name "$NAME" --description 'SSH for video2sog' --vpc-id "$vpc" --query GroupId --output text)"
  fi
  aws_ ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$myip/32" >/dev/null 2>&1 || true
  state_set sg "$sg"
  echo "  $sg, разрешён $myip"

  say 'Образ системы'
  local ami; ami="$(aws_ ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)"
  local root; root="$(aws_ ec2 describe-images --image-ids "$ami" --query 'Images[0].RootDeviceName' --output text)"
  echo "  $ami"

  say "Запуск $INSTANCE_TYPE (автоудаление через $AUTO_TERMINATE_HOURS ч)"
  local userdata
  userdata="$(printf '#!/bin/bash\nshutdown -h +%d\n' $((AUTO_TERMINATE_HOURS * 60)))"
  local id
  id="$(aws_ ec2 run-instances --image-id "$ami" --instance-type "$INSTANCE_TYPE" --count 1 \
        --key-name "$NAME" --security-group-ids "$sg" \
        --block-device-mappings "DeviceName=$root,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
        --instance-initiated-shutdown-behavior terminate \
        --user-data "$userdata" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
        --query 'Instances[0].InstanceId' --output text)"
  state_set instance "$id"
  state_set started "$(date +%s)"
  echo "  $id"
  aws_ ec2 wait instance-running --instance-ids "$id"
  local ip; ip="$(ip_of)"
  state_set ip "$ip"
  echo "  адрес $ip"

  say 'Ждём, пока машина примет SSH'
  for _ in $(seq 1 60); do
    ssh_ true 2>/dev/null && break
    sleep 5
  done
  ssh_ true || die 'Машина не отвечает по SSH. Посмотрите: pipeline/aws.sh status'
  cmd_setup
  say "Готово. Дальше: pipeline/aws.sh build"
}

cmd_setup() {
  say 'Проверка видеокарты, Docker и NVIDIA Container Toolkit'
  ssh_ "BUILDER=$BUILDER bash -s" <<'REMOTE'
set -e
[ "$BUILDER" = 1 ] || nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
[ "$BUILDER" = 1 ] && echo "  $(nproc) ядер, $(free -g | awk '/Mem/{print $2}') ГБ памяти"
command -v rsync >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq rsync >/dev/null; }
if ! command -v docker >/dev/null; then
  echo '  Docker не установлен — ставлю'
  sudo apt-get update -qq && sudo apt-get install -y -qq docker.io >/dev/null
fi
if [ "$BUILDER" != 1 ] && ! command -v nvidia-ctk >/dev/null; then
  echo '  NVIDIA Container Toolkit не установлен — ставлю (по инструкции NVIDIA)'
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit >/dev/null
  sudo nvidia-ctk runtime configure --runtime=docker >/dev/null
  sudo systemctl restart docker
fi
echo "  $(docker --version)"
echo "  $(nvidia-ctk --version | head -1)"
mkdir -p ~/jobs ~/pipeline
REMOTE
}

# Долгая команда на машине: в фоне через nohup (обрыв SSH её не прервёт), журнал — в файл.
remote_bg() {
  local log="$1"; shift
  ssh_ "nohup bash -c $(printf '%q' "$*; echo \"[код выхода \$?]\"") > $log 2>&1 < /dev/null & echo \$! > $log.pid"
  follow "$log"
}

# Показывать журнал, пока работа идёт (tail завершится вместе с процессом).
follow() {
  local log="$1"
  echo "  журнал на машине: $log (Ctrl+C — перестать смотреть, работа продолжится; снова: pipeline/aws.sh logs)"
  ssh_ "tail -n +1 --pid=\$(cat $log.pid) -F $log 2>/dev/null" || true
}

cmd_build() {
  say 'Копирую pipeline на машину'
  rsync -az --delete -e "ssh -i $KEY ${SSH_OPTS[*]}" --exclude '.aws-*state' --exclude '.vast-state' --exclude '__pycache__' "$HERE/" "$SSH_USER@$(state_get ip):pipeline/"
  if [[ "$BUILDER" == 1 ]]; then
    # Как в GitHub Actions: архитектуры RTX 30xx/40xx, A10, L4; памяти много — компилируем шире.
    say 'Сборка образа на сборщике (~1,5–2 ч)'
    remote_bg build.log "sudo docker build --build-arg 'CUDA_ARCHS=8.6;8.9' --build-arg BUILD_JOBS=${BUILD_JOBS:-12} -t video2sog ~/pipeline && sudo docker images video2sog"
  else
    say 'Сборка образа (40–90 мин)'
    remote_bg build.log 'sudo docker build -t video2sog ~/pipeline && sudo docker run --rm --gpus all --entrypoint splat-transform video2sog --list-gpus'
  fi
}

cmd_run() {
  local video="${1:?Укажите видео: pipeline/aws.sh run kv.mp4 [fast|standard]}" preset="${2:-fast}"
  [[ -f "$video" ]] || die "Нет файла $video"
  local base; base="$(basename "$video")"
  local job="${base%.*}-$preset"
  say "Загружаю $base ($(du -h "$video" | cut -f1))"
  scp_ "$video" "$SSH_USER@$(state_get ip):jobs/$base"
  say "Обработка ($preset) → $job"
  remote_bg "jobs/$job.log" "sudo docker run --rm --gpus all -v \$HOME/jobs:/jobs video2sog /jobs/$base --out /jobs/$job --preset $preset"
  echo "  Забрать результат: pipeline/aws.sh fetch $job"
}

cmd_logs() {
  local what="${1:-build}"
  [[ "$what" == build ]] && follow build.log || follow "jobs/$what.log"
}

cmd_fetch() {
  local job="${1:?Укажите задачу: pipeline/aws.sh fetch kv-fast}"
  mkdir -p "$RESULTS_DIR/$job"
  scp_ "$SSH_USER@$(state_get ip):jobs/$job/report.json" "$RESULTS_DIR/$job/"
  scp_ "$SSH_USER@$(state_get ip):jobs/$job/scene.sog" "$RESULTS_DIR/$job/" 2>/dev/null || echo '  scene.sog нет — смотрите report.json'
  say "Результат: $RESULTS_DIR/$job"
  cat "$RESULTS_DIR/$job/report.json"
}

cmd_status() {
  need_aws
  local id; id="$(state_get instance)"
  [[ -n "$id" ]] || { echo 'Машин нет.'; return; }
  local st; st="$(aws_ ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo unknown)"
  local h; h="$(( ($(date +%s) - $(state_get started)) / 60 ))"
  echo "Машина $id ($INSTANCE_TYPE): $st, работает ~$((h / 60)) ч $((h % 60)) мин, адрес $(state_get ip)"
  if [[ "$st" == running ]]; then
    ssh_ 'f=/run/systemd/shutdown/scheduled; if [ -f $f ]; then echo "  автоудаление: $(date -d @$(( $(sed -n "s/^USEC=//p" $f) / 1000000 )) "+%H:%M %Z")"; else echo "  автоудаление: не назначено"; fi; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed "s/^/  видеокарта: /"' || true
  fi
}

cmd_extend() {
  local hours="${1:-2}"
  ssh_ "sudo shutdown -c 2>/dev/null; sudo shutdown -h +$((hours * 60)) 2>&1 | tail -1"
  say "Автоудаление перенесено: через $hours ч"
}

cmd_down() {
  need_aws
  local id; id="$(state_get instance)"
  if [[ -n "$id" ]]; then
    say "Удаляю машину $id (диск удаляется вместе с ней)"
    aws_ ec2 terminate-instances --instance-ids "$id" >/dev/null || true
    aws_ ec2 wait instance-terminated --instance-ids "$id" || true
  fi
  local sg; sg="$(state_get sg)"
  if [[ -n "$sg" ]]; then
    aws_ ec2 delete-security-group --group-id "$sg" >/dev/null 2>&1 && echo "  правило доступа $sg удалено" || true
  fi
  aws_ ec2 delete-key-pair --key-name "$NAME" >/dev/null 2>&1 || true
  rm -f "$KEY" "$STATE"
  say 'Всё удалено, оплата остановлена.'
}

case "${1:-}" in
  check) cmd_check ;;
  quota) cmd_quota ;;
  up) cmd_up ;;
  setup) cmd_setup ;;
  build) cmd_build ;;
  run) shift; cmd_run "$@" ;;
  logs) shift; cmd_logs "$@" ;;
  fetch) shift; cmd_fetch "$@" ;;
  status) cmd_status ;;
  extend) shift; cmd_extend "$@" ;;
  ssh) ssh_ ;;
  down) cmd_down ;;
  *) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
