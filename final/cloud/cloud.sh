#!/bin/bash
# Laptop-side helper for final/cloud/run_all.sh on a rented GPU machine (Git Bash, macOS or Linux).
#
#   final/cloud/cloud.sh keygen                    # once: make a key, paste the .pub into the provider
#   final/cloud/cloud.sh push   <user@host> <port> # copy the project (committed files + final/eval, final/cloud)
#   final/cloud/cloud.sh start  <user@host> <port> # start run_all.sh in the background (survives disconnects)
#   final/cloud/cloud.sh status <user@host> <port> # current step, last log lines, GPU use
#   final/cloud/cloud.sh fetch  <user@host> <port> # pack the results so far and unpack them into this repo
#   final/cloud/cloud.sh shell  <user@host> <port> # interactive login
#
# The provider shows the address, e.g. Vast.ai "ssh -p 41234 root@ssh5.vast.ai" -> root@ssh5.vast.ai 41234.
# Knobs for `start` are passed through: PHASES, EVAL_CONFIGS, SWEEP_CONFIGS, REPS, CONCURRENCIES, TAG,
# WORK, EVAL_GPU_UTIL. Example: PHASES="kernels sweep" final/cloud/cloud.sh start root@1.2.3.4 22
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
KEY=${KEY:-$HOME/.ssh/qtip_cloud_ed25519}
CMD=${1:-help}; TARGET=${2:-}; PORT=${3:-22}
# On the machine: /workspace persists across restarts on RunPod; elsewhere use the home directory.
RDIR='$( [ -d /workspace ] && [ -w /workspace ] && echo /workspace || echo $HOME )/qtip_vllm_project'

SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
rsh() { ssh "${SSH_OPTS[@]}" -p "$PORT" "$TARGET" "$@"; }
need_target() { [ -n "$TARGET" ] || { echo "usage: $0 $CMD <user@host> <port>"; exit 1; }; }

make_bundle() {   # make_bundle <out.tgz>
  if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
    echo "[note] uncommitted changes to tracked files are NOT copied (the bundle uses HEAD)"
  fi
  local stage f rel
  stage=$(mktemp -d)
  # committed files exactly as stored (LF line endings, whatever core.autocrlf says)
  git -C "$REPO" -c core.autocrlf=false archive --format=tar HEAD | tar -x -C "$stage"
  # the final/ files the run needs (not committed yet); strip CR so bash and python see LF
  for f in "$REPO"/final/eval/*.py "$REPO"/final/eval/*.md "$REPO"/final/eval/*.sbatch \
           "$REPO"/final/cloud/*.sh "$REPO"/final/cloud/*.py "$REPO"/final/cloud/*.md; do
    [ -f "$f" ] || continue
    rel=${f#"$REPO"/}
    mkdir -p "$stage/$(dirname "$rel")"
    tr -d '\r' < "$f" > "$stage/$rel"
  done
  chmod +x "$stage"/final/cloud/*.sh
  tar czf "$1" -C "$stage" .
  rm -rf "$stage"
  echo "bundle: $(du -h "$1" | cut -f1)"
}

case $CMD in
bundle)   # bundle <out.tgz>: build the upload locally (for checking)
  make_bundle "${2:?usage: $0 bundle <out.tgz>}" ;;

keygen)
  [ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C qtip-cloud -f "$KEY"
  echo "Public key (paste this into the provider's SSH key settings):"
  cat "$KEY.pub" ;;

push)
  need_target
  tgz=$(mktemp -u).tgz
  make_bundle "$tgz"
  scp "${SSH_OPTS[@]}" -P "$PORT" "$tgz" "$TARGET:qtip_bundle.tgz"
  rsh "touch ~/.no_auto_tmux; d=$RDIR; mkdir -p \$d && tar xzf ~/qtip_bundle.tgz -C \$d && echo \"copied to \$d\""
  rm -f "$tgz" ;;

start)
  need_target
  envs=""
  for v in PHASES EVAL_CONFIGS SWEEP_CONFIGS REPS CONCURRENCIES TAG WORK EVAL_GPU_UTIL; do
    [ -n "${!v:-}" ] && envs+="$v=$(printf %q "${!v}") "
  done
  rsh "cd $RDIR && S=\$(command -v setsid || true); nohup \$S env $envs bash final/cloud/run_all.sh > /dev/null 2>&1 < /dev/null &
       sleep 5; cat \$(cat ~/.qtip_work)/STATUS 2>/dev/null; echo started" ;;

status)
  need_target
  rsh "w=\$(cat ~/.qtip_work 2>/dev/null) || { echo 'not started'; exit 0; }
       echo \"STATUS: \$(cat \$w/STATUS 2>/dev/null)\"
       tail -n ${N:-25} \$w/logs/run_all.log 2>/dev/null
       echo '---'; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
       df -h \$w | tail -1" ;;

fetch)
  need_target
  remote=$(rsh "cd $RDIR && bash final/cloud/run_all.sh --collect > /dev/null 2>&1; ls -t \$(cat ~/.qtip_work)/results_*.tar.gz | head -1" | tail -1)
  [ -n "$remote" ] || { echo "no results on the machine yet"; exit 1; }
  mkdir -p "$REPO/final/cloud/runs"
  local_tgz=$REPO/final/cloud/runs/$(basename "$remote")
  scp "${SSH_OPTS[@]}" -P "$PORT" "$TARGET:$remote" "$local_tgz"
  tar xzf "$local_tgz" -C "$REPO"
  echo "unpacked $(basename "$remote") into the repo:"
  tar tzf "$local_tgz" | grep -E '\.(json|md)$' | head -40 || true ;;

shell)
  need_target; rsh ;;

*)
  sed -n '2,15p' "$0" ;;
esac
