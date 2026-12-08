#!/bin/zsh
# Controlled measurement runs for Review Phase 2 Step 3 (macOS, Apple Silicon). TESTING.md 4a.
#
# Before running:
#   1. Quit the Claude app, every browser and every IDE (VS Code, Cursor, PyCharm, Zed...).
#      Each run checks this itself and prints CONTROLLED or UNCONTROLLED (with what was running).
#   2. Plug in to mains. Leave Ollama running (it is part of the system under test).
#   3. Open Terminal.app (not an IDE terminal) and run, from the repo root:
#        zsh data/scripts/controlled_runs.sh
#
# Takes about 15 minutes. Every report lands in data/proc/reports/ as usual; this script also keeps each
# run's console output in data/proc/reports/controlled_<stamp>/. Nothing is deleted or overwritten.
# The local model comes from .env (gemma3:4b on this Mac, D-055); the moondream run overrides it for the
# comparison with the Windows laptop.

set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
OUT=data/proc/reports/controlled_$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"

unload() { for m in gemma3:4b qwen2.5vl:3b moondream:1.8b; do ollama stop "$m" >/dev/null 2>&1; done; }

# D-057: the first run after a model switch included the cold model load. Load the run's model into memory (an
# Ollama generate request with no prompt only loads it) before the measured run, so every VLM run starts warm.
# Model and address come from the same config the run uses (.env, plus any VS_ override passed to run()).
warm() {
  local spec m url
  spec=$(env "$@" $PY -c "from config import Settings; s = Settings(); print(s.vlm_local_model, s.vlm_local_base_url)")
  m=${spec%% *}; url=${spec#* }
  echo "    warm-up: loading $m"
  curl -s -m 180 "$url/api/generate" -d "{\"model\": \"$m\", \"keep_alive\": \"15m\"}" >/dev/null \
    || echo "    warm-up failed: Ollama not reachable at $url (the run will include the cold load)"
}

run() {  # name, then the command; extra VAR=value words before the command become its environment
  local name=$1; shift
  unload
  echo "=== $name  $(date +%H:%M:%S)"
  if [[ "$*" == *"--slow vlm"* ]]; then  # VLM runs: same VS_ overrides as the run itself
    local envs=(); for w in "$@"; do [[ $w == VS_*=* ]] && envs+=("$w"); done
    warm "${envs[@]}"
  fi
  env "$@" > "$OUT/$name.log" 2>&1
  echo "    exit $?"
  grep -E "^condition|report:" "$OUT/$name.log" | sed 's/^/    /'
}

run perceive_cpu      $PY main.py perceive --device cpu
run perceive_mps      $PY main.py perceive --device mps
run live_stub_cpu     $PY main.py live --slow stub --device cpu
run live_stub_mps     $PY main.py live --slow stub --device mps
run live_gemma_cpu    $PY main.py live --slow vlm --device cpu
run live_gemma_mps    $PY main.py live --slow vlm --device mps
run live_moondream_cpu VS_VLM_LOCAL_MODEL=moondream:1.8b VS_VLM_LOCAL_JSON=false \
                      $PY main.py live --slow vlm --device cpu
run live_moondream_mps VS_VLM_LOCAL_MODEL=moondream:1.8b VS_VLM_LOCAL_JSON=false \
                      $PY main.py live --slow vlm --device mps
unload

echo
echo "Runs that were not controlled (should be none):"
grep -l "UNCONTROLLED" "$OUT"/*.log || echo "    none"
echo "Console output kept in $OUT"
