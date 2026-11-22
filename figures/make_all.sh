#!/bin/bash
# 모든 그림을 figures/out에 다시 그린다 (matplotlib이 있는 base conda python 사용, GPU 불필요).
# research-loop 플러그인의 스타일 helper와 render guard(한 번에 한 그림, 60초 제한)를 쓴다.
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$(for c in "$HOME/anaconda3" "$HOME/miniconda3" /data3/myeongseopkim/miniconda3; do [ -x "$c/bin/python" ] && echo "$c/bin/python" && break; done)}
PL=${PL:-$(ls -d ~/.claude/plugins/cache/research-loop/research-loop/*/ 2>/dev/null | sort -V | tail -1)}
[ -n "$PL" ] || { echo "research-loop 플러그인(research_plot 스타일 helper)이 없음: PL=<플러그인 경로>로 지정"; exit 1; }
for f in fig1_decomposition fig2_parallelism_model fig3_measured fig5_seq_to_parallel fig6_depth; do
  $PY "$PL/scripts/render_guard.py" "figures/src/$f.py" "$PL/skills/research-plot" figures/out >/dev/null
  echo "ok $f"
done
