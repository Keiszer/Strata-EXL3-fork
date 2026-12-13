#!/bin/bash
set -eu
source ~/strata-exl3-env.sh
K=bench/results/2026-12-12-qwen38-pruned-rx9070/kl
D=$(mktemp -d "$PWD/build-hip/df8/ablation.XXXXXXXX")
echo "$D"
cp "$K/dense-study/gpu/score.py" "$D/"
export STRATA_EXL3_ENGINE="$D/dump" SPEC=0 MAX_NEW=1
cat > "$D/dump" <<'WRAPPER'
#!/bin/bash
exec ./build-hip/strata "$@" --dump-logits "$DUMP"
WRAPPER
chmod +x "$D/dump"
for arm in dense basic unpack;do
  mkdir "$D/$arm"
  for name in creative1 code1 math1 science1 prose1;do
    if [[ "$arm" == unpack && "$name" != creative1 ]]; then continue; fi
    export TOKENS=$(cat "$K/inputs/$name.ids") DUMP=$D/$arm/$name.target
    case "$arm" in
      dense) flags=(STRATA_EXL3_DENSE=exl3 STRATA_EXL3_DENSE_MV=1);;
      basic) flags=(FAST_DECODE=0);;
      unpack) flags=(STRATA_EXL3_K25_UNPACK=0);;
    esac
    env "${flags[@]}" flock -w 90 ~/strata-bench.lock bash examples/qwen38-pruned-pinned.sh >"$D/$arm/$name.log" 2>&1
    test "$(stat -c %s "$DUMP")" = 95354888
  done
done
python3 "$D/score.py" > "$D/results.csv"
