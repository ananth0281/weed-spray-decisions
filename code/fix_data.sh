#!/bin/bash
D="${1:-/home/g700901/ananth/weed/data}"
JOB="${2:-202714}"
cd "$D" || exit 1
echo "Free space:"; df -h . | tail -1
if unzip -l weed.zip | grep -q "Tiles\.zip"; then
  echo "Using the original Tiles.zip stored inside weed.zip ..."
  unzip -q -o -j weed.zip "*Tiles.zip" -d weed </dev/null && unzip -q -o weed/Tiles.zip -d weed </dev/null
else
  echo "No Tiles.zip inside weed.zip. Unpacking weed.zip again ..."
  unzip -q -o weed.zip </dev/null
fi
code=$?
echo "Unpack result code: $code (0 means no errors)"
ok=1; [ $code -eq 0 ] || ok=0
R=$(find . -type d -path "*RedEdge/000/mask" | sort | head -1); R=${R%/000/mask}
echo "Tiles folder: $D/${R#./}"
for x in 000:221 001:176 002:252 004:117; do
  m=${x%%:*}; want=${x##*:}; good=1
  for p in "mask/*.png" "tile/R/*.png" "tile/G/*.png" "tile/B/*.png" "tile/RE/*.png" "tile/NIR/*.png" "groundtruth/*_iMap.png"; do
    n=$(ls $R/$m/$p 2>/dev/null | wc -l)
    [ "$n" -eq "$want" ] || { echo "PROBLEM: $m/$p has $n, expected $want"; good=0; ok=0; }
  done
  [ $good -eq 1 ] && echo "map $m: OK ($want tiles)"
done
if [ $ok -eq 1 ]; then
  echo "ALL TILES OK"
  scontrol release "$JOB" && echo "Job $JOB released"
  squeue -u "$USER"
else
  echo "NOT READY. Job $JOB stays on hold. Send this output to Claude."
fi
