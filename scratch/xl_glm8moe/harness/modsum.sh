#!/bin/bash
# modsum.sh RUNDIR: slowest-rank median per module log (us/layer or us/launch), plus the mega line.
cd $1; for f in *.log; do [ $f = mega.log ] && continue
  v=$(grep -hoE "us/(layer|launch)[^|]*med [0-9.]+" $f | grep -oE "[0-9.]+$" | sort -n | tail -1)
  echo "${f%.log} $v"; done | sort -k1,1; grep -hE "^\[mega\].*us/" mega.log 2>/dev/null
