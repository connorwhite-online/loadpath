#!/bin/bash
# every 5 s: epoch, the run's RSS, free + reclaimable, compressor, swap used, pressure level, swapins/outs
while kill -0 "$1" 2>/dev/null; do
  py=$(ps -axo pid,command | awk '/MacOS\/Python .*profile_run3\.py/ && !/awk/ {print $1; exit}')
  rss=$(ps -o rss= -p "${py:-0}" 2>/dev/null | tr -d ' ')
  vm=$(vm_stat | awk '/page size/{ps=$8}/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages speculative/{s=$3}/Pages purgeable/{p=$3}/occupied by compressor/{c=$5}/^Swapins/{si=$2}/^Swapouts/{so=$2}END{printf "availGB=%.2f compressorGB=%.2f swapins=%d swapouts=%d", (f+i+s+p)*16384/1e9, c*16384/1e9, si, so}')
  echo "$(date +%s) rssGB=$(awk -v r="${rss:-0}" 'BEGIN{printf "%.2f", r*1024/1e9}') $vm swapUsed=$(sysctl -n vm.swapusage | awk '{print $6}') pressure=$(sysctl -n kern.memorystatus_vm_pressure_level)"
  p=$(sysctl -n kern.memorystatus_vm_pressure_level)
  if [ "$p" != "1" ] && [ -n "$py" ]; then echo "$(date +%s) PRESSURE level $p: stopping the run" | tee -a "$HOME/speed-base/drv-direct3.abort"; kill "$py"; fi
  sleep 5
done
