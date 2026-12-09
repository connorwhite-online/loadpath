#!/bin/bash
# every 5 s: the case's memory and the system's; stops the case only at critical pressure (4)
tree() { echo "$1"; for k in $(pgrep -P "$1"); do tree "$k"; done; }
while kill -0 "$1" 2>/dev/null; do
  pids=$(tree "$1" | tr '\n' ',' | sed 's/,$//')
  rss=$(ps -o rss= -p "$pids" 2>/dev/null | awk '{s+=$1}END{printf "%.2f", s*1024/1e9}')
  vm=$(vm_stat | awk '/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages speculative/{s=$3}/Pages purgeable/{p=$3}/occupied by compressor/{c=$5}/^Swapins/{si=$2}/^Swapouts/{so=$2}END{printf "availGB=%.2f compressorGB=%.2f swapins=%d swapouts=%d", (f+i+s+p)*16384/1e9, c*16384/1e9, si, so}')
  p=$(sysctl -n kern.memorystatus_vm_pressure_level)
  echo "$(date +%s) rssGB=$rss $vm swapUsed=$(sysctl -n vm.swapusage | awk '{print $6}') pressure=$p"
  if [ "$p" -ge 4 ]; then echo "$(date +%s) STOP: critical memory pressure" | tee "$2/abort"; kill $(tree "$1"); fi
  sleep 5
done
