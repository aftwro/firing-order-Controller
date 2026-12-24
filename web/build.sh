#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
em++ -O2 -std=c++17 \
  -sMODULARIZE=1 -sEXPORT_NAME=createFiringOrder -sENVIRONMENT=web \
  -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=0 \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,UTF8ToString,HEAPF32,HEAPU8 \
  -o web/firing-order.js firing-order.cpp
