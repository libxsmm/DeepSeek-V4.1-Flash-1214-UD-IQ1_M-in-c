#!/bin/bash
# what llama-server renders and returns for the demo prompt (engine backend, short generation)
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
LL=${LL:-/data/nfs_home/egeorgan/kimi3_server/llama.cpp-dsv41/build-gnr/bin}
MODEL=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
SOCK=/tmp/ds41-diag.sock; PORT=18092; rm -f $SOCK
OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores $ROOT/work/snap-demo/bin/ds41 $MODEL --serve $SOCK --serve-ctx 4096 > /tmp/ds41-diag-engine.log 2>&1 &
E=$!
while [[ ! -S $SOCK ]]; do sleep 1; done
LLAMA_REMOTE_BACKEND=$SOCK $LL/llama-server -m $MODEL --host 127.0.0.1 --port $PORT -c 4096 -np 1 --jinja --no-warmup --cache-ram 0 --ctx-checkpoints 0 -t 4 > /tmp/ds41-diag-server.log 2>&1 &
S=$!
for i in $(seq 1 300); do curl -s 127.0.0.1:$PORT/health | grep -q '"ok"' && break; sleep 1; done
P=$(cat $ROOT/work/demo/prompt_echo.txt)
BODY=$(python3 -c "import json,os,sys; print(json.dumps({'messages':[{'role':'user','content':sys.argv[1]}],'max_tokens':40,'temperature':0,'chat_template_kwargs':json.loads(os.environ.get('KW') or '{\"reasoning_effort\": \"none\"}')}))" "$P")
echo "--- apply-template"; curl -s 127.0.0.1:$PORT/apply-template -d "$BODY"; echo
echo "--- completion"; curl -s 127.0.0.1:$PORT/v1/chat/completions -d "$BODY" | head -c 1500; echo
kill $S; wait $S 2>/dev/null; kill $E; wait $E 2>/dev/null
