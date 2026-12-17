#!/bin/bash
# Side-by-side code-prompt demo on 2S GNR (the Inkling-2-Small demo setup): same GGUF (UD-IQ1_M),
# same prompt, greedy, reasoning effort "none", every streamed text delta timestamped.
#   native     llama.cpp llama-server on all 256 cores (memory interleaved, --numa distribute)
#   native_ds  the same + llama.cpp's DSpark speculator (dspark Q8_0 drafter, 3 draft tokens)
#   ds41       DeepSeek-V4.1-Flash in C behind the same llama-server binary (LLAMA_REMOTE_BACKEND)
#   ds41_ds    the same + the engine's DSpark (draft and verify inside the engine, up to 3 drafts)
# Run on the node: srun --jobid=JOB --overlap -n1 work/demo/demo.sh   (STEPS=... subset)
set -uo pipefail
export TMPDIR=/tmp
# thinking off: llama-server maps reasoning_effort "none" to effort 75, enable_thinking false gives the chat-mode prompt
export CHAT_KWARGS=${CHAT_KWARGS:-{\"enable_thinking\": false}}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
D=$ROOT/work/demo
LL=${LL:-/data/nfs_home/egeorgan/kimi3_server/llama.cpp-dsv41/build-gnr/bin}
M=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF
MODEL=$M/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
DRAFT=$M/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
PY=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin/python3
PROMPT=${PROMPT:-$D/prompt_echo.txt}; NTOK=${NTOK:-512}; PORT=18091; CTX=8192
STEPS=${STEPS:-native native_ds ds41 ds41_ds}
JOB=${SLURM_JOB_ID:-x}
OUT=${OUT:-$D/stream-$JOB}; mkdir -p $OUT; cd $OUT
hostname; date; (cd $ROOT && git --no-pager log --oneline -1); (cd $LL/../.. && git --no-pager log --oneline -1)
S=$ROOT/work/snap-demo
mkdir -p $S && (cd $ROOT && git archive HEAD | tar -x -C $S) && make -C $S -j64 BUILD=build BIN=bin bin/ds41 2>&1 | grep -E " error" || true
EB=$S/bin/ds41
pkill -9 -f "bin/ds41 " 2>/dev/null; pkill -9 -f "build-gnr/bin/llama-server" 2>/dev/null; sleep 2
wait_health() { for i in $(seq 1 ${2:-1800}); do curl -s 127.0.0.1:$PORT/health | grep -q '"ok"' && return 0; kill -0 $1 2>/dev/null || return 1; sleep 1; done; return 1; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

native() {   # label extra-args...
    local lab=$1; shift
    echo "=== $lab: llama.cpp load"; date
    # --no-repack: the CPU repack buffers leave a DSV4 graph node without a backend (GGML_ASSERT)
    numactl --interleave=all $LL/llama-server -m $MODEL -t 256 --numa distribute --no-repack --host 127.0.0.1 --port $PORT \
        -c $CTX -np 1 --jinja --no-warmup --cache-ram 0 "$@" > server-$lab.log 2>&1 &
    local pid=$!
    if wait_health $pid 3000; then
        echo "$lab up"; date
        $PY $D/stream_client.py $PORT $PROMPT $lab.json $NTOK
        grep -iE "draft acceptance|accepted|n_draft" server-$lab.log | tail -3
    else
        echo "$lab server failed"; tail -20 server-$lab.log
    fi
    kill $pid; wait $pid 2>/dev/null; pkill -9 -f "build-gnr/bin/llama-server" 2>/dev/null; sleep 5
}

engine() {   # label engine-args...
    local lab=$1; shift
    echo "=== $lab engine load"; date
    SOCK=/tmp/ds41-demo-$JOB.sock
    rm -f $SOCK
    OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores $EB $MODEL --serve $SOCK --serve-ctx $CTX "$@" > engine-$lab.log 2>&1 &
    EPID=$!
    for i in $(seq 1 900); do [[ -S $SOCK ]] && break; kill -0 $EPID || { echo engine died; tail -30 engine-$lab.log; return; }; sleep 2; done
    grep -E "groups|load|serving|dspark" engine-$lab.log
    LLAMA_REMOTE_BACKEND=$SOCK $LL/llama-server -m $MODEL --host 127.0.0.1 --port $PORT -c $CTX -np 1 --jinja \
        --no-warmup --cache-ram 0 --ctx-checkpoints 0 -t 4 > server-$lab.log 2>&1 &
    SPID=$!
    if wait_health $SPID 600; then echo "$lab up"; date; $PY $D/stream_client.py $PORT $PROMPT $lab.json $NTOK
    else echo "$lab front end failed"; tail -30 server-$lab.log; fi
    kill $SPID; wait $SPID 2>/dev/null; sleep 2
    grep "client gone" engine-$lab.log | tail -1
    kill $EPID; wait $EPID 2>/dev/null; pkill -9 -f "bin/ds41 " 2>/dev/null; sleep 2
}

has native && native native
has native_ds && native native_ds -md $DRAFT --spec-type draft-dspark --spec-draft-n-max ${DSN:-3}
has ds41 && engine ds41
has ds41_ds && engine ds41_ds --dspark $DRAFT --dspark-n ${EDSN:-3}
echo "=== outputs identical?"
for a in native native_ds ds41 ds41_ds; do [[ -f $a.json ]] && $PY -c "import json,sys; e=json.load(open('$a.json'))['events']; open('$a.c','w').write(''.join(t for _,t in e))"; done
for p in "native native_ds" "native ds41" "native ds41_ds" "ds41 ds41_ds"; do set -- $p; [[ -f $1.c && -f $2.c ]] && { cmp -s $1.c $2.c && echo "$1 == $2" || echo "$1 != $2"; }; done
echo "=== generated code: compiles and echoes?"
for a in native native_ds ds41 ds41_ds; do
    [[ -f $a.c ]] || continue
    if ! gcc -Wall -o echo_$a $a.c 2> cc_$a.txt; then echo "$a: does not compile"; continue; fi
    ./echo_$a & P=$!; sleep 0.5
    r=$($PY -c "
import socket
s=socket.create_connection(('127.0.0.1',8080)); out=''
for msg in [b'hello', b'world '*1000]:
    s.sendall(msg); got=b''
    while len(got)<len(msg): got+=s.recv(65536)
    out+='ok ' if got==msg else 'BAD '
print(out)" 2>&1)
    echo "$a: compiles ($(grep -c warning cc_$a.txt || true) warnings), echo test: $r"; kill $P 2>/dev/null; wait $P 2>/dev/null; sleep 1
done
echo "=== render"
B="DeepSeek-V4.1-Flash-1214 (384-expert MoE + engram), 1-bit GGUF unsloth UD-IQ1_M, same file on both  |  2x Xeon 6980P, 256 threads each  |  greedy"
[[ -f native_ds.json && -f ds41_ds.json ]] && $PY $D/render_gif.py native_ds.json ds41_ds.json native_ds_vs_ds41_ds.gif \
    --left-title "llama.cpp + DSpark (3 draft tokens)" --right-title "DeepSeek-V4.1-Flash in C + DSpark (up to 3 draft tokens)" \
    --banner "$B" --idle-fps 1 2>&1 | tail -1
[[ -f native.json && -f ds41_ds.json ]] && $PY $D/render_gif.py native.json ds41_ds.json native_vs_ds41_ds.gif \
    --left-title "llama.cpp" --right-title "DeepSeek-V4.1-Flash in C + DSpark (up to 3 draft tokens)" \
    --banner "$B" --idle-fps 1 2>&1 | tail -1
ls -la *.gif 2>/dev/null
echo "=== done"; date
