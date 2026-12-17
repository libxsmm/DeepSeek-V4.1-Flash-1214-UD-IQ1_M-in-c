#!/bin/bash
#SBATCH -J dsv41-llama-build
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH -c 64
#SBATCH -t 01:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# CPU build of ggml-org/llama.cpp master (deepseek41 arch + DSpark, with the remote-backend patch)
# on the GNR node, plus tools/llref/dsv41_logits. Native ISA (AVX-512, VNNI, BF16, AMX).
set -euo pipefail
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
SRC=${SRC:-/data/nfs_home/egeorgan/kimi3_server/llama.cpp-dsv41}
B=${B:-build-gnr}
cd "$SRC"
git log --oneline -2
cmake -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build "$B" -j 64 --target llama llama-server llama-cli llama-bench llama-perplexity llama-tokenize
g++ -O2 -std=c++17 -I include -I ggml/include "$ROOT/tools/llref/dsv41_logits.cpp" -o "$B/bin/dsv41_logits" \
    -L "$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SRC/$B/bin"
ls -la "$B/bin" | head -40
