# DeepSeek-V4.1-Flash inference engine (C, OpenMP, AVX-512).
#
#   make            bin/ds41 (native ISA of the build host: build on the node type you run on)
#   make test       kernel + tiny-model tests (no real weights)
#   make clean
#
# BUILD/BIN select output dirs, e.g. make BUILD=build-gnr BIN=bin-gnr on the GNR node.
CC      ?= gcc
BUILD   ?= build
BIN     ?= bin
ARCH    ?= -march=native
PYTHON  ?= /data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin/python3
# -ffp-contract=off: FMA only where the code asks for it, so the bit-exact gates hold
CFLAGS  ?= -O3 $(ARCH) -fopenmp -ffp-contract=off -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g
CPPFLAGS += -Isrc -Ithird_party
LDLIBS  += -fopenmp -lnuma -lm

SRC  := src/gq.c src/gguf.c src/team.c src/load.c src/forward.c src/dspark.c src/serve.c
OBJ  := $(SRC:src/%.c=$(BUILD)/%.o)

all: $(BIN)/ds41

$(BUILD)/%.o: src/%.c src/*.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/test_%.o: tests/test_%.c src/*.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BIN)/ds41: $(BUILD)/main.o $(OBJ) | $(BIN)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BIN)/test_gq: $(BUILD)/test_gq.o $(OBJ) | $(BIN)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD) $(BIN):
	mkdir -p $@

TINY := tests/fixtures/tiny_v512.gguf
DRAFT := tests/fixtures/tiny_draft.gguf
IDS  := 5,17,300,42,7,99,1,250,511,3,64,128,200,13,77,400,2,8,16,32,64,333
IDS_LONG := $(shell seq -s, 1 3 180)
RUN  = $(BIN)/ds41 $(TINY) --gen 1

$(TINY) $(DRAFT):
	mkdir -p tests/fixtures && $(PYTHON) tools/ds41_tiny.py $(TINY) --vocab 512 --draft $(DRAFT)

test: $(BIN)/test_gq $(BIN)/ds41 $(TINY) $(DRAFT)
	$(BIN)/test_gq
	$(PYTHON) tools/ds41_ref.py $(TINY) $(BUILD)/tiny_ref --ids $(IDS) --taps > /dev/null
	OMP_NUM_THREADS=1 DS_Q8=0 DS_PREFILL_T=1 $(RUN) --ids $(IDS) --all $(BUILD)/tiny_t1 --taps $(BUILD)/tiny_t1 > /dev/null
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -1
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_t1.taps.f32 $(BUILD)/tiny_ref.taps.f32 --vocab 256 --no-kl --tol-cos 0.99999 | tail -1
	OMP_NUM_THREADS=7 DS_Q8=0 DS_PREFILL_T=1 $(RUN) --ids $(IDS) --all $(BUILD)/tiny_t7 > /dev/null
	OMP_NUM_THREADS=7 DS_GROUPS=3 DS_Q8=0 DS_PREFILL_T=1 $(RUN) --ids $(IDS) --all $(BUILD)/tiny_g3 > /dev/null
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_t7.all.f32 && echo "thread-count invariance: bit-identical"
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_g3.all.f32 && echo "group-count invariance: bit-identical"
	for T in 3 8; do OMP_NUM_THREADS=7 DS_GROUPS=3 DS_Q8=0 DS_PREFILL_T=$$T $(RUN) --ids $(IDS) --all $(BUILD)/tiny_T$$T > /dev/null || exit 1; done
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_T3.all.f32 && cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_T8.all.f32 && echo "multi-token sweeps (T = 3, 8): bit-identical"
	OMP_NUM_THREADS=1 DS_PREFILL_T=1 $(RUN) --ids $(IDS) --all $(BUILD)/tiny_q8t1 > /dev/null
	OMP_NUM_THREADS=6 DS_GROUPS=3 DS_PREFILL_T=5 $(RUN) --ids $(IDS) --all $(BUILD)/tiny_q8g3 > /dev/null
	cmp $(BUILD)/tiny_q8t1.all.f32 $(BUILD)/tiny_q8g3.all.f32 && echo "int8 activations: thread/group/sweep invariance bit-identical"
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_q8g3.all.f32 $(BUILD)/tiny_ref.all.f32 --vocab 512 | tail -1
	$(PYTHON) tools/ds41_ref.py $(TINY) $(BUILD)/tiny_long_ref --ids $(IDS_LONG) > /dev/null
	OMP_NUM_THREADS=5 DS_GROUPS=2 DS_Q8=0 $(RUN) --ids $(IDS_LONG) --all $(BUILD)/tiny_long > /dev/null
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_long.all.f32 $(BUILD)/tiny_long_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -1
	for Q in 0 1; do OMP_NUM_THREADS=6 DS_GROUPS=2 DS_Q8=$$Q $(BIN)/ds41 $(TINY) --ids $(IDS) --gen 40 | grep "^greedy" > $(BUILD)/plain$$Q.txt; \
	  OMP_NUM_THREADS=6 DS_GROUPS=2 DS_Q8=$$Q $(BIN)/ds41 $(TINY) --ids $(IDS) --gen 40 --dspark $(DRAFT) --dspark-n 3 | grep "^greedy" > $(BUILD)/spec$$Q.txt; \
	  cmp $(BUILD)/plain$$Q.txt $(BUILD)/spec$$Q.txt || exit 1; done && echo "DSpark speculative decode (exact, int8): tokens identical to plain greedy"
	for D in "" "--dspark $(DRAFT)"; do S=/tmp/ds41_test_$$$$.sock; rm -f $$S; \
	  DS_SERVE_ONCE=1 OMP_NUM_THREADS=6 DS_GROUPS=2 $(BIN)/ds41 $(TINY) --serve $$S --serve-ctx 256 $$D > $(BUILD)/serve.log 2>&1 & \
	  while [ ! -S $$S ]; do :; done; $(PYTHON) tools/serve_check.py $$S --ids $(IDS) --gen 30 --back 25 | tail -1 || exit 1; wait; done
	@echo "make test: OK"

clean:
	rm -rf $(BUILD) $(BIN)

.PHONY: all test clean
