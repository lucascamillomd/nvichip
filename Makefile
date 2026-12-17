# Local overrides can set CUDA_HOME, CUDA_ARCH or optional library prefixes.
-include config.local.mk

BUILD_DIR ?= build
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
CUDA_HOME ?= $(or $(patsubst %/bin/nvcc,%,$(realpath $(shell command -v nvcc 2>/dev/null))),/usr/local/cuda)
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?= native
ifeq ($(CUDA_ARCH),native)
GENCODE := -arch=native
else
GENCODE := -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
endif

CXXFLAGS += -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -Iinclude
NVCCFLAGS += -O3 -std=c++20 $(GENCODE) --use_fast_math -Iinclude -I$(CUDA_HOME)/include/cccl \
             -Xcompiler "-O3 -march=native -fopenmp -Wall -Wno-unused-parameter"
LDFLAGS += -L$(CUDA_HOME)/lib64 -lcudart -lz -lcrypto -Xcompiler -fopenmp -lpthread
DEPFLAGS = -MMD -MP -MF $@.d -MT $@

# WSL may put the PTX compiler in the Windows driver directory.
WSL_NVDIR := $(dir $(firstword $(wildcard /usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1)))
ifneq ($(WSL_NVDIR),)
LDFLAGS += -Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker $(WSL_NVDIR)
endif

# Some distributions ship htslib.pc without a prefix variable. Use the
# advertised flags unless the caller specified an installation directory.
# Passing an empty prefix explicitly disables that dependency.
ifeq ($(origin LIBDEFLATE_PREFIX),undefined)
DEFLATE_FLAGS := $(shell pkg-config --cflags libdeflate 2>/dev/null)
DEFLATE_LIBS := $(shell pkg-config --libs libdeflate 2>/dev/null)
else ifneq ($(LIBDEFLATE_PREFIX),)
DEFLATE_FLAGS := -I$(LIBDEFLATE_PREFIX)/include
DEFLATE_LIBS := -L$(LIBDEFLATE_PREFIX)/lib -ldeflate -Xlinker -rpath -Xlinker $(LIBDEFLATE_PREFIX)/lib
endif
ifneq ($(DEFLATE_LIBS),)
CXXFLAGS += -DNVICHIP_LIBDEFLATE $(DEFLATE_FLAGS)
LDFLAGS += $(DEFLATE_LIBS)
endif
ifeq ($(origin HTS_PREFIX),undefined)
HTS_FLAGS := $(shell pkg-config --cflags htslib 2>/dev/null)
HTS_LIBS := $(shell pkg-config --libs htslib 2>/dev/null)
else ifneq ($(HTS_PREFIX),)
HTS_FLAGS := -I$(HTS_PREFIX)/include
HTS_LIBS := -L$(HTS_PREFIX)/lib -lhts -Xlinker -rpath -Xlinker $(HTS_PREFIX)/lib
endif
ifneq ($(HTS_LIBS),)
CXXFLAGS += -DNVICHIP_HTS $(HTS_FLAGS)
LDFLAGS += $(HTS_LIBS)
endif

BIN := $(BUILD_DIR)/nvichip
LIB_SRCS := aligner_gpu.cu bt2_index.cu dedup_filter_gpu.cu dup_bloom_gpu.cu spp_gpu.cu macs3_gpu.cu \
            cli.cpp alignment_input.cpp refine_peaks.cpp output_paths.cpp selection.cpp sam_writer.cpp sam_trace.cpp \
            fastq_reader.cpp fastp.cpp native_trim.cpp mask_overlap.cu io_outputs.cpp
LIB_OBJS := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(LIB_SRCS)))
TEST_BINS := $(addprefix $(BUILD_DIR)/,test_fastq test_selection test_unit peak_regression)
TEST_OBJS := $(addprefix $(BUILD_DIR)/,test_fastq.cpp.o test_selection.cpp.o test_unit.cu.o peak_regression.cu.o)
OBJS := $(LIB_OBJS) $(BUILD_DIR)/main.cpp.o $(TEST_OBJS)

.PHONY: all install clean test test-host

all: $(BIN)

install: $(BIN)
	install -Dm755 "$<" "$(DESTDIR)$(BINDIR)/nvichip"

$(BUILD_DIR):
	mkdir -p "$@"

$(OBJS): Makefile $(wildcard config.local.mk)
$(BUILD_DIR)/main.cpp.o: CXXFLAGS += -I$(CUDA_HOME)/include
$(BUILD_DIR)/test_fastq.cpp.o: CXXFLAGS += -Isrc

vpath %.cpp src tests
vpath %.cu src tests
$(BUILD_DIR)/%.cu.o: %.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.cpp.o: %.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BIN): $(LIB_OBJS) $(BUILD_DIR)/main.cpp.o
$(BUILD_DIR)/test_unit: $(LIB_OBJS) $(BUILD_DIR)/test_unit.cu.o
$(BUILD_DIR)/peak_regression: $(BUILD_DIR)/peak_regression.cu.o $(BUILD_DIR)/macs3_gpu.cu.o
$(BIN) $(BUILD_DIR)/test_unit $(BUILD_DIR)/peak_regression:
	$(NVCC) $(GENCODE) -o $@ $^ $(LDFLAGS)

$(BUILD_DIR)/test_fastq: $(BUILD_DIR)/test_fastq.cpp.o $(BUILD_DIR)/fastq_reader.cpp.o $(BUILD_DIR)/fastp.cpp.o $(BUILD_DIR)/native_trim.cpp.o
	$(CXX) $(CXXFLAGS) $^ -lz -lpthread $(DEFLATE_LIBS) -o $@

$(BUILD_DIR)/test_selection: $(BUILD_DIR)/test_selection.cpp.o $(BUILD_DIR)/selection.cpp.o
	$(CXX) $(CXXFLAGS) $^ -lcrypto -o $@

test-host: $(BUILD_DIR)/test_fastq $(BUILD_DIR)/test_selection
	$(BUILD_DIR)/test_fastq
	OMP_THREAD_LIMIT=2 $(BUILD_DIR)/test_fastq
	$(BUILD_DIR)/test_selection

test: test-host $(BIN) $(TEST_BINS)
	$(BUILD_DIR)/test_unit
	$(BUILD_DIR)/peak_regression
	python3 tests/test_cli.py $(BIN) $(if $(HTS_LIBS),--htslib)

clean:
	$(RM) $(BIN) $(TEST_BINS) $(OBJS) $(OBJS:=.d)

-include $(OBJS:=.d)
