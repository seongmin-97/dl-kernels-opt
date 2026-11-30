CC      := gcc
OPT     ?= -O2
CFLAGS  := -std=c11 -Wall -Wextra $(OPT)
LDLIBS  := -lm

# Source folders: kernels/ (written by hand), bench/ (experiment driver), utils/ (shared helpers)
SRC_DIRS := kernels/cpu kernels/gpu bench utils
INCLUDES := $(SRC_DIRS:%=-I%)
CFLAGS   += $(INCLUDES)
vpath %.c $(SRC_DIRS)
vpath %.m $(SRC_DIRS)

# OpenMP: Apple clang has no OpenMP runtime, so use Homebrew libomp (brew install libomp)
OMP_PREFIX := $(shell brew --prefix libomp)
CFLAGS  += -Xclang -fopenmp -I$(OMP_PREFIX)/include
LDFLAGS += -L$(OMP_PREFIX)/lib
LDLIBS  += -lomp

# GPU (Metal): Objective-C host code with ARC. CC must be Apple clang (gcc on macOS is Apple clang).
# kernels/gpu/kernels.metal is compiled at run time (gpu_init), so it is not part of the build.
OBJCFLAGS  := -fobjc-arc -Wall -Wextra $(OPT) $(INCLUDES)
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

BUILD     := build
TARGET    := $(BUILD)/matmul
SRCS      := main.c Bench.c Matrix.c Utils.c
OBJC_SRCS := gpu_matmul.m
OBJS      := $(SRCS:%.c=$(BUILD)/%.o) $(OBJC_SRCS:%.m=$(BUILD)/%.o)
HEADERS   := $(wildcard $(SRC_DIRS:%=%/*.h))

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS) $(FRAMEWORKS)

$(BUILD)/%.o: %.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.m $(HEADERS) | $(BUILD)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)
