CC      := gcc
OPT     ?= -O2
CFLAGS  := -std=c11 -Wall -Wextra $(OPT)
LDLIBS  := -lm

# OpenMP: Apple clang has no OpenMP runtime, so use Homebrew libomp (brew install libomp)
OMP_PREFIX := $(shell brew --prefix libomp)
CFLAGS  += -Xclang -fopenmp -I$(OMP_PREFIX)/include
LDFLAGS += -L$(OMP_PREFIX)/lib
LDLIBS  += -lomp

# GPU (Metal): Objective-C host code with ARC. CC must be Apple clang (gcc on macOS is Apple clang).
# kernels.metal is compiled at run time (gpu_init), so it is not part of the build.
OBJCFLAGS  := -fobjc-arc -Wall -Wextra $(OPT)
FRAMEWORKS := -framework Metal -framework MetalPerformanceShaders -framework Foundation

BUILD     := build
TARGET    := $(BUILD)/matmul
SRCS      := main.c Matrix.c Utils.c Bench.c
OBJC_SRCS := gpu_matmul.m
OBJS      := $(SRCS:%.c=$(BUILD)/%.o) $(OBJC_SRCS:%.m=$(BUILD)/%.o)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS) $(FRAMEWORKS)

$(BUILD)/%.o: %.c Matrix.h Utils.h Bench.h gpu_matmul.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.m gpu_matmul.h | $(BUILD)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)
