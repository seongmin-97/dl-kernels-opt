CC      := gcc
OPT     ?= -O2
CFLAGS  := -std=c11 -Wall -Wextra $(OPT)
LDLIBS  := -lm

# OpenMP: Apple clang has no OpenMP runtime, so use Homebrew libomp (brew install libomp)
OMP_PREFIX := $(shell brew --prefix libomp)
CFLAGS  += -Xclang -fopenmp -I$(OMP_PREFIX)/include
LDFLAGS += -L$(OMP_PREFIX)/lib
LDLIBS  += -lomp

BUILD   := build
TARGET  := $(BUILD)/matmul
SRCS    := main.c Matrix.c Utils.c Bench.c
OBJS    := $(SRCS:%.c=$(BUILD)/%.o)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/%.o: %.c Matrix.h Utils.h Bench.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)
