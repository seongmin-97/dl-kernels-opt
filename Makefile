CC      := gcc
OPT     ?= -O2
CFLAGS  := -std=c11 -Wall -Wextra $(OPT)
LDLIBS  := -lm

BUILD   := build
TARGET  := $(BUILD)/matmul
SRCS    := main.c Matrix.c Utils.c
OBJS    := $(SRCS:%.c=$(BUILD)/%.o)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/%.o: %.c Matrix.h Utils.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)
