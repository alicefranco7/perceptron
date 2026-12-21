CC = gcc
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -fPIC
PYTHON = python3
.PHONY: test data motifs train research bench figures all verify clean
test: build/mlp.so
	$(PYTHON) -m unittest discover -s tests -v
build/mlp.so: src/mlp.c Makefile
	mkdir -p build
	$(CC) $(CFLAGS) -shared $< -o $@ -lm
data:
	$(PYTHON) -m src.data
motifs:
	$(PYTHON) -m src.motifs
	$(PYTHON) -m src.toy > experiments/toy.json
train: build/mlp.so data
	$(PYTHON) -m src.mnist train
research: build/mlp.so data
	$(PYTHON) -m src.mnist research
bench: build/mlp.so data
	$(PYTHON) -m src.mnist bench
figures:
	$(PYTHON) -m src.figures
verify: test
	$(PYTHON) -m src.verify
clean:
	rm -rf build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
all:
	$(MAKE) test
	$(MAKE) motifs
	$(MAKE) train
	$(MAKE) research
	$(MAKE) bench
	$(MAKE) figures
	$(PYTHON) -m src.verify --record
	$(MAKE) verify
