# C++ TensorRT plugin library of the nhwc plugins (see README.md). Outputs go to cache/cross/<target>/.
#   make                                   x86_64, this PC's CUDA and TensorRT
#   make cross SYSROOT=/path/to/jetson     aarch64 (Jetson): $(CROSS)g++, headers and libraries from the Jetson's root file system
#   make kernels [ARCH=87]                 compile check of every generated kernel with nvcc for sm_$(ARCH) (no host code)
# Each target builds two libraries from plugins.cpp:
#   libchannellast_plugins.so         for IPluginRegistry::loadLibrary (trtexec --dynamicPlugins)
#   libchannellast_plugins_static.so  registers its plugins when dlopen'ed (DeepStream nvinfer custom-lib-path, trtexec --staticPlugins)
HERE    := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT    := $(abspath $(HERE)/..)
OUT     ?= $(ROOT)/cache/cross
PYTHON  ?= $(ROOT)/.venv/bin/python
CUDA    ?= /usr/local/cuda
ARCH    ?= 87

CROSS   ?= aarch64-linux-gnu-
SYSROOT ?= /opt/jetson-sysroot
# CUDA of the Jetson: from the sysroot, or from the cuda-cross-aarch64 package ($(CUDA)/targets/aarch64-linux)
JCUDA   ?= $(SYSROOT)/usr/local/cuda
JLIB    := $(SYSROOT)/usr/lib/aarch64-linux-gnu

GEN     := $(OUT)/gen/kernels.h
SRC     := $(HERE)/plugins.cpp
CXXFLAGS = -std=c++17 -O2 -fPIC -shared -Wall -Wno-deprecated-declarations -fvisibility=hidden -I$(OUT)/gen
LIBS     = -lnvinfer -lnvrtc -lcuda
# getCreators / setLoggerFinder must stay visible
EXPORT   = -Wl,--version-script=$(HERE)/exports.map

.PHONY: all native cross kernels clean
all: native

$(GEN): $(wildcard $(ROOT)/channellast/*.py) $(HERE)/gen.py
	$(PYTHON) $(HERE)/gen.py $(OUT)/gen

native: $(OUT)/x86_64/libchannellast_plugins.so $(OUT)/x86_64/libchannellast_plugins_static.so
NFLAGS = -I$(CUDA)/include -DCUDA_INCLUDE='"$(CUDA)/include"' -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs
$(OUT)/x86_64/libchannellast_plugins.so: $(SRC) $(GEN) $(HERE)/exports.map
	mkdir -p $(@D)
	g++ $(CXXFLAGS) $(NFLAGS) $(EXPORT) $(SRC) -o $@ $(LIBS)
$(OUT)/x86_64/libchannellast_plugins_static.so: $(SRC) $(GEN) $(HERE)/exports.map
	mkdir -p $(@D)
	g++ $(CXXFLAGS) $(NFLAGS) -DSTATIC_REGISTER $(EXPORT) $(SRC) -o $@ $(LIBS)

cross: $(OUT)/aarch64/libchannellast_plugins.so $(OUT)/aarch64/libchannellast_plugins_static.so
XFLAGS = --sysroot=$(SYSROOT) -I$(SYSROOT)/usr/include/aarch64-linux-gnu -I$(JCUDA)/include -DCUDA_INCLUDE='"/usr/local/cuda/include"' \
         -L$(JLIB) -L$(JLIB)/nvidia -L$(JLIB)/tegra -L$(JCUDA)/lib64 -L$(JCUDA)/lib64/stubs -L$(JCUDA)/lib/stubs -L$(JCUDA)/lib \
         -Wl,-rpath-link,$(JLIB):$(JLIB)/nvidia:$(JLIB)/tegra:$(JCUDA)/lib64:$(JCUDA)/lib
$(OUT)/aarch64/libchannellast_plugins.so: $(SRC) $(GEN) $(HERE)/exports.map
	mkdir -p $(@D)
	$(CROSS)g++ $(CXXFLAGS) $(XFLAGS) $(EXPORT) $(SRC) -o $@ $(LIBS)
$(OUT)/aarch64/libchannellast_plugins_static.so: $(SRC) $(GEN) $(HERE)/exports.map
	mkdir -p $(@D)
	$(CROSS)g++ $(CXXFLAGS) $(XFLAGS) -DSTATIC_REGISTER $(EXPORT) $(SRC) -o $@ $(LIBS)

kernels: $(GEN)
	mkdir -p $(OUT)/sm_$(ARCH)
	for f in $(OUT)/gen/kernels/*.cu; do \
		$(CUDA)/bin/nvcc -std=c++17 -cubin -arch=sm_$(ARCH) -I$(CUDA)/include $$f -o $(OUT)/sm_$(ARCH)/$$(basename $$f .cu).cubin || exit 1; \
	done
	@echo "kernels compile for sm_$(ARCH): $(OUT)/sm_$(ARCH)"

clean:
	rm -rf $(OUT)/gen $(OUT)/x86_64 $(OUT)/aarch64 $(OUT)/sm_*
