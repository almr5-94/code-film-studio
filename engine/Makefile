CUDA ?= /usr/local/cuda
OPTIX = ../third_party/optix-dev/include
OUT = ../build
all: $(OUT) $(OUT)/libcodefilm.so $(OUT)/device.optixir
$(OUT):
	mkdir -p $@
$(OUT)/device.optixir: src/device.cu src/surfaces.h src/device_math.h src/shared.h
	$(CUDA)/bin/nvcc -Wno-deprecated-gpu-targets -optix-ir -O3 --use_fast_math -std=c++17 -I$(OPTIX) -Isrc $< -o $@
$(OUT)/libcodefilm.so: src/host.cpp src/shared.h
	$(CUDA)/bin/nvcc -Wno-deprecated-gpu-targets -O2 -std=c++17 -shared -Xcompiler "-fPIC -fopenmp" -I$(OPTIX) -Isrc $< -o $@ -lcuda -ldl -lgomp
