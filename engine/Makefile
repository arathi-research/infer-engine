OUT ?= build

.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

ifneq ($(filter all compdb,$(or $(MAKECMDGOALS),all)),)
$(foreach var,STRATA_SRC STRATA_BUILD CUDA_ROOT,$(if $($(var)),,$(error Set $(var) to build the native engine; see README.md)))
endif

out := $(abspath $(OUT))
makefile := $(lastword $(MAKEFILE_LIST))
units := main runtime model ple experts tokenizer
objects := $(addprefix $(out)/,$(addsuffix .o,$(units)))
binary := $(out)/infer-engine
map := $(binary).map
cpu_test := $(out)/test_generation

cuda_target := $(CUDA_ROOT)/targets/x86_64-linux
cuda_lib := $(CUDA_ROOT)/lib64
geometry := $(STRATA_BUILD)/strata_geometry
geometry_header := $(geometry)/strata/core/geometry_selected.hpp

# Match the pinned q4_lite strata_engine host compile commands (CUDA sm_86).
strata_cppflags := -DSTRATA_CUBLASLT_MXFP8=1 -DSTRATA_HAVE_DFLASH2=1 \
	-DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_Q6K_EXPERTS=1 \
	-DSTRATA_VERIFY_MAX_T=8 -DSTRATA_VERSION='"0.1.73"' \
	-I'$(geometry)' -I'$(STRATA_SRC)/engine/include' -isystem '$(cuda_target)/include'
common_cxxflags := -std=c++20 -Wall -Wextra
native_cxxflags := -O3 -DNDEBUG $(common_cxxflags)

# Scan only low-level archives, extracting the members the native executable uses.
strata_libs := $(addprefix $(STRATA_BUILD)/libstrata_, \
	engine.a prefill.a pf_own.a kernels.a core.a pf_fp4.a kernels_cpu.a quant.a)
cuda_shared := $(addprefix $(cuda_lib)/,libcudart.so libcublas.so libcublasLt.so)
cuda_static := $(addprefix $(cuda_lib)/,libculibos.a libcudadevrt.a)
cuda_driver := $(cuda_target)/lib/stubs/libcuda.so

compile = $(CXX) $(CPPFLAGS) $(strata_cppflags) $(CXXFLAGS) $(native_cxxflags) \
	-MMD -MP -MF '$(1:.o=.d)' -c '$(2)' -o '$(1)'

.PHONY: all test compdb check-geometry
all: $(binary) $(map)

$(binary) $(map) &: $(objects) $(strata_libs) $(cuda_shared) $(cuda_static) $(cuda_driver) $(makefile)
	$(CXX) $(CXXFLAGS) -O3 -DNDEBUG $(LDFLAGS) -o '$(binary)' -Wl,-Map,'$(map)' \
		-Wl,-rpath,'$(cuda_lib)' $(objects) \
		-Wl,--start-group $(strata_libs) -Wl,--end-group \
		$(cuda_shared) $(cuda_static) '$(cuda_driver)' \
		-l:libjson-c.so.5 -l:libpcre2-8.so.0 -ldl -lrt -pthread $(LDLIBS)

$(objects): $(out)/%.o: $(CURDIR)/%.cpp $(makefile) $(geometry_header) | $(out) check-geometry
	$(call compile,$@,$<)

check-geometry: $(geometry_header)
	@grep -q '/q4_lite\.hpp"$$' '$<' || { printf '%s\n' 'STRATA_BUILD must select q4_lite geometry' >&2; exit 1; }

$(out):
	mkdir -p '$@'

test: $(cpu_test)
	'$(cpu_test)'

$(cpu_test): $(CURDIR)/test_generation.cpp $(makefile) | $(out)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(common_cxxflags) -MMD -MP -MF '$@.d' \
		$(LDFLAGS) '$<' -o '$@' $(LDLIBS)

# Export the production compile recipe as argv arrays, without compiling.
compdb: | $(out)
	@python3 -c 'import json, sys; args = sys.argv[1:]; starts = [i for i, arg in enumerate(args) if arg == "--entry"] + [len(args)]; json.dump([{"directory": args[0], "file": args[a+1], "arguments": args[a+2:b]} for a, b in zip(starts, starts[1:])], sys.stdout, indent=2); print()' \
		'$(CURDIR)' $(foreach u,$(units),--entry '$(CURDIR)/$(u).cpp' $(call compile,$(out)/$(u).o,$(CURDIR)/$(u).cpp)) \
		> '$(out)/compile_commands.json'

-include $(objects:.o=.d) $(cpu_test).d
