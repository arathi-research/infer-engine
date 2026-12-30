OUT ?= build

.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

ifneq ($(filter all canary diagnostics compdb,$(or $(MAKECMDGOALS),all)),)
$(foreach var,STRATA_SRC STRATA_BUILD CUDA_ROOT,$(if $($(var)),,$(error Set $(var) to build the native engine; see README.md)))
endif

out := $(abspath $(OUT))
makefile := $(lastword $(MAKEFILE_LIST))
common_units := model ple experts tokenizer boundary
runtime_units := runtime prefill study placement session_image
units := main $(runtime_units) session_request $(common_units)
canary_units := canary canary_protocol
diagnostic_units := reference head head_capture
objects = $(addprefix $(out)/,$(addsuffix .o,$(1)))
binary := $(out)/infer-engine
canary := $(out)/infer-canary
diagnostic := $(out)/infer-diagnostic
reference := $(out)/infer-reference
snapshot_object := $(out)/gdn_snapshot.o
regular_objects := $(call objects,$(units)) $(snapshot_object)
canary_objects := $(call objects,$(canary_units) $(runtime_units) $(filter-out tokenizer,$(common_units))) $(snapshot_object)
observed_objects := $(call objects,$(common_units) head head_capture)
diagnostic_objects := $(call objects,main-diagnostic $(runtime_units)) $(observed_objects) $(snapshot_object)
reference_objects := $(call objects,main-reference reference) $(observed_objects)
main_variants := $(call objects,main-diagnostic main-reference)
cpu_tests := test_generation test_canary test_reference test_routes test_boundary test_boundary_bridge test_study test_placement \
	test_session_driver test_image_layout test_prefix_store test_session_tape test_session_request test_first_profile \
	test_session_probe
cpu_binaries := $(addprefix $(out)/,$(cpu_tests))
cpu_objects := $(addprefix $(out)/cpu/,$(addsuffix .o,$(cpu_tests) boundary canary_protocol test_head head session_request))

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

variant_flags = $(if $(filter $(main_variants),$(1)),-DINFER_DIAGNOSTIC) \
	$(if $(filter $(out)/main-reference.o,$(1)),-DINFER_REFERENCE)
compile = $(CXX) $(CPPFLAGS) $(strata_cppflags) $(call variant_flags,$(1)) $(CXXFLAGS) $(native_cxxflags) \
	-MMD -MP -MF '$(1:.o=.d)' -c '$(2)' -o '$(1)'
# Ship SM86 machine code without a JIT fallback. Keep nvcc's process-specific
# temporary filename out of the object so independent worker builds match.
snapshot_compile = '$(CUDA_ROOT)/bin/nvcc' -ccbin '$(CXX)' $(NVCCFLAGS) -std=c++17 -O3 --objdir-as-tempdir \
	--generate-code=arch=compute_86,code=sm_86 -MMD -MP -MF '$(snapshot_object:.o=.d)' \
	-c '$(CURDIR)/gdn_snapshot.cu' -o '$(snapshot_object)'

.PHONY: all canary diagnostics test test-canary test-head compdb check-geometry
all: $(binary) $(binary).map
canary: $(canary) $(canary).map
diagnostics: $(diagnostic) $(diagnostic).map $(reference) $(reference).map

link_deps := $(strata_libs) $(cuda_shared) $(cuda_static) $(cuda_driver) $(makefile)
link = $(CXX) $(CXXFLAGS) -O3 -DNDEBUG $(LDFLAGS) -o '$(1)' -Wl,-Map,'$(1).map' \
	-Wl,-rpath,'$(cuda_lib)' $(2) \
	-Wl,--start-group $(strata_libs) -Wl,--end-group \
	$(cuda_shared) $(cuda_static) '$(cuda_driver)' \
	-l:libjson-c.so.5 -l:libpcre2-8.so.0 -ldl -lrt -pthread $(3) $(LDLIBS)

$(binary) $(binary).map &: $(regular_objects) $(link_deps)
	$(call link,$(binary),$(regular_objects))

$(canary) $(canary).map &: $(canary_objects) $(link_deps)
	$(call link,$(canary),$(canary_objects))

$(diagnostic) $(diagnostic).map &: $(diagnostic_objects) $(link_deps)
	$(call link,$(diagnostic),$(diagnostic_objects),-lcrypto)

$(reference) $(reference).map &: $(reference_objects) $(link_deps)
	$(call link,$(reference),$(reference_objects),-lcrypto)

$(main_variants): $(CURDIR)/main.cpp $(makefile) $(geometry_header) | $(out) check-geometry
	$(call compile,$@,$<)

$(call objects,$(units) $(canary_units) $(diagnostic_units)): $(out)/%.o: $(CURDIR)/%.cpp $(makefile) $(geometry_header) | $(out) check-geometry
	$(call compile,$@,$<)

$(snapshot_object): $(CURDIR)/gdn_snapshot.cu $(CURDIR)/gdn_snapshot.hpp $(makefile) | $(out)
	$(snapshot_compile)

check-geometry: $(geometry_header)
	@grep -q '/q4_lite\.hpp"$$' '$<' || { printf '%s\n' 'STRATA_BUILD must select q4_lite geometry' >&2; exit 1; }

$(out) $(out)/cpu:
	mkdir -p '$@'

test: $(cpu_binaries)
	'$(out)/test_generation'
	'$(out)/test_canary'
	'$(out)/test_reference'
	'$(out)/test_routes'
	'$(out)/test_boundary'
	'$(out)/test_study'
	'$(out)/test_placement'
	'$(out)/test_first_profile'
	'$(out)/test_session_driver'
	'$(out)/test_session_probe'
	'$(out)/test_image_layout'
	'$(out)/test_prefix_store'
	'$(out)/test_session_tape'
	'$(out)/test_session_request'
	python3 -B '$(CURDIR)/../research/qwen4/test_native_bridge.py' '$(out)/test_boundary_bridge'

test-head: $(out)/test_head
	'$(out)/test_head'

test-canary: $(out)/test_canary
	'$(out)/test_canary'

$(out)/test_canary: $(out)/cpu/canary_protocol.o
$(out)/test_session_request: $(out)/cpu/session_request.o

$(out)/test_head: $(out)/cpu/test_head.o $(out)/cpu/head.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ -o '$@' -lcrypto $(LDLIBS)

$(cpu_binaries): $(out)/%: $(out)/cpu/%.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ -o '$@' $(LDLIBS)

$(out)/test_boundary $(out)/test_boundary_bridge: $(out)/cpu/boundary.o

$(cpu_objects): $(out)/cpu/%.o: $(CURDIR)/%.cpp $(makefile) | $(out)/cpu
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(common_cxxflags) -MMD -MP -MF '$(@:.o=.d)' \
		-c '$<' -o '$@'

# Export the production compile recipe as argv arrays, without compiling.
db_units := $(units) $(if $(filter canary,$(MAKECMDGOALS)),$(canary_units)) $(if $(filter diagnostics,$(MAKECMDGOALS)),$(diagnostic_units))
db_variants := $(if $(filter diagnostics,$(MAKECMDGOALS)),$(main_variants))
compdb: | $(out)
	@python3 -c 'import json, sys; args = sys.argv[1:]; starts = [i for i, arg in enumerate(args) if arg == "--entry"] + [len(args)]; json.dump([{"directory": args[0], "file": args[a+1], "arguments": args[a+2:b]} for a, b in zip(starts, starts[1:])], sys.stdout, indent=2); print()' \
		'$(CURDIR)' $(foreach u,$(db_units),--entry '$(CURDIR)/$(u).cpp' $(call compile,$(out)/$(u).o,$(CURDIR)/$(u).cpp)) \
		$(foreach obj,$(db_variants),--entry '$(CURDIR)/main.cpp' $(call compile,$(obj),$(CURDIR)/main.cpp)) \
		--entry '$(CURDIR)/gdn_snapshot.cu' $(snapshot_compile) \
		> '$(out)/compile_commands.json'

native_objects := $(sort $(regular_objects) $(canary_objects) $(diagnostic_objects) $(reference_objects))
-include $(native_objects:.o=.d) $(cpu_objects:.o=.d)
