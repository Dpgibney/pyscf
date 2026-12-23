# Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_library(cvhf SHARED 
  fill_nr_s8.c nr_incore.c nr_incore_batch.c nr_direct.c nr_direct_batch.c
  optimizer.c nr_direct_dot.c
  time_rev.c r_direct_o1.c rkb_screen.c
  r_direct_dot.c rah_direct_dot.c rha_direct_dot.c
  hessian_screen.c nr_sgx_direct.c nr_sgx_many.c nr_sgx_hess.c nr_sr_vhf.c grad_jk_energy.c hess_jk_energy.c
  orbit_engine.c rij_engine.c)
add_dependencies(cvhf cgto np_helper)
if(NUMINT_KERNEL_FLAGS)
  set_source_files_properties(nr_sgx_direct.c rij_engine.c nr_sgx_hess.c
    PROPERTIES COMPILE_OPTIONS "${NUMINT_KERNEL_FLAGS}")
else()
  set_source_files_properties(nr_sgx_hess.c PROPERTIES COMPILE_OPTIONS "-O3")
endif()
# The register accumulators of the many-density SGX K need the loops over
# their fixed sizes unrolled (-O3); its kernels pick AVX2/FMA at run time.
set_source_files_properties(nr_sgx_many.c PROPERTIES COMPILE_OPTIONS "-O3")

set_target_properties(cvhf PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

target_link_libraries(cvhf cgto np_helper cint ${BLAS_LIBRARIES} ${OPENMP_C_PROPERTIES})
