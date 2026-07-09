// Copyright 2024 NVIDIA CORPORATION & AFFILIATES
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include "include/fp8_adamw.h"
#include "include/fp8_adamw_expand.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_adamw_step", &FP8_AdamW, "Update the quantized optimizer states");
  m.def("fp8_adamw_expand_step", &FP8_AdamW_expand,
        "Update the quantized optimizer states, use polynomial expander");
}
