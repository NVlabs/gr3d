# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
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
#
# SPDX-License-Identifier: Apache-2.0

"""Add the vendored 3rd_party/ tree to sys.path so `import cubercnn` works.

Import this module before any `from cubercnn...` import. Importing it has the
single side effect of prepending <repo>/3rd_party to sys.path (idempotent).
"""

import os
import sys

_THIRD_PARTY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "3rd_party")
)

if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)
