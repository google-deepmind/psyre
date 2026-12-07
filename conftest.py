# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pytest collection hooks for optional `psyre.numpy` and `psyre.jax` suites.

Tests for optional array backends live inside the `psyre.numpy` and `psyre.jax`
subpackages, whose `__init__.py` modules intentionally raise an actionable
`ImportError` when NumPy or JAX is not installed. Skipping those test trees
during collection when their optional backend is absent lets `pytest` pass
cleanly on core-only (`pip install -e ".[test]"`) and NumPy-only
(`".[test,numpy]"`) installs without importing `numpy` or `jax`.
"""

from __future__ import annotations

import importlib.util
import pathlib


def _has_module(name: str) -> bool:
  """Returns True if top-level module `name` is importable without loading it."""
  try:
    return importlib.util.find_spec(name) is not None
  except (ImportError, ValueError):
    return False


def pytest_ignore_collect(
    collection_path: pathlib.Path, config
) -> bool | None:
  """Ignores optional NumPy/JAX test trees when their backend is absent."""
  try:
    rel_parts = (
        collection_path.resolve().relative_to(config.rootpath.resolve()).parts
    )
  except ValueError:
    return None

  if rel_parts[:3] == ('src', 'psyre', 'numpy') or rel_parts[:1] == ('numpy',):
    if not _has_module('numpy'):
      return True
  elif rel_parts[:3] == ('src', 'psyre', 'jax') or rel_parts[:1] == ('jax',):
    if not (_has_module('jax') and _has_module('numpy')):
      return True
  return None
