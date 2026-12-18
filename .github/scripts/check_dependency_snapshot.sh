#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Ordinary project edits do not refresh the historical inventory. Compare all
# snapshot inputs with the base, including a policy moved from the checkout root.
base=${1:-HEAD}
policy=dependency-manifest/qualification.toml
previous=$policy
if ! git cat-file -e "$base:$policy" 2>/dev/null; then
    previous=uv.toml
fi
if git diff --quiet "$base" -- dependency-manifest/{pyproject.toml,uv.lock} &&
    git show "$base:$previous" | cmp -s - "$policy"; then
    echo "Python qualification snapshot unchanged."
    exit 0
fi

# A refresh must reproduce the complete manifest and lock, including hashes.
exec uv run --script .github/scripts/generate_dependency_manifest.py --check
