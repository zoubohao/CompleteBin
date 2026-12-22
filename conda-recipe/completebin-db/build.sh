#!/usr/bin/env bash
# Install the database into $PREFIX/share/completebin-db and add an activation
# hook that exports CompleteBin_DB.
set -euo pipefail

DB_SRC="CompleteBin-DB-v1.2.3.6"

mkdir -p "${PREFIX}/share"
cp -a "${DB_SRC}" "${PREFIX}/share/completebin-db"

mkdir -p "${PREFIX}/etc/conda/activate.d" "${PREFIX}/etc/conda/deactivate.d"
cat > "${PREFIX}/etc/conda/activate.d/completebin-db.sh" <<'EOF'
# Set by the completebin-db conda package.
export CompleteBin_DB="${CONDA_PREFIX}/share/completebin-db"
EOF
cat > "${PREFIX}/etc/conda/deactivate.d/completebin-db.sh" <<'EOF'
# Unset by the completebin-db conda package.
unset CompleteBin_DB
EOF
