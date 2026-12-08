#!/bin/bash
# SPDX-License-Identifier: MIT
# Download the public test inputs into DIR (default: tests/data/inputs) and verify SHA-256.
#   RCSB PDB entries (wwPDB data, CC0 1.0) and PHROG_structures oligomers (public Pawsey bucket).
# If RCSB remediates an entry its checksum changes; the script then reports a mismatch.
set -euo pipefail
DIR=${1:-$(dirname "$0")/inputs}
mkdir -p "$DIR/phrog/pdb"
cd "$DIR"
get() { [ -f "$2" ] || curl -sSfL -o "$2" "$1"; }
get https://files.rcsb.org/download/1UBQ.pdb 1ubq.pdb
get https://files.rcsb.org/download/1D3Z.pdb 1D3Z.pdb
get https://files.rcsb.org/download/4V6X.cif 4v6x.cif
B=https://projects.pawsey.org.au/phrogstructures-public/oligomer_pdb
for p in phrog_011/phrog_01116 phrog_011/phrog_01194 phrog_100/phrog_10081 phrog_111/phrog_11184 \
         phrog_113/phrog_11343 phrog_113/phrog_11379 phrog_332/phrog_33291; do
  get "$B/$p.pdb.gz" "phrog/pdb/$(basename $p).pdb.gz"
done
sha256sum -c <<'SUMS'
d4a6812d8951cf6594e6a0763f089e35f5a80b62acb3c117b2c5565228a7b161  1ubq.pdb
21099cb88231455fdfab4095dddfadcc85cc4213e105cf5f9cfff2ca21993378  1D3Z.pdb
9a580dd7f709d06240cf412ba73add8f6d724808d3d71cd92dee5a1d100482e5  4v6x.cif
5b0d55d603fd6dd7ad415e8a017b041ad0e7378cee78393f98cee79f8a8e6676  phrog/pdb/phrog_01116.pdb.gz
8f72920e4c7d765105b89c0e7d1aad0282945d0944c8479f366322c3497c9ee5  phrog/pdb/phrog_01194.pdb.gz
714262223a0735747de99372ade28d10865005ce6b0a018379cb2ee55e6003cf  phrog/pdb/phrog_10081.pdb.gz
59f4760c49f128dc406efcfeef0e0a06ed2e2540ec89b5ab79d02ce0881f6ac6  phrog/pdb/phrog_11184.pdb.gz
d8bc35855ee42622b08d98057c133bb235c8ec8f444167478c9619bdfc68cc3c  phrog/pdb/phrog_11343.pdb.gz
4cc13b09e03d03650ff5f5f2c4fcbbdea4c886fd5bd98fb7201b8a2ec86f1f56  phrog/pdb/phrog_11379.pdb.gz
cbad86b5f6b4057145ae0415172619673afc7ed996a3d7e8f717b7d609022027  phrog/pdb/phrog_33291.pdb.gz
SUMS
echo "test data ready in $DIR"
