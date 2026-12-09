#!/usr/bin/env bash
# Download original SPICE 2.0.1 HDF5 from Zenodo record 10975225 (parallel ranges via aria2c, resumable) and verify md5.
set -eo pipefail
DIR=data/raw/spice_orig
NAME=SPICE-2.0.1.hdf5
URL="https://zenodo.org/records/10975225/files/SPICE-2.0.1.hdf5?download=1"
MD5=bfba2224b6540e1390a579569b475510
pixi run aria2c -x 8 -s 8 -k 64M --continue=true --max-tries=20 --retry-wait=30 \
  --summary-interval=60 --console-log-level=warn -d "$DIR" -o "$NAME" "$URL"
got=$(md5 -q "$DIR/$NAME")
[ "$got" = "$MD5" ] && echo "md5 OK $got" || { echo "md5 MISMATCH $got != $MD5"; exit 1; }
