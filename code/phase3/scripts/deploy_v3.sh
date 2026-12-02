#!/bin/bash
# Deploy the local code tree to sanjay.g:~/projects/rdmerge_v3 (run from the repo
# root). Carriage returns are stripped on the cluster, as in deploy_v2.sh.
set -euo pipefail
HOST=sanjay.g@CLUSTER-HOST
printf %s "$(git rev-parse HEAD)" > code/phase3/DEPLOYED_FROM
git diff --quiet HEAD -- code || printf ' (with uncommitted changes)' >> code/phase3/DEPLOYED_FROM
tar --exclude='__pycache__' --exclude='code/phase3/configs' -czf - code | ssh -o BatchMode=yes "$HOST" '
  cd ~/projects/rdmerge_v3 && tar xzf - && mkdir -p code/phase3/configs &&
  grep -rlI $'"'"'\r'"'"' code | xargs -r sed -i "s/\r$//" &&
  bash -n code/phase3/scripts/pbs_v3.sh && echo "deployed $(cut -c1-10 code/phase3/DEPLOYED_FROM), CR stripped, launcher syntax ok"'
rm -f code/phase3/DEPLOYED_FROM
