#!/bin/bash
# Submit AVP evaluation pods for one benchmark (eval.yaml; eval-egomem.yaml for BENCH=egomem),
# after refreshing the scripts ConfigMap.
#
#   PhD/avp/k8s/submit.sh BENCH [PODS] [NAME=VALUE ...]
#
# Creates PODS Jobs (one GPU each) with POD_INDEX 0..PODS-1; NAME=VALUE overrides any env value
# in the manifest, e.g. LIMIT=20 RUN_NAME=smoke-videomme AVP_DEBUG=true. Pods of one run share
# RUN_NAME, so keep BENCH, PODS, WORKERS and LIMIT the same when resubmitting a run.
# To resubmit only one failed pod: submit.sh BENCH PODS ONLY_POD=<index> ...
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH=${1:?usage: submit.sh BENCH [PODS] [NAME=VALUE ...]}
PODS=${2:-1}
shift $(( $# >= 2 ? 2 : 1 ))
MANIFEST=$HERE/eval.yaml
[ "$BENCH" != egomem ] || MANIFEST=$HERE/eval-egomem.yaml

kubectl create configmap s2992811-avp-scripts --from-file="$HERE/scripts" --dry-run=client -o yaml \
  | kubectl replace -f - >/dev/null
echo "configmap s2992811-avp-scripts refreshed from $HERE/scripts"

set_env() { sed -E "/- name: $1( |\$)/{n;s|value: .*|value: \"$2\"|}"; }
only=""
overrides=()
for kv in "$@"; do
  case "$kv" in
    ONLY_POD=*) only=${kv#ONLY_POD=} ;;
    *=*) overrides+=("$kv") ;;
    *) echo "not NAME=VALUE: $kv" >&2; exit 1 ;;
  esac
done
for ((p = 0; p < PODS; p++)); do
  [ -z "$only" ] || [ "$only" = "$p" ] || continue
  y=$(set_env BENCH "$BENCH" < "$MANIFEST" | set_env PODS "$PODS" | set_env POD_INDEX "$p")
  for kv in "${overrides[@]+"${overrides[@]}"}"; do
    k=${kv%%=*}
    grep -qE -- "- name: $k( |\$)" <<<"$y" || { echo "no env $k in $(basename "$MANIFEST")" >&2; exit 1; }
    y=$(set_env "$k" "${kv#*=}" <<<"$y")
  done
  kubectl create -f - -o name <<<"$y"
done
