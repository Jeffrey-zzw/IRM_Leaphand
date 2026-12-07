#!/usr/bin/env bash
# Source this file for the RL and task nodes.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "请使用: source ~/inhand_ws/setup_rlgpu.sh" >&2
  exit 1
fi
_inhand_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/irm/miniconda3/etc/profile.d/conda.sh
conda activate rlgpu || { unset _inhand_workspace; return 1; }
source "$_inhand_workspace/setup_ros.sh"
_inhand_status=$?
unset _inhand_workspace
if [[ $_inhand_status -ne 0 ]]; then
  unset _inhand_status
  return 1
fi
unset _inhand_status
