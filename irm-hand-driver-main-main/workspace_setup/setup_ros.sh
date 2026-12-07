#!/usr/bin/env bash
# Source this file in a terminal using system Python for the ROS hardware nodes.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "请使用: source ~/inhand_ws/setup_ros.sh" >&2
  exit 1
fi
_inhand_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$_inhand_workspace/devel_isolated/setup.bash" ]]; then
  echo "工作空间尚未编译: $_inhand_workspace" >&2
  unset _inhand_workspace
  return 1
fi
source "$_inhand_workspace/devel_isolated/setup.bash"
# The Noetic Pinocchio package uses site-packages rather than ROS dist-packages.
case ":${PYTHONPATH:-}:" in
  *:/opt/ros/noetic/lib/python3.8/site-packages:*) ;;
  *) export PYTHONPATH="/opt/ros/noetic/lib/python3.8/site-packages${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
unset _inhand_workspace
