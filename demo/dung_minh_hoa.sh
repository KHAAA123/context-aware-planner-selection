#!/usr/bin/env bash
# Dừng MỌI tiến trình của minh hoạ (chỉ những tiến trình có ROS_DOMAIN_ID=70 hoặc GAZEBO_MASTER_URI cổng 11370), trong container.
for p in $(ls /proc | grep -E '^[0-9]+$'); do
  [ "$p" = "$$" ] && continue
  if tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx -e "ROS_DOMAIN_ID=70" -e "GAZEBO_MASTER_URI=http://localhost:11370"; then
    echo "dừng $p $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-80)"; kill -9 $p 2>/dev/null
  fi
done
