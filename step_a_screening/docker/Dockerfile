# Bước A (và sau này Bước B): Ubuntu 22.04 + ROS 2 Humble + Nav2 + Gazebo Classic 11.
#   docker build -t hospital_nav:humble --build-arg UID=$(id -u) --build-arg GID=$(id -g) docker/
FROM osrf/ros:humble-desktop

ARG USERNAME=kha
ARG UID=1000
ARG GID=1000
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-slam-toolbox \
      ros-humble-gazebo-ros-pkgs ros-humble-turtlebot3-gazebo ros-humble-teleop-twist-keyboard \
      python3-pip python3-numpy python3-scipy python3-pil python3-yaml python3-pandas \
      python3-matplotlib python3-networkx python3-skimage python3-tk \
      git sudo \
 && rm -rf /var/lib/apt/lists/*
# FM2 (scripts/fm2_planner.py). Bản mới không có wheel cho Python 3.10; dựng bản này với numpy hệ thống.
RUN pip3 install --no-build-isolation 'scikit-fmm==2023.4.2'

RUN (getent group ${GID} || groupadd -g ${GID} ${USERNAME}) \
 && (id -u ${UID} >/dev/null 2>&1 && userdel -r $(id -nu ${UID}) || true) \
 && useradd -m -u ${UID} -g ${GID} -s /bin/bash ${USERNAME} \
 && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME}

USER ${USERNAME}
# Domain riêng để không lẫn topic với dự án robot_remote (domain 42).
ENV ROS_DOMAIN_ID=43 \
    TURTLEBOT3_MODEL=waffle
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
WORKDIR /home/${USERNAME}/hospital_delivery_robot/step_a_screening
CMD ["bash"]
