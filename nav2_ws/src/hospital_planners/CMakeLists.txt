cmake_minimum_required(VERSION 3.8)
project(hospital_planners)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

set(deps rclcpp rclcpp_lifecycle nav2_core nav2_costmap_2d nav2_util nav_msgs geometry_msgs tf2 tf2_ros pluginlib)
find_package(ament_cmake REQUIRED)
foreach(dep ${deps})
  find_package(${dep} REQUIRED)
endforeach()

add_library(${PROJECT_NAME} SHARED
  src/grid.cpp src/planner_base.cpp src/voronoi_planner.cpp src/fm2_planner.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
ament_target_dependencies(${PROJECT_NAME} ${deps})
pluginlib_export_plugin_description_file(nav2_core planners.xml)

install(TARGETS ${PROJECT_NAME} ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/)
install(FILES planners.xml DESTINATION share/${PROJECT_NAME})

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(${deps})
ament_package()
