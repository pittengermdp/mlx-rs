# Included by mlx-c's project() call (CMAKE_PROJECT_mlx.data_INCLUDE). Adds mlx-sys's
# extras to the mlxc library once mlx-c's CMakeLists.txt has defined it, so they build
# with mlx-c's compiler, flags and MLX headers in source and prebuilt builds alike.
set(MLX_SYS_EXTRAS_SOURCE "${CMAKE_CURRENT_LIST_DIR}/src/extras/mlx_sys_extras.cpp")
cmake_language(DEFER CALL target_sources mlxc PRIVATE "${MLX_SYS_EXTRAS_SOURCE}")
