// See mlx_sys_extras.h. Uses MLX's inline array accessors, plus
// array::is_available() and allocator::allocator(), which libmlx exports.

#include "mlx_sys_extras.h"

#include <exception>

#include "mlx/c/error.h"
#include "mlx/c/private/array.h"

extern "C" int mlx_sys_array_buffer_info_get(
    mlx_sys_array_buffer_info* res,
    const mlx_array arr) {
  try {
    const mlx::core::array& a = mlx_array_get_(arr);
    mlx_sys_array_buffer_info info{};
    if (a.is_available()) {
      info.status = MLX_SYS_ARRAY_AVAILABLE;
    } else if (a.status() == mlx::core::array::Status::evaluated) {
      info.status = MLX_SYS_ARRAY_EVALUATED;
    } else {
      info.status = MLX_SYS_ARRAY_UNSCHEDULED;
    }
    const auto& data = a.data_shared_ptr();
    if (info.status != MLX_SYS_ARRAY_UNSCHEDULED && data) {
      const mlx::core::allocator::Buffer& buffer = a.buffer();
      info.buffer = const_cast<void*>(buffer.ptr());
      info.offset = a.offset();
      info.data_size = a.data_size();
      info.buffer_size = info.buffer == nullptr
          ? 0
          : mlx::core::allocator::allocator().size(buffer);
      info.donatable = a.is_donatable();
      info.data_use_count = data.use_count();
    }
    *res = info;
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
