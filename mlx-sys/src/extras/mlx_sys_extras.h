/*
 * Functions mlx-sys adds next to mlx-c, for MLX state that mlx-c v0.7.0 does
 * not expose. They are compiled by mlx-sys's build script against the MLX
 * headers of the MLX being linked, use only MLX's inline accessors and
 * functions libmlx exports, and follow mlx-c's conventions: they return 0 on
 * success, and on failure report through mlx-c's error handler and return 1.
 */

#ifndef MLX_SYS_EXTRAS_H
#define MLX_SYS_EXTRAS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "mlx/c/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/** How far evaluation of an array has got (mlx::core::array::Status). */
typedef enum mlx_sys_array_status_ {
  /** Not evaluated yet: the array has no memory. */
  MLX_SYS_ARRAY_UNSCHEDULED = 0,
  /** Scheduled: memory is allocated, but the computation may still run. */
  MLX_SYS_ARRAY_EVALUATED = 1,
  /** The data is ready to read. */
  MLX_SYS_ARRAY_AVAILABLE = 2,
} mlx_sys_array_status;

/**
 * Where an array's data lives. Every field but `status` is zero while the
 * array has no memory.
 */
typedef struct mlx_sys_array_buffer_info_ {
  mlx_sys_array_status status;
  /** allocator::Buffer::ptr(): an MTL::Buffer* with the Metal allocator. */
  void* buffer;
  /** Byte offset of the array's first element in `buffer`. */
  int64_t offset;
  /** Elements the array's data spans (array::data_size()). */
  size_t data_size;
  /** Bytes of the allocation behind `buffer`. */
  size_t buffer_size;
  /** Whether MLX may reuse the memory for an operation's output. */
  bool donatable;
  /** Arrays sharing the memory (the use count of the array's data). */
  int64_t data_use_count;
} mlx_sys_array_buffer_info;

/** Reads where `arr`'s data lives. */
int mlx_sys_array_buffer_info_get(
    mlx_sys_array_buffer_info* res,
    const mlx_array arr);

#ifdef __cplusplus
}
#endif

#endif
