#pragma once
#include <stddef.h>
#include <stdbool.h> 
#include <stdarg.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DTYPE_INT,
    DTYPE_LONG,
    DTYPE_FLOAT,
    DTYPE_DOUBLE
} tensor_dtype;

typedef void* tensor_handle;

tensor_handle tensor_create (
    tensor_dtype dtype,
    const int* flat_tensor, size_t flat_size,
    const size_t* dims, size_t dims_size,
    const size_t* strides, size_t strides_size
);

tensor_handle tensor_destroy (
    tensor_dtype dtype,
    tensor_handle self
);

void tensor_assigmeny_add_scalat (
    tensor_handle self,
    int scalar
);

void tensor_assigmeny_add_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_add_scalat (
    tensor_handle self,
    int scalar
);

tensor_handle tensor_add_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

void tensor_assigmeny_sub_scalat (
    tensor_handle self,
    int scalar
);

void tensor_assigmeny_sub_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_sub_scalat (
    tensor_handle self,
    int scalar
);

tensor_handle tensor_sub_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

void tensor_assigmeny_multiply_scalat (
    tensor_handle self,
    int scalar
);

void tensor_assigmeny_multiply_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_multiply_scalat (
    tensor_handle self,
    int scalar
);

tensor_handle tensor_multiply_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

void tensor_assigmeny_divide_scalat (
    tensor_handle self,
    int scalar
);

void tensor_assigmeny_divide_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_divide_scalat (
    tensor_handle self,
    int scalar
);

tensor_handle tensor_divide_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

void tensor_assigmeny_pow_scalat (
    tensor_handle self,
    int scalar
);

void tensor_assigmeny_pow_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_pow_scalat (
    tensor_handle self,
    int scalar
);

tensor_handle tensor_pow_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

void tensor_assigmeny_dot (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_dot (
    tensor_handle self,
    tensor_handle other_tensor
);

tensor_handle tensor_section (
    tensor_handle self,
    int start,
    int finish,
    int step
);

tensor_handle tensor_section_index (
    tensor_handle self,
    int index
);

void tensor_equal_tensor (
    tensor_handle self,
    tensor_handle other_tensor
);

void tensor_equal_scalar (
    tensor_handle self,
    int scalar
);

tensor_handle tensor_copy();

tensor_handle tensor_reshape(
    int count,
    ...
);

tensor_handle tensor_t();

#ifdef __cplusplus
}
#endif
