#include "tensor_interface.h"
#include "tensor_sourse.hpp"
#include <vector> 

extern "C" {

    template<typename T_type>
    tensor_handle tensor_create(
        const T_type* flat_tensor, size_t flat_size,
        const size_t* dims, size_t dims_size,
        const size_t* strides, size_t strides_size
    ){
        if (flat_size == 0 or dims_size == 0) {
            return nullptr;
        }



        std::vector<int> Vflat_tensor(flat_tensor, flat_tensor + flat_size);
        std::vector<int> Vdims(dims, dims + dims_size);
        std::vector<int> Vstrides(strides, strides + strides_size);
        
        tensor<int>* Ttensor = new tensor<int>(Vdims, Vflat_tensor, Vstrides);
    
        return static_cast<tensor_handle>(Ttensor);
    }

    tensor_handle tensor_destroy(tensor_handle self) {
        if(self) {
            auto* Ttensor = static_cast<tensor<int>*>(self);
            delete Ttensor;
        }
        return nullptr;
    }

    



}