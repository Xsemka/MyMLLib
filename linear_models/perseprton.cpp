#include "../tensor/tensor.hpp"

int main(){
    std::array<float, 4> inp {1, 2, 3, 4};
    tensor<float> inp_t {inp};

    tensor<float> res = inp[1];
    for(float i: res.flat_tensor){std::cout<<i<<" ";}
    std::cout<<std::endl;
    for(float i: res.dims){std::cout<<i<<" ";}
    return 0;
}