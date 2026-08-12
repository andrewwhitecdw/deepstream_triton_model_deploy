# Copyright (c) 2017, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import onnx

def update_dim(model):

    # New width and height. Using -1,-1 so that we can use variable input size in model while using triton inference server.
    value = -1
    inputs = model.graph.input
    outputs = model.graph.output

    if not inputs:
        raise ValueError("Model has no inputs")

    input_dims = inputs[0].type.tensor_type.shape.dim
    if len(input_dims) < 4:
        raise ValueError("Input tensor must have at least 4 dimensions")

    input_dims[0].dim_value = -1
    input_dims[2].dim_value = value
    input_dims[3].dim_value = value

    if not outputs:
        raise ValueError("Model has no outputs")

    for output in outputs:
        output_dims = output.type.tensor_type.shape.dim
        if len(output_dims) < 4:
            raise ValueError("Output tensor must have at least 4 dimensions")
        output_dims[0].dim_value = -1
        output_dims[2].dim_value = value
        output_dims[3].dim_value = value


def change(update_dim, infile, outfile):
    model = onnx.load(infile)
    update_dim(model)
    onnx.save(model, outfile)  # Save the new model with updated dimension


if __name__ == "__main__":
    ## Update the input and output dimension of model layers ##
    change(update_dim, "centerface.onnx", "model.onnx")
