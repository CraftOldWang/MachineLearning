from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging

import torch
import torch.nn as nn
from collections import OrderedDict

logger = logging.getLogger(__name__)


class SegNetLite(nn.Module):

    def __init__(
        self,
        kernel_sizes=[3, 3, 3, 3],
        down_filter_sizes=[32, 64, 128, 256],
        up_filter_sizes=[128, 64, 32, 32],
        conv_paddings=[1, 1, 1, 1],
        pooling_kernel_sizes=[2, 2, 2, 2],
        pooling_strides=[2, 2, 2, 2],
        **kwargs
    ):
        """Initialize SegNet Module

        Args:
            kernel_sizes (list of ints): kernel sizes for each convolutional layer in downsample/upsample path.
            down_filter_sizes (list of ints): number of filters (out channels) of each convolutional layer in the downsample path.
            up_filter_sizes (list of ints): number of filters (out channels) of each convolutional layer in the upsample path.
            conv_paddings (list of ints): paddings for each convolutional layer in downsample/upsample path.
            pooling_kernel_sizes (list of ints): kernel sizes for each max-pooling layer and its max-unpooling layer.
            pooling_strides (list of ints): strides for each max-pooling layer and its max-unpooling layer.
        """
        super(SegNetLite, self).__init__()
        self.num_down_layers = len(kernel_sizes)
        self.num_up_layers = len(kernel_sizes)

        input_size = 3  # initial number of input channels
        # Construct downsampling layers.
        # As mentioned in the assignment, blocks of the downsampling path should have the
        # following output dimension (igoring batch dimension):
        # 3 x 64 x 64 (input) -> 32 x 32 x 32 -> 64 x 16 x 16 -> 128 x 8 x 8 -> 256 x 4 x 4
        # each block should consist of: Conv2d->BatchNorm2d->ReLU->MaxPool2d
        layers_conv_down = []
        layers_bn_down = []
        layers_pooling = []

        # Build downsampling path
        in_channels = input_size
        for i in range(self.num_down_layers):
            out_channels = down_filter_sizes[i]
            layers_conv_down.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_sizes[i],
                    padding=conv_paddings[i],
                )
            )
            layers_bn_down.append(nn.BatchNorm2d(out_channels))
            layers_pooling.append(
                nn.MaxPool2d(
                    kernel_size=pooling_kernel_sizes[i],
                    stride=pooling_strides[i],
                    return_indices=True,
                )
            )
            in_channels = out_channels

        # Convert Python list to nn.ModuleList, so that PyTorch's autograd
        # package can track gradients and update parameters of these layers
        self.layers_conv_down = nn.ModuleList(layers_conv_down)
        self.layers_bn_down = nn.ModuleList(layers_bn_down)
        self.layers_pooling = nn.ModuleList(layers_pooling)

        # Construct upsampling layers
        # As mentioned in the assignment, blocks of the upsampling path should have the
        # following output dimension (igoring batch dimension):
        # 256 x 4 x 4 (input) -> 128 x 8 x 8 -> 64 x 16 x 16 -> 32 x 32 x 32 -> 32 x 64 x 64
        # each block should consist of: MaxUnpool2d->Conv2d->BatchNorm2d->ReLU
        layers_conv_up = []
        layers_bn_up = []
        layers_unpooling = []

        # Build upsampling path
        # Input to upsampling is the output of the last downsampling layer: 256 channels
        in_channels = down_filter_sizes[-1]  # 256
        for i in range(self.num_up_layers):
            out_channels = up_filter_sizes[i]
            # Use reverse order for unpooling (from last to first pooling layer)
            layers_unpooling.append(
                nn.MaxUnpool2d(
                    kernel_size=pooling_kernel_sizes[self.num_down_layers - 1 - i],
                    stride=pooling_strides[self.num_down_layers - 1 - i],
                )
            )
            layers_conv_up.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_sizes[i],
                    padding=conv_paddings[i],
                )
            )
            layers_bn_up.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels

        # Convert Python list to nn.ModuleList, so that PyTorch's autograd
        # can track gradients and update parameters of these layers
        self.layers_conv_up = nn.ModuleList(layers_conv_up)
        self.layers_bn_up = nn.ModuleList(layers_bn_up)
        self.layers_unpooling = nn.ModuleList(layers_unpooling)

        self.relu = nn.ReLU(True)

        # Implement a final 1x1 convolution to to get the logits of 11 classes (background + 10 digits)
        # The last upsampling layer outputs up_filter_sizes[-1] = 32 channels
        self.final_conv = nn.Conv2d(up_filter_sizes[-1], 11, kernel_size=1)

    def forward(self, x):
        # Store pooling indices for unpooling
        pooling_indices = []

        # Downsampling path: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
        for i in range(self.num_down_layers):
            x = self.layers_conv_down[i](x)
            x = self.layers_bn_down[i](x)
            x = self.relu(x)
            x, indices = self.layers_pooling[i](x)
            pooling_indices.append(indices)

        # Upsampling path: MaxUnpool2d -> Conv2d -> BatchNorm2d -> ReLU
        for i in range(self.num_up_layers):
            # Use pooling indices in reverse order
            x = self.layers_unpooling[i](
                x, pooling_indices[self.num_down_layers - 1 - i]
            )
            x = self.layers_conv_up[i](x)
            x = self.layers_bn_up[i](x)
            x = self.relu(x)

        # Final 1x1 convolution to get class logits
        x = self.final_conv(x)

        return x


def get_seg_net(**kwargs):

    model = SegNetLite(**kwargs)

    return model
