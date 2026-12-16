# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import torch

from emg2pose import transforms


def test_electrode_dropout_no_drop():
    x = torch.randn(10, 4)
    aug = transforms.ElectrodeDropout(drop_probs=(0.0, 0.5), mode_override=0)
    out = aug(x.clone())
    assert torch.allclose(out, x)


def test_electrode_dropout_applies_channel_mask():
    torch.manual_seed(0)
    x = torch.ones(5, 6)
    aug = transforms.ElectrodeDropout(drop_probs=(0.75,), mode_override=0)
    out = aug(x.clone())
    unique_cols = torch.unique(out, dim=0)
    # Mask should be constant across time, so only two unique rows possible: zeros or ones.
    assert unique_cols.shape[0] <= 2
    zeros = (out == 0).all(dim=0)
    ones = (out == 1).all(dim=0)
    # Ensure at least one channel kept (enforced by implementation)
    assert ones.any()
    # Ensure dropout actually occurred
    assert zeros.any()
