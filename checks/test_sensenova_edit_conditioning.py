"""SenseNova U1.6 — the edit conditioning: a reference picture's way into the prefix.

The reference is ComfyUI's ``comfy/ldm/sensenova/conditioning.py`` at 84cae5763 — the protocol ids,
the grid, the normalisation, the (temporal, vertical, horizontal) rows and the block-causal mask.
The port reaches them through ``text_model.prefix_arguments``, which is the flow
``_prefix_arguments`` runs per caption: the ids it hands back already carry one image block per
picture, and the pictures are the tower's own input range.

Nothing here needs a model — every rule is arithmetic on ids and shapes — so the arm runs on CPU
torch, the way ``checks/test_sensenova_text_side.py`` pins the mask alone.
"""
import numpy as np
import torch

from fizgig.sensenova import text_model
from fizgig.sensenova.model import _pad_to_merged_patch


def _picture(height, width, pixel=(0, 0, 0)):
    return np.tile(np.array(pixel, dtype=np.uint8), (height, width, 1))


def test_a_picture_arrives_as_the_towers_input_range():
    """uint8 0..255 in, float (1, 3, H, W) ImageNet-normalised out (conditioning.py:22-35). The
    division is the port's own: the reference reads a card's already-scaled image, the shared
    contract hands 0..255."""
    got = text_model.preprocess_reference(_picture(2, 2, (255, 0, 0)))
    assert got.shape == (1, 3, 2, 2) and got.dtype == torch.float32
    assert abs(float(got[0, 0, 0, 0]) - (1.0 - 0.485) / 0.229) < 1e-6
    assert abs(float(got[0, 1, 0, 0]) - (0.0 - 0.456) / 0.224) < 1e-6
    assert abs(float(got[0, 2, 0, 0]) - (0.0 - 0.406) / 0.225) < 1e-6
    # an all-black picture is the mean shift alone
    black = text_model.preprocess_reference(_picture(1, 1))
    assert abs(float(black[0, 0, 0, 0]) - (0.0 - 0.485) / 0.229) < 1e-6


def test_the_grid_rounds_up_to_whole_patches_and_the_padding_reaches_it():
    """conditioning.py:49-55 — a picture becomes ceil on each side and never less than one patch, and
    _pad_to_merged_patch grows it to exactly that many 32-pixel patches (model.py:115-133)."""
    assert text_model.reference_grid(1000, 1500) == (32, 47)
    assert text_model.reference_grid(10, 10) == (1, 1)
    assert text_model.reference_grid(32, 32) == (1, 1)
    padded = _pad_to_merged_patch(torch.zeros(1, 3, 1000, 1500))
    assert padded.shape == (1, 3, 1024, 1504)
    assert (padded.shape[-2] // 32, padded.shape[-1] // 32) == text_model.reference_grid(1000, 1500)


def test_a_spelled_marker_does_not_open_a_block():
    """image_token_mask counts only the ids condition_input_ids inserted (conditioning.py:56-63):
    the card's user text cannot introduce a protocol id, so every block in a prefix is one the port
    put there — the two halves of that contract are tested apart elsewhere and meet only here."""
    ids = torch.tensor([[151644, 151669, 151645, 151670, 151669, 151669, 151671]])
    # the context token at index 1 sits outside any image block; the two at 4 and 5 are inside the
    # one that starts at 3
    assert [int(i) for i in torch.where(text_model.image_token_mask(ids)[0])[0]] == [4, 5]


def test_the_temporal_row_advances_only_on_text():
    """conditioning.py:183-209 — the temporal index shifts at each image start and advances only on
    non-image tokens, which is what gives one picture's grid a shared temporal index."""
    ids = torch.tensor([[151644, 151669, 151669, 151645, 151670, 151669, 151669, 151671]])
    indexes = text_model.thw_indexes(ids, [(1, 2)])
    assert indexes.shape == (1, 3, 8)
    # the picture's two tokens share the temporal index of the first of them, and the row ends one
    # short of the caption's length — the reference's prefix time is the last index plus one
    assert [int(v) for v in indexes[0, 0]] == [0, 1, 2, 3, 4, 5, 5, 6]
    assert int(indexes[0, 0].amax()) + 1 == 7
    # the grid rows: a 1x2 picture — both tokens in the first row, at columns 0 and 1
    assert [int(v) for v in indexes[0, 1, 5:7]] == [0, 0]
    assert [int(v) for v in indexes[0, 2, 5:7]] == [0, 1]


def test_prefix_arguments_hands_the_branch_the_edit_arms_arguments():
    """conditioning.py:64-115, per caption. With no picture the call is the port's own text-only
    one; with one, the ids already carry the block, the picture is normalised, and the mask is the
    block-causal one built from the grid."""
    ids = [1, 2, 3, 4]
    only = text_model.prefix_arguments(ids, [], torch.float32)
    assert list(only) == ["text_input_ids"]
    assert only["text_input_ids"].shape == (1, 4)

    arguments = text_model.prefix_arguments(ids, [_picture(40, 64)], torch.float32)
    assert list(arguments) == ["text_input_ids", "reference_images", "prefix_indexes", "prefix_mask"]
    assert len(arguments["reference_images"]) == 1
    assert arguments["reference_images"][0].shape == (1, 3, 40, 64)
    # a 40x64 picture is a 2x2 grid: the caption's four ids plus the block the reference's rule
    # appends — its start, the four context tokens, its end and the newline
    assert arguments["text_input_ids"].shape == (1, 11)
    assert arguments["prefix_indexes"].shape == (1, 3, 11)
    assert arguments["prefix_mask"].shape == (1, 1, 11, 11)
    assert arguments["prefix_mask"].dtype == torch.float32


def test_two_pictures_get_their_image_labels():
    """With more than one picture the reference labels each block ``Image-N:`` before its tokens
    (conditioning.py:146-148,175-176). A one-picture edit has no label — the first caption's ids
    are otherwise identical, so dropping the labels would train two references as one anonymous run.
    """
    ids = [1, 2, 3, 4]
    one = text_model.condition_input_ids(ids, [(1, 1)])
    assert one == [1, 2, 3, 4, 151670, 151669, 151671, 198]

    two = text_model.condition_input_ids(ids, [(1, 1), (2, 2)])
    assert two == [1, 2, 3, 4,
                   1906, 12, 16, 25, 151670, 151669, 151671, 198,
                   1906, 12, 17, 25, 151670, 151669, 151669, 151669, 151669, 151671, 198]
