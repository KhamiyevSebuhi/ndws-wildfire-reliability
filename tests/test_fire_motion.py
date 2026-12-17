import torch
from src.models.fire_motion import MotionUNet, transport
from src.models.unet import UNET


def test_pixel_units_directions_and_padding():
    fields = torch.zeros(1, 1, 8, 16)
    fields[0, 0, 3, 4] = 1
    shift = torch.zeros(1, 2, 8, 16)
    torch.testing.assert_close(transport(fields, shift), fields)
    shift[:, 0] = -2
    shift[:, 1] = 1
    moved = transport(fields, shift)
    assert moved.sum() == 1 and moved[0, 0, 2, 6] == 1
    shift[:, 0] = -12
    assert transport(fields, shift).count_nonzero() == 0


def test_interpolation_and_gradient():
    fields = torch.zeros(1, 1, 8, 8)
    fields[0, 0, 4, 4] = 1
    shift = torch.full((1, 2, 8, 8), .5, requires_grad=True)
    value = transport(fields, shift)[0, 0, 3, 3]
    assert value.item() == .25
    value.backward()
    torch.testing.assert_close(shift.grad[0, :, 3, 3], torch.tensor([.5, .5]))


def test_matching_control_and_motion_path():
    torch.manual_seed(42)
    base = UNET(in_channels=10, features=(16,32,64)).eval()
    torch.manual_seed(42)
    motion = MotionUNet().eval()
    static = MotionUNet("static").eval()
    x = torch.rand(2,10,32,32)
    with torch.no_grad():
        torch.testing.assert_close(motion(x),base(x))
        motion.offset[-1].bias.fill_(.1)
        motion.fusion[-1].weight.fill_(.1)
        static.load_state_dict(motion.state_dict())
        torch.testing.assert_close(motion(x,disable_warp=True), static(x))
        assert not torch.allclose(motion(x), static(x))
    motion(x).square().mean().backward()
    assert motion.offset[-1].weight.grad.abs().sum() > 0
