import torch
from docs.wsts_v1_ssl import hide_yesterday, transfer, GraphUNet


def test_mask_removes_all_yesterday_values_and_preserves_input():
    x = torch.rand(2,10,16,16)
    before = x.clone()
    masked,target = hide_yesterday(x)
    torch.testing.assert_close(x,before)
    torch.testing.assert_close(target,before[:,5])
    before[:,5] = 0
    torch.testing.assert_close(masked,before)
    x[:,5] = 1
    torch.testing.assert_close(hide_yesterday(x)[0],masked)


def test_transfer_preserves_seeded_output_head(tmp_path):
    source = GraphUNet()
    path = tmp_path/"weights.pt"
    torch.save({k:v for k,v in source.state_dict().items() if not k.startswith("final_conv.")},path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        initial = GraphUNet()
        torch.manual_seed(42)
        model = transfer(path)
    for k,v in model.state_dict().items():
        expected = initial if k.startswith("final_conv.") else source
        torch.testing.assert_close(v,expected.state_dict()[k])
