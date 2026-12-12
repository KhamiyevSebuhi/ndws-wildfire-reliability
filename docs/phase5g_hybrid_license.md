# Phase 5G hybrid source and licensing decision

Upstream GeoSeg source was pinned for review to
9453fe48209c4626b29e35e61bab93b61212c4b1. The revision ships the GNU GPL,
version 3. The checked-out NDWS project has no repository code license
file or code license grant. Its README licensing note concerns the
dataset. There is no team-approved basis for distributing a combined
adaptation or for applying GPL terms to the team code. That uncertainty
blocks incorporation under the phase licensing gate. It does not imply
GPL forbids private research. Before conveyance, review the applicable
covered-work obligations, including retaining notices, providing the
license, documenting modifications, applying the required terms and
providing corresponding source as applicable. No project-wide licensing
decision, source import, mechanical rewrite or dependency installation
was made.

The upstream dependency lineage is PyTorch, timm and einops for the model.
The proposed matched implementation would use the cached torchvision
ImageNet V1 ResNet18 and its existing NDWS projection instead of upstream
SWSL. Planned changes include uniform windows of size two, eight heads,
a 3x3 relative bias index lattice (nine entries per head), two-token axial
pooling in each direction, a 2x2 depthwise projection, weighted skip
fusion, a feature-refinement head and a single binary logit output. The
attention spans four tokens per window. Native 64x64 yields stride-4
through stride-32 maps of 16, 8, 4 and 2 pixels per side. Earlier
primitive tests rejected uniform windows 8 and 4 with original
reflection padding and passed the isolated window-2 padding and pooling.
No full hybrid compatibility, parameter count, memory use, or runtime
was measured in Phase 5G.

An independent alternative would keep the cached torchvision ResNet18
and existing skip decoder, then add a PyTorch multihead-attention block
over the sixteen stride-16 tokens, with a local convolution branch.
Specify this from the research question and PyTorch APIs, without using
GeoSeg source as an implementation template. Label it as a different
hybrid and preregister a separate decoder comparison before training.
A GeoSeg-derived implementation instead requires a team-approved rights
and release plan or separate permission for the intended distribution.

- [UNetFormer paper](https://arxiv.org/abs/2109.08937)
- [Pinned GeoSeg model source](https://github.com/WangLibo1995/GeoSeg/blob/9453fe48209c4626b29e35e61bab93b61212c4b1/geoseg/models/UNetFormer.py)
- [Pinned GeoSeg license](https://github.com/WangLibo1995/GeoSeg/blob/9453fe48209c4626b29e35e61bab93b61212c4b1/LICENSE)
- [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
