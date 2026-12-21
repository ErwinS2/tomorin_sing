# DDSP-SVC 6.3 inference components

The Conformer, unit-to-control network, LYNXNet2, rectified flow and
PC-NSF-HiFiGAN implementation are adapted from
[yxlllc/DDSP-SVC, branch 6.3](https://github.com/yxlllc/DDSP-SVC/tree/6.3).
See the accompanying [MIT license](LICENSE). We keep the components used by
the singer, omit plotting and training dependencies, use package-relative
imports, restrict checkpoint loading to weights, and allow the vocoder to
receive slices of a phase-continuous excitation.

The local singer, control signals and conversion code in
[cover/ddsp](../../cover/ddsp/) also build on the same upstream architecture.
ContentVec and the [OpenVPI community vocoder](https://openvpi.github.io/vocoders/)
are separate model downloads. OpenVPI provides the PC-NSF-HiFiGAN weights
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
This source directory contains no pretrained weights.
