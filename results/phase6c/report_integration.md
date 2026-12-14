# Phase 6C publication integration

Input the existing Ferid final methods, floats, results, and discussion
fragments in the assembled IEEE report. The floats fragment now includes
the generated FP32 inference table and two vector benchmark figures.
The training efficiency table still reports training separately. Figure
legends and captions identify the RTX 5060 Laptop GPU comparison,
batch sizes, validation AP basis, and nondominated points.
The source for every table and figure is the Phase 6C summary under this
directory. The full results retain P95, sample SD, all round medians,
CPU four-thread results, GPU copy/request timings, and the independent
BF16 precision checks.

Phase 6C did not use the test split, launch training, or alter any
checkpoint, prediction file, or previous result. The benchmark compares
eager execution on one Windows laptop under the recorded power and
hardware conditions. It estimates model execution and one scoped
host/device request path, with no service-level or cross-device claims.
This repository does not include an assembled IEEE TeX master. Static
asset and reference checks should be followed by compilation in the
report owner's build environment.
