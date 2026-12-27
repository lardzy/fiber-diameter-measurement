# Third-party notices

The Windows `full` distribution bundles third-party components. Their own
license terms remain applicable; this notice does not replace the license
files included by those components.

| Component | License / upstream notice |
| --- | --- |
| pybind11 (compiled into the internal kernels) | BSD-3-Clause; license included in `fdm/_native/licenses/pybind11.txt`; <https://github.com/pybind/pybind11/blob/v3.0.4/LICENSE> |
| PySide6 / Qt for Python | LGPL-3.0-only, GPL-3.0-only, or commercial terms; <https://doc.qt.io/qtforpython-6/licenses.html> |
| NumPy | BSD-3-Clause; <https://github.com/numpy/numpy/blob/main/LICENSE.txt> |
| PyAV | BSD-3-Clause · <https://github.com/PyAV-Org/PyAV> · license included in av distribution metadata |
| FFmpeg and x264 (via PyAV wheels) | <https://ffmpeg.org/legal.html> · <https://code.videolan.org/videolan/x264> · <https://github.com/PyAV-Org/pyav-ffmpeg> |
| PyAudioWPatch (Windows) | Apache-2.0 · <https://github.com/s0d3s/PyAudioWPatch> · license included in PyAudioWPatch distribution metadata |
| PortAudio (Windows) | MIT · <https://www.portaudio.com/license.html> |
| PyObjC and catap (macOS) | MIT · <https://github.com/ronaldoussoren/pyobjc> · <https://github.com/sbetko/catap> |
| OpenCV 1.0 grayscale AA and 3.3 rotating-calipers / L1 line-fit compatibility (compiled into internal CU kernels) | Intel BSD license; Copyright (C) 2000 Intel Corporation; full terms and source digests in `fdm/_native/licenses/opencv-legacy.txt`; <https://github.com/opencv/opencv_attic/blob/RELEASE_1_0_0/opencv/src/cxcore/cxdrawing.cpp> |
| OpenCV | Apache-2.0; <https://github.com/opencv/opencv/blob/4.x/LICENSE> |
| scikit-image | BSD-3-Clause and component notices; <https://github.com/scikit-image/scikit-image/blob/v0.26.0/LICENSE.txt> |
| SciPy | BSD-3-Clause and bundled library notices; <https://github.com/scipy/scipy/blob/main/LICENSE.txt> |
| lazy-loader | BSD-3-Clause; <https://github.com/scientific-python/lazy-loader/blob/main/LICENSE.md> |
| python-zlib-ng 1.0.0 / zlib-ng (lossless live evidence PNG) | PSF-2.0 / Zlib; unmodified upstream libraries; full terms in `fdm/_native/licenses/zlib-ng.txt`; <https://github.com/pycompression/python-zlib-ng> |
| Pillow | HPND; <https://github.com/python-pillow/Pillow/blob/main/LICENSE> |
| tifffile | BSD-3-Clause; <https://github.com/cgohlke/tifffile/blob/master/LICENSE> |
| openpyxl | MIT; <https://foss.heptapod.net/openpyxl/openpyxl/-/blob/branch/3.1/LICENCE.rst> |
| HTTPX and HTTP Core | BSD-3-Clause · <https://github.com/encode/httpx> · <https://github.com/encode/httpcore> |
| AnyIO and h11 | MIT · <https://github.com/agronholm/anyio> · <https://github.com/python-hyper/h11> |
| certifi | MPL-2.0 · <https://github.com/certifi/python-certifi> |
| idna | BSD-3-Clause · <https://github.com/kjd/idna> |
| et_xmlfile | MIT; <https://foss.heptapod.net/openpyxl/et_xmlfile/-/blob/branch/default/LICENCE.rst> |
| PyTorch | BSD-3-Clause; <https://github.com/pytorch/pytorch/blob/main/LICENSE> |
| TorchVision | BSD-3-Clause; <https://github.com/pytorch/vision/blob/main/LICENSE> |
| ONNX Runtime | MIT; <https://github.com/microsoft/onnxruntime/blob/main/LICENSE> |
| llama.cpp (`llama-server`, optional local VLM runtime) | MIT; <https://github.com/ggml-org/llama.cpp/blob/master/LICENSE> |
| YOLACT | See `runtime/area-infer/vendor/yolact/LICENSE` in the distribution. |
| EdgeSAM model assets | See the upstream project notice: <https://github.com/chongzhou96/EdgeSAM> |
| Microview camera runtime and drivers | `LicenseRef-Microview-Vendor`; use and redistribution remain subject to the camera supplier's terms. |
| Project area-model weights | `LicenseRef-Project-Area-Model`; use and redistribution require the project's model-asset authorization. |

The application license is included as `LICENSE` in the distribution.
