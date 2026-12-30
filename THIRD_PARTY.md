# Third-party dependencies and reference projects

No external simulator source, assets or real dataset files are bundled.

Runtime dependencies: NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), Apache Arrow /
PyArrow (Apache-2.0). Optional server: FastAPI (MIT), Uvicorn (BSD-3-Clause), with
their transitive dependencies. Optional media: Pillow (HPND), OpenCV Python
packaging (MIT; OpenCV binaries under Apache-2.0 for recent versions). Optional
plotting: Matplotlib (Matplotlib/PSF-compatible license). Development: pytest
(MIT), HTTPX (BSD-3-Clause). Installed distributions include their own notices;
those notices govern the installed version.

Optional Jarvis assistant (`.[jarvis]`): Anthropic Python SDK (MIT), Pillow
(HPND), FastAPI/Uvicorn/HTTPX as above. Optional Jarvis voice (`.[voice]`):
faster-whisper (MIT), CTranslate2 (MIT), PyAV (BSD-3-Clause), ONNX Runtime
(MIT), Hugging Face Hub (Apache-2.0), tokenizers (Apache-2.0). Piper
(`piper-tts`, GPL-3.0-or-later) is not a declared dependency: the user installs
it separately, and Jarvis runs it as a separate program without importing it.
Voice models (Whisper weights, Piper voices) are downloaded by
`python -m jarvis setup-voice` into the user's data directory, never bundled;
each model's card on Hugging Face gives its terms.

Reference-only projects and verified source licenses are listed in
[research notes](docs/RESEARCH.md). Scientific/data citations and component terms
are in [dataset documentation](docs/DATASETS.md) and runtime manifests. The
FlyBrain license does not relicense any downloaded data or third-party component.
