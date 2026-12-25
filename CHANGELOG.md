# :yum: CHANGELOG :yum:

This file tracks the major updates of the [base_dl_project](https://github.com/yui-mhcp/base_dl_project) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v1.2.0] - 25/12/2026 - Christmas update ! :yum:

The `runtimes` get their own module, and this project becomes a specialized copy of [companion](https://github.com/yui-mhcp/companion) !

### Major updates

- This repository becomes a **read-only copy** of [companion](https://github.com/yui-mhcp/companion), the new main repository of the `yui-mhcp` projects. It keeps its own documentation and notebooks, but the issues and pull requests are now welcome in [companion](https://github.com/yui-mhcp/companion/issues) !
- **[BREAKING CHANGE]** The runtimes have moved from `utils/keras/runtimes` to the new `runtimes` module, at the root of the project : replace `from utils.keras import build_runtime` by `from runtimes import build_runtime`
- **[BREAKING CHANGE]** The legacy TensorRT-LLM engines have been removed (`runtime = 'trt_llm'`, `CustomModelRunnerCpp` and the `BERT` runtime) : use the `LLM API` instead (`runtime = 'trt_llm_api'`)
- New `llama_cpp` runtime (`runtimes/llama_cpp/`) : quantized (`GGUF`) language and embedding models, through the `llama-server` of [llama.cpp](https://github.com/ggml-org/llama.cpp), without CUDA toolkit, `torch` nor `tensorflow` !

### Minor updates

- `models.get_pretrained` accepts the `class` of the model (`{module}:{class}`, e.g. `models.nlu.qwen3_5:Qwen3_5`) : the model is created if it does not exist yet, and only its module is imported
- `BaseModel.predict` accepts a custom function (`fn`), called instead of `infer`
- The shared `utils` / `loggers` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md))
- New tests for the `runtimes`, and for the dependencies between the modules (`tests/test_layers.py`)
- The [installation guide](INSTALLATION.md) has been updated : `llama.cpp` section, and `tensorrt_llm 1.4.0rc6` with `torch 2.15`

### Bugs fixed

- `get_pretrained` gives a clear error when the `pretrained_models` directory does not exist

## [v1.1.0] - 01/11/2026 - November update ! :yum:

Minor release : the `BaseModel` image training now supports data augmentation, and the foundation is synced with [data_processing v1.1.0](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) !

### Major updates

- The `ImageMixin` now relies on the new `utils.image.image_augmentation` module : `augment_image` applies the `augment_methods` (box-safe, pixel-only methods by default : `noise`, `brightness`, `contrast`, + `hue` / `saturation` for RGB images) with the `augment_prct` probability, both set by `fit` through `training_hparams`. This fixes the image models training (e.g., `YOLO` in the [detection](https://github.com/yui-mhcp/detection) project)
- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md)) : new `image_augmentation` module, `Tokenizer` support of `transformers 5`, new `TensorRTLLMAPIRuntime` (TensorRT-LLM `LLM API`), new append-only `JSONLDatabase`, `keras 3.16` compatibility and an extended test suite

### Minor updates

- `keras 3.16` compatibility of the shared `architectures` : the RNN masking is explicitly re-enabled (`enable_rnn_masking`), `backend_rnn` resolves the moved `keras.src.backend.rnn` module, and the masks are handled through `get_keras_mask` / `set_keras_mask` instead of the private `_keras_mask` attribute
- `BaseModel` correctly handles a `pd.DataFrame` as `predict` inputs (converted to its rows as `dict`)
- The `TextMixin` supports the `trt_llm_api` runtime (encoder-decoder detection from the checkpoint config)

### Bugs fixed

- `pip install -e .` works again with the recent `setuptools` versions : the `License ::` classifier, superseded by the PEP 639 `license` expression (`AGPL-3.0-or-later`), has been removed from the `pyproject.toml`

## [v1.0.0] - 21/07/2026 - Major refactoring release ! :yum:

First tagged release (`v1.0.0`) following a large refactoring of the `BaseModel` foundation, built on top of the shared `utils` / `loggers` socle (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md)) !

### Major updates

- The installation now relies on `pyproject.toml` instead of `requirements.txt` : install with `pip install -e .` and pick a keras backend extra (`tf` or `torch`), plus the modality / dataset helpers you need (`image`, `datasets`, `dev`)
- The backend is no longer hard-coded : it is selected at runtime through the `KERAS_BACKEND` environment variable, and the base install ships no backend
- The test suite has been migrated to `pytest`, mirroring the `utils` / `loggers` and model tree, with auto-skipped markers (`tensorflow`, `torch`, `keras`, `cv2`, `gpu`, `slow`, ...)
- The version is single-sourced in `__version__.py`
- **[BREAKING CHANGE]** the model interfaces have been fully restructured : the old `models/interfaces/base_*_model.py` classes are gone. `BaseModel` now lives in `models/core/base_model.py` and is composed from small, reusable **mixins** in `models/core/mixins/` (`audio`, `image`, `text`, `classification`, `processing`, `checkpoint`, `training`)
- **[BREAKING CHANGE]** model-core internals (saving / loading, legacy migration, description) have moved to `models/core/utils/{saving, migration, describe}.py`

### Minor updates

- New `models/example/mnist_classifier.py` (`MNISTClassifier`) and a matching `pretrained_models/mnist_classifier` checkpoint, loadable via `models.get_pretrained`
- The `example_classifier.ipynb` notebook has been reworked around the new `BaseModel` interface
- `custom_train_objects` cleanup : callbacks (`checkpoint_callback`, `history_callback`), losses, metrics, optimizers (`lr_schedulers`), generators and the `CheckpointManager` / `History` classes
- The `architectures` module keeps the generic layers, transformer architectures (`bart`, `bert`, `gpt2`, `mistral`, `t5`, `whisper`, ...) and the `simple_models` helpers
