# AGENTS.md

`ovos-voice-embeddings-plugin` is a `VoiceEmbedder` plugin for ovos-plugin-manager.
It changes a voice clip into a speaker embedding with `speakeronnx`.

## Map

| Path | Content |
|---|---|
| `ovos_voice_embeddings/__init__.py` | `SpeakerOnnxVoiceEmbedder`, the whole plugin. |
| `ovos_voice_embeddings/version.py` | The version block. The release workflow writes it. |
| `pyproject.toml` | Dependencies and the `opm.embeddings.voice` entry point. |
| `tests/test_embedder.py` | Tests with a real model and real audio. |
| `tests/fixtures/` | Three LibriSpeech clips. `README.md` there gives their source. |
| `docs/` | User pages. `check_examples.py` compares them with the code. |
| `.github/workflows/` | Calls to the shared `OpenVoiceOS/gh-automations` workflows. |

## Commands

Tests, as in `.github/workflows/build-tests.yml` (extra `test`, path `tests`):

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e '.[test]'
.venv/bin/pytest tests
```

The tests download the default model from Hugging Face, so they need a network.

Lint, as in `.github/workflows/lint.yml`:

```bash
ruff check .
```

Docs check, which needs only the standard library:

```bash
python3 docs/check_examples.py
```

## Rules that the tests enforce

- The default model returns a `float32` vector of shape `(256,)` with length 1.
- For the fixtures, the clips of one speaker score more than 0.1 above the clips of two speakers.
- PCM bytes and the float waveform of one clip give a cosine similarity above 0.999.
- One clip gives the same vector on each call.
- ovos-plugin-manager finds the class under `ovos-voice-embeddings-plugin`.

## Rules that the workflows enforce

- `repo-health.yml` and `release_workflow.yml` read `ovos_voice_embeddings/version.py`.
  Keep its `START_VERSION_BLOCK` and `END_VERSION_BLOCK` markers, and do not edit the numbers.
- `license_check.yml` checks the licences of the dependencies.
- Pull requests go to `dev`. A merge to `dev` publishes an alpha release, except when the pull request changes only documentation pages.
