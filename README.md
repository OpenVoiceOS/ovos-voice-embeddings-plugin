# ovos-voice-embeddings-plugin
<!-- agent-hint
covers: what the plugin does, install, the two configuration keys, a first example, links
source: ovos_voice_embeddings/__init__.py, pyproject.toml, tests/test_embedder.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) plugin changes a voice clip into a speaker embedding.
An embedding is a vector of numbers that describes a voice.
The model is made to give near vectors for one speaker, and distant vectors for different speakers.

The plugin is a `VoiceEmbedder` of
[ovos-plugin-manager](https://github.com/OpenVoiceOS/ovos-plugin-manager).
Its entry point is `ovos-voice-embeddings-plugin` in the group `opm.embeddings.voice`.
[speakeronnx](https://github.com/TigreGotico/speakeronnx) runs the model with `onnxruntime`, without PyTorch.

The plugin only makes vectors.
It does not enrol speakers, and it does not decide who speaks.
To make OVOS answer only your voice, see
[Make OVOS Answer Only Your Voice](https://openvoiceos.github.io/beta-technical-manual/answer-only-your-voice/).
That page uses a wake-word verifier that does not load this plugin.

## Install

```bash
uv pip install --prerelease=allow ovos-voice-embeddings-plugin
```

The `--prerelease=allow` option is necessary.
PyPI has only prereleases of this plugin, and the plugin needs a prerelease of `ovos-plugin-manager`.

The first use of a model alias downloads the model from Hugging Face, so that run needs an internet connection.

## Configuration

Give the configuration to the class as a dictionary.
The plugin does not read `mycroft.conf`.

```python
from ovos_plugin_manager.embeddings import load_voice_embeddings_plugin

plugin_class = load_voice_embeddings_plugin("ovos-voice-embeddings-plugin")
embedder = plugin_class({"model": "wespeaker-resnet34", "sample_rate": 16000})
```

| Key | Default | Effect |
|---|---|---|
| `model` | `"wespeaker-resnet34"` | A speakeronnx model alias, or the path of an ONNX file. See [Models](docs/models.md). |
| `sample_rate` | `16000` | The sample rate, in Hz, of the audio that you give to `get_embeddings`. |

## Example

The example uses three clips from `tests/fixtures/`.
Each clip is a 16 kHz mono 16-bit WAV file.
Run the example from the root of a clone of this repository, or change the paths to your own files.

```python
import wave

import numpy as np
from ovos_voice_embeddings import SpeakerOnnxVoiceEmbedder


def read_pcm(path):
    with wave.open(path, "rb") as wav:
        return wav.readframes(wav.getnframes())


embedder = SpeakerOnnxVoiceEmbedder()

a1 = embedder.get_embeddings(read_pcm("tests/fixtures/speaker_a_1.wav"))
a2 = embedder.get_embeddings(read_pcm("tests/fixtures/speaker_a_2.wav"))
b1 = embedder.get_embeddings(read_pcm("tests/fixtures/speaker_b_1.wav"))

print(a1.shape)
# Is the same speaker nearer than the other speaker, by more than 0.1?
print(bool(np.dot(a1, a2) > np.dot(a1, b1) + 0.1))
```

Output:

```text
(256,)
True
```

Each vector has a length of 1, so the dot product of two vectors is their cosine similarity.

## Documentation

| Page | What you get there |
|---|---|
| [Use from Python](docs/usage.md) | The audio formats, the output, how to compare two voices and how to store them. |
| [Models](docs/models.md) | The default model, other models and your own ONNX file. |
| [OVOS technical manual: plugin types](https://openvoiceos.github.io/beta-technical-manual/plugin-types-reference/) | The place of voice embeddings among the OVOS plugin types. |

## Credits

- [speakeronnx](https://github.com/TigreGotico/speakeronnx) runs the model.
- The default model is the [WeSpeaker ResNet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) model, with the CC BY 4.0 licence.
- The test clips come from LibriSpeech test-clean (CC BY 4.0, Panayotov et al.).
  See [the fixture list](tests/fixtures/README.md).

## License

[Apache-2.0](LICENSE).
