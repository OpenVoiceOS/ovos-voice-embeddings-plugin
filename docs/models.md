# Models
<!-- agent-hint
covers: the default model, the other speakeronnx aliases, the rules for an ONNX file path
source: ovos_voice_embeddings/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: usage.md, index.md
-->

This page helps you to select the value of the `model` configuration key.

## Default model

The default is `wespeaker-resnet34`.
It is the [WeSpeaker ResNet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) model,
with the CC BY 4.0 licence.
It gives a vector of 256 numbers.

The class downloads the model file from Hugging Face when you make the object.
The file stays in the Hugging Face cache.

The model runs on the CPU.
The plugin has no configuration key for another ONNX Runtime provider.

## Another model

Set `model` to an alias from the model registry of `speakeronnx`.
This command prints each alias with its source, licence, vector length and sample rate:

```bash
speakeronnx list
```

The [speakeronnx model page](https://github.com/TigreGotico/speakeronnx/blob/dev/docs/models.md)
compares the aliases.
It also tells you which alias to use when you enrol a speaker.

## Your own ONNX file

A `model` value that is not an alias is a file path.
The class raises `FileNotFoundError` when the file does not exist.

speakeronnx uses these settings for a file that you give by path.
The file must agree with them.

| Setting | Value |
|---|---|
| Input | 80 log-Mel filterbank values for each frame, shape `[1, frames, 80]` |
| Frames | 25 ms long, one each 10 ms |
| Frame processing | Pre-emphasis of 0.97, Hamming window, then subtraction of the mean of each value over time |
| Sample rate | 16000 Hz |
| Embedding | The first output of the model |

A model that takes the raw waveform does not work by path.

## Change the model

Do not compare vectors from two different models.
When you change the model, enrol each speaker again and keep these vectors in a separate collection.

---
[← Prev](usage.md) · [Home](index.md)
