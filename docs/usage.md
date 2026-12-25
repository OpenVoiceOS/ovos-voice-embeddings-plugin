# Use from Python
<!-- agent-hint
covers: the audio input of get_embeddings, the output vector, comparison and storage of voices
source: ovos_voice_embeddings/__init__.py, tests/test_embedder.py
generated: no
verify: python3 docs/check_examples.py
see: models.md, index.md
-->

This page tells you which audio to give to `get_embeddings` and what to do with the vector that it returns.

```mermaid
flowchart LR
    A[PCM bytes or float array] --> B[Resample to the model rate]
    B --> C[speakeronnx model]
    C --> D[Vector of length 1]
```

## Audio input

`get_embeddings(audio_data)` takes one clip from one speaker, in one of these forms.

| Form | Content |
|---|---|
| `bytes` or `bytearray` | Raw signed 16-bit little-endian PCM, mono, without a file header. |
| NumPy array | A mono float waveform with values from -1 to 1. |

The plugin does not scale an integer array.
Divide an `int16` array by 32768 first, or give `array.tobytes()` to the method.

The `sample_rate` key states the rate of your audio.
When that rate is not the model rate, the plugin resamples with linear interpolation.
The model rate is 16000 Hz for an ONNX file that you give by path, and for the default model.
Linear interpolation has no low-pass filter, so a decrease of the rate can add aliasing.
Give 16 kHz audio when you can.

With the default model, a clip shorter than 25 ms raises an error.

## Output

The method returns a one-dimensional `float32` array with a length (L2 norm) of 1.
The dot product of two vectors is their cosine similarity.
A higher value means that the two voices are more alike.

Digital silence is the exception.
speakeronnx 0.0.4a1 and later return a vector of zeros for it.
Do not store that vector.

## Compare two voices

The plugin has no accept limit.
speakeronnx has a `verify` function that takes two vectors.
`a1` and `a2` are the vectors from the [README example](../README.md#example).

```python
from speakeronnx import verify

same_speaker, score = verify(a1, a2)
```

`verify` accepts a pair when the cosine score is 0.45 or more.
This value is a start point only.
Give `threshold=` to `verify`, and set the value from tests with your own audio.

## Store and search voices

An embeddings database plugin keeps the vectors.
This example uses
[ovos-chromadb-embeddings-plugin](https://github.com/OpenVoiceOS/ovos-chromadb-embeddings-plugin):

```bash
uv pip install --prerelease=allow ovos-chromadb-embeddings-plugin
```

The `--prerelease=allow` option is necessary, because the stable release of that plugin does not accept a configuration dictionary.

```python
from ovos_chromadb_embeddings import ChromaEmbeddingsDB

store = ChromaEmbeddingsDB({"path": "./voice_db"})
store.add_embeddings("alice", a1)
store.add_embeddings("bob", b1)

matches = store.query(a2, top_k=1)  # a list of (key, distance) tuples
```

The default collection uses the cosine metric, and a smaller distance means a nearer voice.
`query` returns the nearest stored voice, also for a speaker that you did not store.
Set a maximum distance from tests with your own audio.

A second vector with the same key replaces the first vector.

---
[Home](index.md) · [Next →](models.md)
