# OpenMontage Local Vision Model Evaluation

This note is a repeatable checklist for evaluating OpenMontage's current
CLIP/BLIP-style visual understanding on an Apple Silicon machine, then testing
newer local models with Python/Transformers before deciding whether to integrate
them into the repo.

Target machine:

- MacBook Pro M1 Pro
- 16 GB unified memory
- macOS with PyTorch MPS support
- OpenMontage already cloned at `/Users/ziqi/Learn/OpenMontage`

## Goal

Evaluate whether local, newer open-weight vision models improve OpenMontage in
two separate places:

1. **Retrieval embeddings**
   - Current entry point: `lib/clip_embedder.py`
   - Current model: `openai/clip-vit-base-patch32`
   - Candidate replacements: SigLIP2, MobileCLIP, OpenCLIP variants

2. **Frame/image understanding**
   - Current entry point: `tools/analysis/video_understand.py`
   - Current models: CLIP, BLIP-2, LLaVA
   - Candidate additions: Florence-2, Moondream, SmolVLM2, Qwen3-VL-2B

Do not start by editing OpenMontage. First build a small `model-lab/` so model
quality, speed, memory use, and output shape are known before touching the main
pipeline.

## Constraints On M1 Pro 16 GB

Realistic local choices:

| Use case | Good first candidates | Local expectation |
| --- | --- | --- |
| Embeddings / retrieval | MobileCLIP, smaller SigLIP2, OpenCLIP | Good |
| Caption / OCR / detection | Florence-2-base, Florence-2-large | Good |
| Lightweight VQA | Moondream, SmolVLM2-2.2B, Qwen3-VL-2B | Usable, slower |
| 7B VLMs | Qwen/LLaVA 7B or 8B quantized | Borderline |
| Video-specialized 7B+ models | VideoLLaMA3, InternVL 8B+ | Not a first local target |
| 14B+ / 30B+ models | InternVL 14B, Qwen3-VL 30B+ | Not realistic locally |

Apple Silicon notes:

- OpenMontage already documents MPS behavior in `docs/apple-silicon-mps.md`.
- PyTorch on macOS can use `mps`, but not every model/operator is equally stable.
- `bfloat16` is not supported on MPS; prefer `float16` on MPS or `float32` on CPU.
- Video inputs expand into many image frames/tokens. Test with short clips first.

## Phase 1: Verify The Existing Repo

From the repo root:

```bash
cd /Users/ziqi/Learn/OpenMontage
source .venv/bin/activate
make preflight
make demo-list
```

Optional smoke test:

```bash
make demo
```

Record:

- Did the repo run without dependency errors?
- Was MPS detected where expected?
- Which tools are available from `make preflight`?
- Any missing API keys or local runtime requirements?

## Phase 2: Create A Model Lab

Keep model experiments isolated:

```bash
cd /Users/ziqi/Learn/OpenMontage
mkdir -p model-lab/{inputs,frames,outputs,scripts}
cd model-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision transformers accelerate pillow opencv-python numpy sentencepiece protobuf
```

If a package has Apple Silicon issues, try installing in the repo `.venv`
instead, because OpenMontage may already have compatible versions.

## Phase 3: Prepare A Small Evaluation Set

Use 5-10 clips, each 15-60 seconds:

- talking head or interview
- fast-cut short video
- product demo
- screen recording
- scenic/B-roll footage
- video with visible text for OCR

Store them under:

```text
/Users/ziqi/Learn/OpenMontage/model-lab/inputs/
```

Extract frames at a low rate first:

```bash
cd /Users/ziqi/Learn/OpenMontage/model-lab
mkdir -p frames/sample_01
ffmpeg -i inputs/sample_01.mp4 -vf fps=0.2 frames/sample_01/frame_%04d.jpg
```

For more detailed tests:

```bash
ffmpeg -i inputs/sample_01.mp4 -vf fps=1 frames/sample_01_1fps/frame_%04d.jpg
```

Start with `fps=0.2` so a 60 second clip produces about 12 frames. That is much
more realistic on a 16 GB machine than sending a full video into a VLM.

## Phase 4: Define A Common Output Shape

Every model script should write JSONL so results are easy to diff:

```json
{"video":"sample_01.mp4","frame":"frame_0001.jpg","timestamp_sec":5.0,"model":"florence-2-large","task":"caption","caption":"...","ocr":[],"objects":[],"latency_ms":1200,"device":"mps"}
```

Use one JSON object per analyzed frame.

Recommended output files:

```text
model-lab/outputs/florence2_sample_01.jsonl
model-lab/outputs/siglip2_sample_01.jsonl
model-lab/outputs/moondream_sample_01.jsonl
model-lab/outputs/baseline_openmontage_sample_01.jsonl
```

## Phase 5: Run The Existing OpenMontage Baseline

First compare against the built-in `video_understand` tool rather than guessing
what needs replacement.

Create a tiny script under `model-lab/scripts/run_openmontage_baseline.py` that:

1. Imports `VideoUnderstand` from `tools.analysis.video_understand`.
2. Runs `mode=describe` with `model=clip`.
3. Runs `mode=describe` with `model=blip2` only if memory allows.
4. Saves JSON results under `model-lab/outputs/`.

Manual invocation shape:

```bash
cd /Users/ziqi/Learn/OpenMontage
source .venv/bin/activate
python model-lab/scripts/run_openmontage_baseline.py model-lab/inputs/sample_01.mp4
```

Record:

- Does `clip` produce useful labels or only generic categories?
- Does `blip2` fit in memory?
- How many frames were sampled?
- How long did the run take?

## Phase 6: Evaluate Florence-2 For Frame Understanding

Use Florence-2 for structured per-frame understanding:

- caption
- detailed caption
- OCR
- object/location-style outputs, depending on the model task prompt

Suggested candidates:

- `microsoft/Florence-2-base`
- `microsoft/Florence-2-large`
- `microsoft/Florence-2-large-ft`

Evaluation questions:

- Does it identify the main scene correctly?
- Does it read visible text?
- Does it produce consistent captions across adjacent frames?
- Is output structured enough to become tags/metadata?
- Does it run comfortably on MPS or does it need CPU fallback?

Success threshold:

- Good enough if it gives more useful frame metadata than OpenMontage's current
  CLIP caption proxy and runs on 5-15 frames without memory issues.

Likely integration point:

- Add a new model option to `tools/analysis/video_understand.py`, for example
  `model="florence2"`.

## Phase 7: Evaluate Embedding Models For Retrieval

The retrieval path is separate from captioning. Do not use a chat VLM for this.

Current OpenMontage embedding flow:

- `tools/video/corpus_builder.py` extracts thumbnails.
- `lib/clip_embedder.py` embeds image thumbnails and text tags.
- `tools/video/clip_search.py` ranks clips by similarity.

Candidate models:

- smaller SigLIP2 model first
- MobileCLIP if local speed matters most
- OpenCLIP as a conservative CLIP-family upgrade

Evaluation method:

1. Pick 20-50 frames or thumbnails.
2. Write 10 text queries that should retrieve specific scenes.
3. Embed all frames once.
4. Embed each query.
5. Compute cosine similarity.
6. Inspect top 5 results per query.

Example queries:

```text
a close-up of hands using a laptop
an aerial city shot at night
a person speaking directly to camera
text on screen explaining a dashboard
a product sitting on a clean desk
```

Record:

- Top-1 hit quality
- Top-5 hit quality
- Obvious false positives
- Embedding dimension
- Average ms/image
- Average ms/text query
- Memory use

Success threshold:

- Worth integrating only if retrieval quality improves enough to justify
  changing the 512-d CLIP assumption in downstream code.

Important integration warning:

- `lib/clip_embedder.py` currently returns 512-d normalized vectors. SigLIP2 or
  other models may use a different dimension. If replacing it, update corpus
  metadata and invalidate/rebuild old embedding caches.

## Phase 8: Evaluate A Small VLM Only On Selected Frames

Use a small VLM for higher-level questions, not for full-corpus indexing.

Reasonable local candidates:

- Moondream
- SmolVLM2-2.2B
- Qwen3-VL-2B

Good prompts:

```text
Describe this frame in one sentence.
What visual style does this frame use?
Is there readable text? Return only the text if present.
What kind of video segment would this frame be useful for?
Does this frame look like B-roll, talking head, screen recording, or product demo?
```

Evaluation questions:

- Does it hallucinate?
- Does it follow short JSON prompts?
- Is it much slower than Florence-2?
- Does it add value beyond caption/OCR?

Success threshold:

- Useful only if it answers style/intent questions that Florence-2 does not.
- It should be applied to selected candidate frames, not every frame in every
  downloaded clip.

## Phase 9: Compare Results

Create a simple score table:

| Model | Task | Fits M1 Pro 16 GB | Quality | Speed | Output structure | Integration risk | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OpenMontage CLIP | classify/retrieval | yes | TBD | TBD | medium | none | baseline |
| BLIP-2 | caption | TBD | TBD | TBD | low/medium | none | may be heavy |
| Florence-2-large | caption/OCR | TBD | TBD | TBD | high | low/medium | likely first candidate |
| SigLIP2 small | retrieval | TBD | TBD | TBD | embedding | medium | check vector dim |
| MobileCLIP | retrieval | TBD | TBD | TBD | embedding | medium | speed candidate |
| Moondream | VQA | TBD | TBD | TBD | medium | medium | selected frames only |
| SmolVLM2-2.2B | VQA/video-ish | TBD | TBD | TBD | medium | medium/high | selected frames only |

Use a simple 1-5 score for quality and speed. Do not overfit to one clip.

## Phase 10: Decide What To Integrate

Recommended decision order:

1. If Florence-2 clearly improves captions/OCR, add it as a new
   `video_understand` model option.
2. If SigLIP2/MobileCLIP clearly improves retrieval, create a second embedder
   implementation instead of mutating `lib/clip_embedder.py` blindly.
3. If a small VLM adds useful style/intent reasoning, add it as an optional
   selected-frame analyzer.

Avoid:

- Replacing all CLIP usage with a chat VLM.
- Running VLM analysis over every downloaded frame.
- Committing model caches or downloaded weights.
- Mixing old CLIP vectors and new embedding vectors in the same corpus.

## Suggested Integration Shape

For frame understanding:

```text
tools/analysis/video_understand.py
  model enum: clip | blip2 | llava | florence2 | moondream
```

For retrieval:

```text
lib/clip_embedder.py             # keep current behavior
lib/vision_embedder.py           # new provider-style embedder
```

Potential provider config:

```yaml
vision_embedding:
  provider: clip
  model_id: openai/clip-vit-base-patch32

vision_understand:
  provider: florence2
  model_id: microsoft/Florence-2-large
```

Keep backward compatibility with existing corpora by storing model provenance:

```json
{
  "embedding_model_id": "openai/clip-vit-base-patch32",
  "embedding_dim": 512,
  "embedding_version": "clip-v1"
}
```

## Security And Reliability Notes

- Treat `trust_remote_code=True` as a security-sensitive choice. Only use it for
  model repos you trust and pin the model revision when possible.
- Do not commit local model weights, `.venv`, frame dumps, or output videos.
- Use short clips first; long videos can quietly create hundreds of frames and
  exhaust memory.
- Cache model outputs in JSONL so repeated evaluation does not require rerunning
  expensive inference.
- Pin dependency versions if a model works, because Transformers behavior can
  change across releases.

## Completion Criteria

The evaluation is complete when there is a short recommendation like:

```text
Keep CLIP for now, add Florence-2 as an optional video_understand model.
Do not integrate Qwen/SmolVLM yet; too slow on M1 Pro 16 GB.
Revisit SigLIP2 only after creating a corpus-level retrieval benchmark.
```

or:

```text
Replace CLIP retrieval with SigLIP2-small after updating corpus metadata and
rebuilding embedding caches. Add Florence-2 for OCR/captioning. Use small VLMs
only on top-ranked candidate frames.
```

