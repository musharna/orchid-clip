# orchid-clip

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Model](https://img.shields.io/badge/🤗_Model-orchid--clip--v8-FFD21E)](https://huggingface.co/musharna/orchid-clip-v8)
[![Demo](https://img.shields.io/badge/🤗_Demo-orchid--genus--id-FF9D00)](https://huggingface.co/spaces/musharna/orchid-genus-id)

`orchid-clip-v8` is [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) (ViT-L/14) fine-tuned on orchid (Orchidaceae) photographs, with a sampler that up-weights rare species. This repository holds the inference code, the evaluation and calibration scripts, and the figure generators. The weights are on the Hugging Face Hub.

<p align="center">
  <img src="assets/cover.png" alt="UMAP of orchid-clip-v8 species prototypes, colored by subfamily" width="100%">
</p>

Orchid image data are highly imbalanced: a few cultivated genera account for most public images, while many species have fewer than 30 labeled images in the public sources used here.

- Model: [musharna/orchid-clip-v8](https://huggingface.co/musharna/orchid-clip-v8) (MIT), 768-d image and text embeddings
- Demo: [musharna/orchid-genus-id](https://huggingface.co/spaces/musharna/orchid-genus-id) (upload a photo, get a genus, plus a species when the margin is large enough)
- Project page: [musharna.github.io/projects/OrchidCLIP](https://musharna.github.io/projects/OrchidCLIP/)

## Training data

The model was trained on 1.12M images across 5,124 species (at least 3 images per species, after WCVP synonym merging and a cosine-similarity quality filter), using an inverse-square-root class-frequency sampler.

The photos come from iNaturalist (research-grade), OrchidRoots, Tree of Life / EOL, IOSPE, Kew POWO, the Atlas of Living Australia, Flickr, Wikimedia Commons and the Smithsonian. They are not included in this repository or redistributed, and each keeps its owner's license: roughly 70% CC BY-NC, 13% CC BY or BY-SA, 8% all rights reserved, 8% with no stated license and 2% CC0 (measured on the 1.48M-photo candidate pool before quality filtering). The MIT license below covers the code and weights only. Photographers or site owners who want their photos left out of future training can [open an issue](https://github.com/musharna/orchid-clip/issues).

## Results

**Closed-set benchmark.** Each holdout image is ranked (image to text) against the 547 species present in the holdout. The holdout is the first 4,000 images of a 2% hash-partitioned bucket (`md5(source_id)`). It is not stratified or class-balanced: _Ophrys_ is 2,754 of the 4,000, far above its share of the full bucket.

| model          | top-1 (per image) | top-1 (per genus) | top-5 | genus top-1 |
| -------------- | ----------------- | ----------------- | ----- | ----------- |
| BioCLIP 2      | 0.710             | 0.471             | 0.877 | 0.964       |
| orchid-clip-v8 | 0.911             | 0.844             | 0.986 | 0.991       |

_Corrected 2026-12-22: the BioCLIP 2 numbers here were those of an earlier fine-tune, orchid-clip-v7, by mistake. The v8 numbers have not changed._

The per-genus column averages over the 14 genera with at least 20 holdout images (3,937 of 4,000 images). _Ophrys_ makes up 2,754 of the 4,000 images and has the smallest gap (+12.0 pp), so it dominates the per-image mean but counts once in the per-genus mean. v8 is ahead in all 14 genera; the largest gap, +62.5 pp in _Lepanthes_, is on 40 images.

These gaps are generous to v8. Both models were scored with 7 orchid prompts, and BioCLIP 2 does better with its own training caption, "a photo of {name}."; 422 photos carry a name that WCVP treats as a synonym; and about 2,500 of the 4,000 photos have another photo of the same iNaturalist observation in the training pool. On the 1,488 photos with no shared observation (rebuilt list, accepted names), the gap is +4.3 pp per image (95% interval +1.3 to +7.9) and 0.603 → 0.720 per genus with BioCLIP 2's own caption, and +8.7 pp (+5.1 to +13.8) and 0.525 → 0.725 with OpenAI's 80 CLIP prompts.

**Later photos.** On 1,439 iNaturalist photos posted after training, ranked by similarity to reference photos of 25,284 species, species top-1 is 0.627 for BioCLIP 2 and 0.673 for v8. The [model card](https://huggingface.co/musharna/orchid-clip-v8) has the full table, including names only, where v8 rarely names a species it was not trained on.

## How the demo decides

The Space embeds a photo with two models, orchid-clip-v8 and [orchid-clip-v9cw05](https://huggingface.co/musharna/orchid-clip-v9cw05), and averages their scores. Both models were trained at 224 px; since 2026-12-16 they see the photo, and every reference photo, at 336 × 336 px, with their position embeddings resized and no retraining. It scores each of 25,284 species against three kinds of reference:

- an image centroid, the average of up to 256 of the species' reference photos;
- extra centroids: for 105 species with a known color form, one built from photos of that form, for 2,737 species, one built from photos that show no flower (leaves, buds, seed pods), for 82 species otherwise known only from a herbarium sheet or drawing, one built from photos of the living plant, for 487 species that had 20 or fewer reference photos, one built from the photos added for them on 2026-11-19, for 341 more such species, one built from the photos added for them on 2026-11-20, and for 1,344 species that had fewer than 20, one built from the photos added for them on 2026-12-03. The closest of a species' centroids counts;
- the species' closest single reference photo, out of 572,655 kept in compressed form (of the 572,659 counted here, four files could not be read when the references were embedded again at 336 px; 434,325 of flowers, 117,356 that show no flower, 531 of living plants, added for 170 species that had only a herbarium sheet or drawing, 9,496 added on 2026-11-19 for 487 species that had 20 or fewer reference photos, 1,990 added on 2026-11-20 for 346 more such species, and 8,961 added on 2026-12-03 for 2,150 species that had fewer than 20, from iNaturalist and Wikimedia Commons).

A species' score is the mean of its centroid score and its closest-photo score. The Space shows the top species only if it beats the runner-up by at least a threshold τ and beats the best species of every other genus by at least 0.0400; otherwise it shows only the genus and lists the candidates.

The Space also takes an optional area, where the photo was taken, and marks each listed candidate by whether Kew's World Checklist of Vascular Plants records the species from that area (a country, or a state or province of a large country). When the Space gives only the genus, the candidates recorded from the area are listed first, and the genus shown is that of the best-scoring one of them if it scores within 0.03 of the top candidate; the area never changes the scores or a species name. On 4,607 test photos with a known location for which the Space gave only the genus, listing them first puts the right species first for 66%, up from 56%; with a wrong area it falls to 50%. On 1,110 new photos given only the genus, in a test with its limit set in advance, the area raised the share with the right genus from 83.5% to 87.9%; with a wrong area it was 82.5%. If the Space names a species that the checklist does not record from the chosen area, it says so under the name. Of 7,636 test photos with a known location that were given a species name, 251 would have carried that warning, and 132 of those names were wrong (53%); of the 7,369 names recorded from the photo's area, 237 were wrong (3%). Apart from the genus test, no limit was set for these counts in advance. The area list and its ranges file (`assets/species_areas.json`) are part of the Space's code, not of this repository.

`orchid_clip/references.py` holds this scoring and the loaders for the two extra files; `scripts/build_photo_rows.py` and `scripts/build_form_refs.py` build them, and `scripts/append_photo_rows.py` adds photos to an existing file without changing the rows already in it. Both files must be rebuilt whenever the centroids are. The loaders refuse a file built for another checkpoint or species list, so a stale file stops the demo at startup. The centroid file and these two are too large for the Space's own storage, so they are kept in [musharna/orchid-genus-id-references](https://huggingface.co/datasets/musharna/orchid-genus-id-references). The Space's `assets/model.json` names one commit of that repo and a sha256 for each file, and `resolve_assets` downloads them at startup and refuses any file whose hash differs. (`app.py` and `infer.py` here are an earlier version that ranks against text embeddings of 18,858 species names.)

τ = 0.0118 was chosen at 224 px with `risk_coverage_curve` and `select_tau` in `eval/calibrate_genus_abstain.py`, on 5,050 photos of 2,494 species held out of training and of the references. Of the 8,837 held-out photos, 3,773 share an iNaturalist observation with a reference photo and were left out, because a near-copy among the references makes them score too high. Another 14 are of species the demo has no entry for. τ was tuned and scored on the same photos, so the precision and coverage figures are in-sample. These figures are for the 224 px version. The deployed 336 px version uses τ and the other-genus lead scaled by 1.085 (τ = 0.0128), set so that it names the same share of a held-out set; on photos uploaded to iNaturalist from 8 to 14 December 2026, scored once, it put the right species first for 83.6% of 1,330 orchid photos, against 82.1% at 224 px.

| metric (25,284 candidate species)                 | value                |
| ------------------------------------------------- | -------------------- |
| species top-1, no abstain (held-out, n = 5,050)   | 0.78                 |
| genus top-1 (same set)                            | 0.93                 |
| shown-species precision with abstain (in-sample)  | 0.94 at 67% coverage |
| genus top-1 on species with no centroid (n = 243) | 0.65                 |

The second condition, the lead over other genera, was added on 2026-11-10 to cut wrong names on species the demo has no entry for. When a photo is of such a species, the runners-up tend to come from several genera. The threshold was set on half of the species (split by a hash of the species name) and tested once on the other half. There, on 121 photos of species with no entry, the demo named a species, always wrongly, for 23 instead of 45. On 2,474 photos of species it does know, it kept 1,538 of 1,611 right names and dropped 85 of 184 wrong ones, so named species were right 94% of the time instead of 90%, and a species was named for 66% of photos instead of 73%. With τ alone, the figures on all 5,050 photos were 0.90 at 73% coverage.

The non-flower references were added on 2026-11-10. On 3,633 held-out photos that show no flower, scored once after the method and τ were fixed, species top-1 went from 0.61 to 0.79 and genus top-1 from 0.82 to 0.96. Those photos come from the same collection as the references (photos of the same observation were kept apart), so the gain on entirely new photos is probably smaller.

On 1,885 iNaturalist photos of flowers posted from October 31 to November 10, 2026, species top-1 is 0.83, and shown species are right 93% of the time at 75% coverage. These photos were first scored once for the version without non-flower references (0.82, 93% at 73%), so this is their second use.

Before 2026-10-20 the demo's gallery left out about 5,200 species in the tribes Vandeae and Cymbidieae (_Phalaenopsis_, _Vanda_, _Oncidium_, _Cymbidium_ and relatives): the centroid build filtered by subfamily and omitted the legacy name Vandoideae. Adding them raised held-out genus top-1 from 0.80 to 0.92.

## Use it as an embedding

```bash
pip install open_clip_torch huggingface_hub torch pillow
```

```python
import torch, open_clip
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

ckpt = snapshot_download(
    "musharna/orchid-clip-v8"
)  # model_config.json + open_clip_pytorch_model.bin
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained=None
)
state = torch.load(
    f"{ckpt}/open_clip_pytorch_model.bin", map_location="cpu", weights_only=False
)
model.load_state_dict(state["state_dict"])
model.eval()  # weights live under state["state_dict"]

# exif_transpose turns the photo the way its rotation tag says, as the demo does
img = ImageOps.exif_transpose(Image.open("orchid.jpg")).convert("RGB")
img = preprocess(img).unsqueeze(0)
with torch.no_grad():
    feat = model.encode_image(img)
feat = feat / feat.norm(dim=-1, keepdim=True)  # 768-d, L2-normalized
```

The feature can be ranked against species text embeddings or image centroids, or used for retrieval.

## Repository contents

| path                        | contents                                                                                                                                                               |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `orchid_clip/`              | inference package: embedder (`embedder.py`), species abstain (`abstain.py`), genus rollup (`genus.py`)                                                                 |
| `infer.py`, `app.py`        | scoring core and Gradio UI for the earlier text-embedding version of the demo                                                                                          |
| `orchid_clip/images.py`     | `open_upright`: opens an image file with its rotation tag applied, as the demo does for uploads                                                                        |
| `orchid_clip/references.py` | the live demo's extra references: color-form centroids and photo-level scoring (build, load, score)                                                                    |
| `scripts/`                  | `build_photo_rows.py`, `append_photo_rows.py` and `build_form_refs.py` (build the two reference files), `smoke.py` (CI check, with a round trip of the reference code) |
| `eval/`                     | `eval_bioclip_vs_orchid_clip.py` (closed-set and per-genus results), `audit_v7_confusions.py` (confusion pairs), `calibrate_genus_abstain.py` (τ)                      |
| `viz/`                      | Plotly scripts for the project-page figures (risk-coverage, per-genus change, class frequency, prototype UMAP)                                                         |

The `eval/` scripts and `app.py` need an image catalog and embedding assets (`assets/v8_text_embeddings.npz`, `genus_abstain.json`, `taxonomy.json`). These come from the training pipeline, which is not included here, so the scripts show the method but cannot be run end to end from this repository alone. The model weights on the Hub can be used without them.

## Limitations

- All results above are on an iNaturalist-dominated holdout. On other field-photo sources, top-1 drops by 0.10 to 0.11. On herbarium specimens and botanical illustrations (IOSPE, POWO), top-1 falls to 0.14 to 0.19 and genus accuracy to about 0.55. Use the model on field photographs.
- Within-genus species identification is the weak point. Several attempts to improve within-genus species accuracy on the model side did not help; adding photos for rare species did.
- Some sister species (e.g. _Cattleya labiata_ / _trianae_ / _warneri_) are hard to tell apart from photographs. This is a research tool, not a substitute for expert or vouchered identification.

## Citation

```bibtex
@software{orchid_clip_2026,
  author = {Arnold, Jaret},
  title  = {orchid-clip: a BioCLIP 2 fine-tune for orchid identification},
  year   = {2026},
  url    = {https://github.com/musharna/orchid-clip},
  note   = {Model: huggingface.co/musharna/orchid-clip-v8}
}
```

## License

MIT, for code and model. Built on [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) (Imageomics).
