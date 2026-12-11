# Glyph Grounding

A visual grounding experiment for a fictional control panel. Given RGB pixels and a command such as “Select the tile north of the mint diamond,” a model must select one of 16 tiles. A paired intervention moves two anchor crops while keeping the command fixed. The exact target moves with the referenced glyph.

![Glyph Grounding report showing the original and intervened RGB panels](docs/demo.png)

Open [the offline browser lab](docs/index.html) from a local checkout. Switch evaluation splits, models, panels, and commands. The canvas highlights the highest-probability tile and the exact target on each image. The standalone report uses the trained reference models’ recorded predictions.

## Reproduce the experiment

Python 3.11 or newer and a compatible PyTorch CPU wheel are sufficient. The checked-in runs used PyTorch 2.14.1+cpu with one CPU thread. Training and evaluation generate the entire dataset locally.

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m glyph_grounding evaluate --checkpoint docs/weights.pt --metrics runs/reference.json --report runs/reference.html
python -m glyph_grounding evaluate --checkpoint docs/replica-weights.pt
python -m glyph_grounding train --seed 1247 --checkpoint runs/trained.pt
python -m glyph_grounding train --seed 2077 --checkpoint runs/replica.pt
python -m unittest discover -s tests -v
```

The reference and replica checkpoints contain all three models. The loader uses `weights_only=True`. Compare the first command’s JSON with [`docs/results.json`](docs/results.json). The [replica summary](docs/replica-results.json) includes the same aggregate metrics and excludes per-example visualizations. Browse the report or run the command below to score the first supplied unseen-pair panel. Add `--swap` to replay the same pixels-with-anchors-moved intervention.

```bash
python -m glyph_grounding predict --checkpoint docs/weights.pt "Select the tile north of the mint diamond."
```

## Compare checkpoints on the same panels

```bash
python -m glyph_grounding evaluate --checkpoint docs/weights.pt --panel-seed 9001 --metrics runs/shared-1247.json
python -m glyph_grounding evaluate --checkpoint docs/replica-weights.pt --panel-seed 9001 --metrics runs/shared-2077.json
```

An explicit panel seed fixes the evaluation scenes independently of the checkpoint's training seed. The JSON records a SHA-256 fingerprint over the ordered RGB crops, queried glyph pairs, and anchor positions for each split. The shared-seed runs above produce matching fingerprints for both splits. To inspect a panel from a custom run with `predict`, pass its `--panel-seed` and `--boards` values.

| Model | Checkpoint 1247 unseen target / swap | Checkpoint 2077 unseen target / swap |
| --- | ---: | ---: |
| Late fusion | 45.7% / 22.7% | 43.6% / 19.6% |
| Spatial fusion, anchor auxiliary | 45.6% / 44.7% | 80.3% / 80.1% |

The swap gap between fitted spatial models persists on the same 1,536 unseen-pair queries. Training initialization and training panels still vary together across the two checkpoints.

## Benchmark construction

- **Images.** Each 32 × 32 RGB panel has a fully occupied 4 × 4 grid of independently jittered 8 × 8 glyphs. Per-tile exposure and pixel noise vary. The model sees row-major RGB crops with known grid alignment. It learns no detector for finding tile boundaries.
- **Commands.** Each panel has two uniquely occurring queried anchor glyphs, placed independently of their attributes at two distinct interior positions. There are eight commands per panel, covering both anchors and all four cardinal directions. The template tokenizer maps color, shape, and direction into three separate vocabularies, then learned embeddings encode them. The exact oracle adds the selected direction offset to the anchor cell.
- **Split.** Training generates 900 panels and allows 12 of the 16 color–shape pairs as queried anchors. The other four pairs are reserved for the unseen-anchor test. All colors and shapes occur in training, and either split can render held-out pairs as unqueried distractors. The independently generated seen-anchor and unseen-anchor sets each contain 192 panels and 1,536 commands. Separate generator seeds prevent panel reuse.
- **Paired intervention.** Swap the complete RGB crops of the two named anchors. The other 14 crops stay pixel-identical. Keep the text fixed and recompute the oracle target. A strict swap success requires the prediction to select the exact original tile and the exact moved tile. A text-only strategy can reach 25% marginal target accuracy from the four uniformly distributed eligible anchor positions. Its strict swap score is zero because each paired target changes while its input is constant.

## Models and objective

Every arm uses a shared-across-tiles CNN with a 24-dimensional output per crop and 16-dimensional learned word embeddings. All arms see identical minibatch schedules within a run. Each model trains for 300 AdamW updates at learning rate 0.004, with 32 sampled panels per update and four distinct queries per sampled panel.

| Arm | Target head | Training terms | Parameters |
| --- | --- | --- | ---: |
| Late fusion | Flatten all 16 position-ordered visual vectors, concatenate the command vector, and predict tile scores with an MLP | Tile NLL + 0.4 × anchor cross-entropy | 34,888 |
| Spatial fusion, target only | Marginalize learned spatial relation scores over possible anchors | Tile NLL | 6,792 |
| Spatial fusion, anchor auxiliary | Same marginalization and initialization as the target-only arm | Tile NLL + 0.4 × anchor cross-entropy | 6,792 |

Each candidate anchor receives a color-key and shape-key dot product against the corresponding word embeddings. The spatial head maps the direction embedding to 49 learned logits indexed by the relative row and column offset between candidate tiles. Softmax normalizes the directional scores across 16 target tiles for each possible anchor. The resulting model is

```text
p(anchor | RGB, color, shape) = softmax(anchor score)
p(tile | anchor, direction)   = softmax(learned offset score)
p(tile | RGB, command)       = sum_anchor p(anchor | RGB, color, shape) * p(tile | anchor, direction)
```

Training evaluates the sum in log space with `logsumexp`. Direction-to-offset mapping is learned. The optional anchor loss uses an oracle label only during training. The late baseline also learns an anchor head from the same supervision, while its flat target head reads visual and language features directly. The two spatial arms isolate the effect of the auxiliary label without changing architecture or initialization. The architecture comparison preserves equal inputs, sampled examples, losses, and training updates, with different parameter counts.

## Measured results

The reference run used seed 1247 and completed all three training arms in 16.2 seconds on the reference CPU. Benchmark scores are based on test panels generated after training.

| Reference model | Seen targets | Unseen targets | Unseen anchor accuracy | Unseen swap fidelity | Unseen target with oracle anchor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Late fusion | 87.4% | 43.1% | 30.5% | 19.3% | — |
| Spatial fusion, target only | 29.9% | 26.2% | 3.6% | 1.2% | 0.0% |
| Spatial fusion, anchor auxiliary | 100.0% | 45.5% | 39.8% | 44.7% | 100.0% |

| Model | Seed 1247 unseen target / swap | Seed 2077 unseen target / swap |
| --- | ---: | ---: |
| Late fusion | 43.1% / 19.3% | 44.9% / 22.4% |
| Spatial fusion, target only | 26.2% / 1.2% | 27.0% / 2.3% |
| Spatial fusion, anchor auxiliary | 45.5% / 44.7% | 79.7% / 79.2% |

With a true anchor supplied at evaluation, the auxiliary model’s learned directional head reached 1,536/1,536 on unseen pairs at the reference seed. Its end-to-end score of 699/1,536 localizes the main failure to appearance grounding on the unseen color–shape pairings. The target-only model scored 0/1,536 under the same oracle intervention. Its internal attention and relative offset scores jointly optimize end-to-end likelihood, and a correct latent anchor has no training constraint in that arm.

The strict image-swap advantage was 25.4 percentage points at seed 1247 and 56.8 points at seed 2077. Generalization varied substantially across seeds. In the reference run, late fusion had slightly lower unseen target NLL and higher joint accuracy on commands pointing from different anchors in the same direction. `results.json` retains these outcomes, per-direction counts, whole-panel exact scores, and the paired intervention results.

The test sets measure held-out queried attribute combinations on a particular procedural renderer. The model assumes complete grids, exact tile crops, two designated unique anchors, and four cardinal instructions. The two-seed comparison is descriptive and uses different initialization, training panels, and test panels for each seed. Commands from the same panel are correlated.

## Research

- CLEVR uses controlled scenes to study language-driven visual reasoning and novel attribute combinations. [Johnson et al., CVPR 2017](https://arxiv.org/abs/1612.06890)
- MAttNet separates the subject, location, and relation components of a referring expression. Glyph Grounding uses typed command slots with a learned relative-position head. [Yu et al., CVPR 2018](https://arxiv.org/abs/1801.08186)
- Winoground motivates joint scoring on matched image–text interventions. The evaluation here pairs exact target predictions before and after a two-crop RGB swap. [Thrush et al., CVPR 2022](https://arxiv.org/abs/2204.03162)
