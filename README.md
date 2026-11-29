# Vessel segmentation in liver DSA

Code for segmenting the vessels in a hepatic DSA run. The run is reduced to its minimum-intensity projection (MinIP), four networks segment that image, and a simple rule turns their averaged probability map into a mask. A single frame can be given instead of a run.

On seven test patients the mean Dice is 69.9 % with thresholds chosen on separate validation patients and 71.0 % with thresholds tuned on the other six test patients. Details are under [Test result](#test-result). A short report on the method and results is in [`report.pdf`](report.pdf).

Patient images, labels and trained weights are not part of the repository. The weights are available on request.

## Usage

```
pip install -r requirements.txt

# segment a run (run.npy: frames x 1024 x 1024, 8 or 16 bit) or a single 1024 x 1024 image
python segment.py run.npy mask.npy --weights weights/

# mark more: higher recall and more thin vessels, lower precision
python segment.py run.npy mask.npy --weights weights/ --high 0.9 --low 0.4

# train the two networks of one normalisation (run once with image, once with field)
python train.py --frames images/ --init cerebral_vssnet.pt --normalise image --out weights/
python train.py --frames images/ --init cerebral_vssnet.pt --normalise field --out weights/

# score masks against labels
python evaluate.py results/ runs.csv
```

`segment.py` expects `thin-site.pt`, `anchored.pt`, `thin-site-r.pt` and `anchored-r.pt` in the weights folder. `train.py` expects pairs `NAME.npy` (8-bit image) and `NAME_mask.npy` (boolean label) in the folder given with `--frames`. The image is the MinIP of the run or a single frame, whichever the label was traced on. `--init` is a VSS-Net trained on DIAS, which is not included either. `evaluate.py` expects `NAME_mask.npy` (the predicted mask) and `NAME_label.npy` in the results folder, and a table with the columns `name` and `patient`.

## How it works

The input is a run of 1024 x 1024 frames with dark vessels. For the MinIP every pixel takes the darkest value it has during the run, so all vessels that fill at some point appear in one image. Images stored with 16 bits are mapped to 8 bits (0.5th to 99.5th percentile).

1. Large purely black or white areas (collimator, image border) are treated as outside the exposed field.
2. The image goes through four copies of VSS-Net, the network published with the DIAS benchmark for cerebral DSA (18.5 million parameters, 64 x 64 input windows). The copies differ in their training loss and in whether the input is normalised over the whole image or only inside the exposed field.
3. Each copy sees the image at four sizes (x2, x1, x0.5, x0.25). The maps are scaled back and combined by taking the maximum at each pixel.
4. The four maps are averaged and set to zero outside the exposed field.
5. A tree rule makes the mask. It starts from pixels with a probability of at least 0.95 (start threshold), grows through connected pixels of at least 0.55 (growth threshold), and keeps the largest piece together with the pieces within 20 pixels of it.

One run takes about 40 seconds on an Apple-silicon GPU.

## Training

Each network starts from VSS-Net weights trained on the public cerebral DSA data (DIAS) and is trained on the liver images for 2,800 updates: 1,600 with the standard loss (Dice plus cross-entropy), then 1,200 with the standard loss plus a thin-vessel term.

- `thin-site`: a small term (weight 0.1) that raises the score on the centrelines of thin vessels.
- `anchored`: the Skeleton Recall loss (Kirchhoff et al.) behind the area anchor described under [Findings](#findings).

Training uses random 64 x 64 crops, a batch size of 64 and AdamW with a learning rate of 5e-5 and a weight decay of 0.01. The optimiser is started fresh after 800, 1,600, 2,000 and 2,400 updates. Every label is trained with the image it was traced on, except four older labels (see [Test result](#test-result)). The length of the training, the choice of the four networks and the image sizes were fixed before the test.

## Test result

The data are 40 labelled runs from 21 patients, split by patient into 11 patients (26 runs) for training, 3 (5 runs) for validation and 7 (9 runs) for testing. For 22 runs the label was traced on the MinIP, and the MinIP is the input. For 14 runs it was traced on a single frame, which is then the input. Four older labels were traced on a projection that came with the data. Their input is a single frame of the run, the one the label fits best where there are several. It fits them at least as well as the MinIP.

The test was run once, with networks trained on the 14 training and validation patients (2,800 updates: the first 2,400 on the training patients, the last 400 on the training and validation patients together). Scores are averaged over the runs of a patient first and then over the seven patients.

| Thresholds (start / growth) | Dice (%) | Precision (%) | Recall (%) |
|---|---|---|---|
| 0.9 / 0.4, chosen on the validation patients | 69.9 | 66.0 | 76.5 |
| tuned on the other six test patients | 71.0 | 75.6 | 69.2 |
| 0.95 / 0.55, the default of `segment.py` | 71.6 | 78.7 | 67.7 |

With 0.9 / 0.4 the Dice of a single patient lies between 58 and 75 %, and with only seven patients the mean is uncertain by about 5 points in either direction. Higher thresholds mark less. Precision goes up, recall goes down and fewer thin vessels are found: thin-vessel recall is 52 % with 0.9 / 0.4 and 42 % with the default. The scores of every run are in `evaluation.zip`.

Three things to keep in mind:

- The default thresholds are the pair with the best Dice on the test patients themselves, so the 71.6 % is optimistic. The row above it is the fairer number, because there the thresholds for each patient were chosen on the other six. Its gain of 1.1 points over the first row is not certain (between -1.5 and 3.8).
- The published weights were trained afterwards on all 21 patients with the same schedule. They have no test result of their own, and the default thresholds were chosen with the tested networks. With the default thresholds their masks agree with those of the tested networks at a Dice of 94.5 % on average over the nine test runs (92.1 % with 0.9 / 0.4).
- The test patients were not new to the project. They had been scored in earlier experiments, the MinIP was chosen as input after seeing that it helps on five of them, and the input frame of one test run was picked with the help of its label. The numbers may therefore be somewhat optimistic.

## Findings

### Thin-vessel losses mostly move the operating point

Losses such as clDice and Skeleton Recall are reported to raise the recall of thin vessels, but most of that gain comes from marking more pixels. If every network has to mark as many pixels per image as the one trained with the standard loss, little of the gain is left. On the 20 DIAS test sequences (three seeds), Skeleton Recall raises thin-vessel recall by 18.3 points at the usual threshold but by only 1.6 at equal marked area. For clDice the numbers are 8.7 and 0.9, for the `thin-site` term 14.1 and 4.3. Liver frames show the same pattern for all three losses (nine patients, one seed). On retinal images (STARE) it holds for Skeleton Recall (15.8 points at the usual threshold, 5.4 at equal marked area), while clDice and the `thin-site` term keep most of their gain there. These losses should therefore be compared at equal marked area.

### The area anchor

This is a layer without parameters that sits between the network output and the extra loss during training. It removes the part of the gradient that would raise all outputs of an image together, so the extra loss can no longer be lowered just by marking more pixels. With Skeleton Recall behind the anchor, the cerebral network marks 1.01 times the area of the standard network instead of 1.31 times, gains 2.2 points of thin-vessel recall (1.9 to 2.5) and loses 0.4 points of precision instead of 10.7, at the same Dice. At equal marked area its Dice is 0.36 points higher than with plain Skeleton Recall (0.19 to 0.56). On liver frames the anchor worked the same way (marked area 1.15 instead of 1.84 times, thin-vessel recall +3.2 points, on nine patients with one seed).

## Other files

| Path | |
|---|---|
| `model/` | VSS-Net from the DIAS repository (Apache-2.0 licence) |
| `training/` | the thin-vessel losses and the area anchor |
| `evaluation.zip` | all scores per test run |
| `report.pdf` | short report on the method and results |

## References

- Liu et al., DIAS: A dataset and benchmark for intracranial artery segmentation in DSA sequences, Medical Image Analysis, 2024.
- Kirchhoff et al., Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin Tubular Structures, ECCV 2024.
- Shit et al., clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation, CVPR 2021.
