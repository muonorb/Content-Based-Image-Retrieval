# Content-Based Image Retrieval in C++

A content-based image retrieval (CBIR) system written in C++ with OpenCV. Given a target image, it
searches a database of 1,106 photos and returns the most similar ones. It compares several
hand-crafted features (colour histograms, spatial histograms, texture, HOG) with deep ResNet18
embeddings, and includes a custom detector-free search for fire hydrants and a random-patch matching
method.

The workflow is two steps: `buildDB` computes a feature vector for every image and stores it in a CSV
file once, then `query` ranks the database against any target image in milliseconds.

## Results

**One target, every method.** Each row is a different feature/distance pair (left: target, then the
top 3 matches).

![Method comparison for pic.1072](assets/compare_1072.jpg)

**Custom fire-hydrant search** (HOG + HSV colour in a 4x4 spatial grid). Target in red, then the top
five matches: three hydrants of different colours are found from shape and colour alone.

![Hydrant query](assets/hydrant_query.jpg)

**Hydrant retrieval benchmark.** Each of the 15 hydrant images is used as a target, and the score is
how many of its top five matches are also hydrants (maximum 75; random guessing scores about 1).

| Method | Hydrants in top 5 (out of 75) |
|---|:---:|
| ResNet18 embeddings, cosine distance | 39 |
| HOG + HSV spatial grid (custom design) | 11 |
| Edge-guided random patches, 200 points (avg of 5 seeds) | 9.6 |
| Plain random patches, 200 points (avg of 5 seeds) | 5.6 |

The full analysis is in [CS_5330_Project_2_report.pdf](CS_5330_Project_2_report.pdf).

## Features and distance metrics

| Feature type | Description | Distance |
|---|---|---|
| `baseline` | 7x7 centre patch of raw pixels | Sum of squared differences |
| `hist` | 2D rg-chromaticity histogram (16x16 bins) | Histogram intersection |
| `multihist` | Separate 3D RGB histograms (8 bins/channel) for the top and bottom halves | Weighted histogram intersection |
| `texture` | Whole-image RGB histogram + 16-bin Sobel gradient-magnitude histogram | Weighted histogram intersection |
| `dnn` | 512-d ResNet18 embeddings (`ResNet18_olym.csv`) | Cosine distance |
| `custom` | HOG (9 orientation bins) + HSV hue-saturation histograms in a 4x4 grid | Histogram intersection |
| `combined` | `hist` + `multihist` + `texture` with adjustable weights | Weighted sum |
| `patches` | Colour patches at random points (seeded) | Patch distance |
| `edgepatches` | Colour patches at points sampled where Sobel edges are strong | Patch distance |

## Requirements

- C++17 compiler (tested with Apple clang on macOS)
- [OpenCV](https://opencv.org/) 4 or 5 (Homebrew: `brew install opencv`)

## Build

```bash
make          # builds buildDB, query and compare
make clean
```

Run everything from the repository root.

## Usage

```bash
./buildDB <image_dir> <feature_type> <output.csv> [--seed N] [--points N]
./query   <target_image> <feature_type> <features.csv> <N> [--show] [--dir <image_dir>] [--weights w2 w3 w4] [--seed N]
./compare <target_image> [N] [--dir <folder>] [--save <file.jpg>]
```

- `query` prints the target's self-distance (always 0) and the top N matches, smallest distance first.
  `--show` opens a window with the target and its matches (press any key to close).
- `compare` shows the top matches of every method in one window. It needs `hist.csv`, `multihist.csv`
  and `texture.csv` (and optionally `combined.csv`) built first.

### Examples

```bash
# Baseline
./buildDB Data baseline baseline.csv
./query subjects/pic.1016.jpg baseline baseline.csv 3 --show

# Colour histograms
./buildDB Data hist hist.csv
./query subjects/pic.0164.jpg hist hist.csv 3 --show

# Spatial (top/bottom) histograms
./buildDB Data multihist multihist.csv
./query subjects/pic.0274.jpg multihist multihist.csv 3 --show

# Colour + texture
./buildDB Data texture texture.csv
./query subjects/pic.0535.jpg texture texture.csv 3 --show

# ResNet18 embeddings (precomputed, no buildDB step; --dir tells --show where the images are)
./query subjects/pic.0893.jpg dnn ResNet18_olym.csv 3 --show --dir Data

# Compare every method on one image
./compare subjects/pic.1072.jpg

# Fire-hydrant search
./buildDB Data custom custom.csv
./query Data/pic.0893.jpg custom custom.csv 5 --show
./query Data/pic.0893.jpg custom custom.csv 1105 | tail -3   # least similar images

# Combined feature with custom weights (--weights 1 0 0 reproduces `hist` exactly)
./buildDB Data combined combined.csv
./query subjects/pic.1072.jpg combined combined.csv 3 --show --weights 2 1 1

# Edge-guided random patches (use the same --seed for buildDB and query)
./buildDB Data edgepatches edge200.csv --seed 1 --points 200
./query Data/pic.0893.jpg edgepatches edge200.csv 5 --seed 1 --show
```

> **zsh note:** type the three `--weights` numbers directly. If they come from a single shell variable,
> zsh passes them as one argument and they are ignored.

### Random-patch experiment

```bash
bash seed_experiment.sh 200
```

Builds `patches` and `edgepatches` databases with 5 seeds, scores each on the 15 hydrant targets and
measures how stable the top-10 lists are across seeds. Takes about 2 minutes; results go to
`seed_results/points_200/`.

The 15 hydrant images are 0135, 0136, 0141, 0146, 0149, 0161, 0162, 0458, 0487, 0572, 0885, 0893,
0897, 0989 and 0990.

## Dataset

- `Data/`: the image database (1,106 JPEG photos). Photographer credits are in
  [Data/credits.txt](Data/credits.txt).
- `subjects/`: copies of the target images used in the examples above.
- `ResNet18_olym.csv`: precomputed 512-d ResNet18 embeddings for every image in `Data/`.

Generated feature CSVs are not committed; rebuild them with `buildDB`.

## Project structure

```
.
├── features.cpp / features.h   # all feature extractors
├── distance.cpp / distance.h   # SSD, histogram intersection, cosine, combined and patch distances
├── buildDB.cpp                 # computes features for a folder and writes a CSV
├── query.cpp                   # ranks the database against a target image
├── compare.cpp                 # side-by-side view of every method
├── seed_experiment.sh          # random vs edge-guided patch experiment
├── csv_util/                   # CSV read/write helpers
├── Data/                       # image database
├── subjects/                   # example target images
├── ResNet18_olym.csv           # ResNet18 embeddings
├── assets/                     # images used in this README
└── CS_5330_Project_2_report.pdf
```

## Author

Akashdeep Gangatkar Madhusudhan

## Acknowledgements

Built as part of CS 5330 Computer Vision at Northeastern University, working with
**Prof. Bruce A. Maxwell**, who provided the following (his name is kept in the file headers):

- `csv_util/csv_util.cpp` / `csv_util/csv_util.h`: CSV read/write helpers for feature files
- The image database in `Data/` and the ResNet18 embeddings in `ResNet18_olym.csv`
