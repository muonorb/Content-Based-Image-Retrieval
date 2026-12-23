/*
  CS 5330 Project 2 - Content-based Image Retrieval
  query.cpp

  Program 2 of 2: given a target image, finds the N most similar images
  using the feature CSV made by buildDB.

  Steps:
    1. read all feature vectors from the CSV
    2. get the feature vector of the target image
       (computed from pixels, or looked up in the CSV for "dnn")
    3. compute distance(target, every image)
    4. sort by distance (ascending) and print the top N

  Usage:   ./query <target_image> <feature_type> <features.csv> <N> [--show] [--dir <folder>]
                   [--weights <w2> <w3> <w4>] [--seed N]
    --show         : also opens a window with the target and its top N matches
    --dir <folder> : folder with the database images, used by --show
                     (needed for the ResNet18 CSV, which stores bare file names)
    --weights      : (extension, "combined" only) weights of the Task 2, 3, 4
                     parts, default 1 1 1 (equal)
    --seed N       : (extension, "patches"/"edgepatches") random seed, must be
                     the same one used with buildDB, default 1
                     (the number of points is read from the CSV automatically)
  Examples:
    ./query subjects/pic.0145.jpg baseline baseline.csv 3 --show
    ./query subjects/pic.0893.jpg dnn ResNet18_olym.csv 3 --show --dir Data
    ./query subjects/pic.1072.jpg combined combined.csv 3 --weights 2 1 1
*/

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "features.h"
#include "distance.h"
#include "csv_util/csv_util.h"

namespace fs = std::filesystem;

// one result = an image file and its distance to the target
struct Match {
    std::string file;   // file name only, e.g. pic.0986.jpg (for printing)
    std::string path;   // full path from the CSV, e.g. Data/pic.0986.jpg (for loading)
    float dist;
};

/*
  Shrinks an image to a fixed-size tile and writes a label on a black bar
  at the bottom, so every image in the results window has the same size.
*/
static cv::Mat makeTile(const cv::Mat &img, const std::string &label) {
    const int W = 320, H = 240;   // tile size in pixels
    cv::Mat tile;
    cv::resize(img, tile, cv::Size(W, H));

    // black bar + white text for the label
    cv::rectangle(tile, cv::Rect(0, H - 28, W, 28), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(tile, label, cv::Point(6, H - 9), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    return tile;
}

/*
  Shows the target and its top N matches in one window, as a grid of
  tiles with up to 'perRow' tiles in each row (target is always first).
*/
static void showResults(const cv::Mat &timg, const std::string &targetName,
                        const std::vector<Match> &matches, int N) {
    // build one tile for the target and one for every match
    std::vector<cv::Mat> tiles;
    tiles.push_back(makeTile(timg, "TARGET: " + targetName));
    for (int i = 0; i < N; i++) {
        cv::Mat m = cv::imread(matches[i].path);
        if (m.empty()) continue;   // image file missing, skip it
        char label[128];
        snprintf(label, sizeof(label), "#%d %s  d=%.1f", i + 1, matches[i].file.c_str(),
                 matches[i].dist);
        tiles.push_back(makeTile(m, label));
    }

    // arrange the tiles in rows; pad the last row with black tiles
    // so every row has the same width (hconcat/vconcat need that)
    const int perRow = 4;
    cv::Mat blank = cv::Mat::zeros(tiles[0].size(), tiles[0].type());
    std::vector<cv::Mat> rows;
    for (size_t i = 0; i < tiles.size(); i += perRow) {
        std::vector<cv::Mat> rowTiles;
        for (size_t j = i; j < i + perRow; j++) {
            rowTiles.push_back(j < tiles.size() ? tiles[j] : blank);
        }
        cv::Mat row;
        cv::hconcat(rowTiles, row);
        rows.push_back(row);
    }
    cv::Mat grid;
    cv::vconcat(rows, grid);

    // display and wait for any key press before closing
    cv::imshow("Results (press any key to close)", grid);
    cv::waitKey(0);
    cv::destroyAllWindows();
}

int main(int argc, char *argv[]) {
    // ---- read command line arguments ----
    if (argc < 5) {
        printf("Usage: %s <target_image> <feature_type> <features.csv> <N> [--show] [--dir <folder>]\n",
               argv[0]);
        return -1;
    }
    std::string target  = argv[1];
    std::string type    = argv[2];
    std::string csvFile = argv[3];
    int N               = atoi(argv[4]);

    // optional flags after N, in any order:
    //   --show         open a window with the target and matches
    //   --dir <folder> folder holding the database images (for --show), needed
    //                  when the CSV stores bare names like the ResNet18 CSV does
    //   --weights a b c  weights of Task 2, 3, 4 for the "combined" feature
    bool show = false;
    std::string imageDir;
    for (int i = 5; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--show") show = true;
        else if (arg == "--dir" && i + 1 < argc) imageDir = argv[++i];
        else if (arg == "--weights" && i + 3 < argc) {
            // extension: weights for Task 2, 3, 4 inside the "combined" distance
            float w2 = atof(argv[++i]), w3 = atof(argv[++i]), w4 = atof(argv[++i]);
            setCombinedWeights(w2, w3, w4);
        }
        else if (arg == "--seed" && i + 1 < argc) {
            // extension: random seed for "patches" / "edgepatches" (must match buildDB)
            setPatchSeed(atoi(argv[++i]));
        }
    }

    // compare by file name only, so subjects/pic.0145.jpg == Data/pic.0145.jpg
    std::string targetName = fs::path(target).filename().string();

    // the target image itself (always needed for the --show window)
    cv::Mat timg = cv::imread(target);
    if (timg.empty()) {
        printf("Cannot read target image %s\n", target.c_str());
        return -1;
    }

    // ---- step 1: load the database of feature vectors ----
    std::vector<char *> filenames;              // filled by csv_util
    std::vector<std::vector<float>> data;       // one feature vector per image
    if (read_image_data_csv((char *)csvFile.c_str(), filenames, data, 0) != 0) {
        printf("Cannot read %s\n", csvFile.c_str());
        return -1;
    }

    // extension: the number of sampled points is read from the CSV itself
    // (each point is 5 values, so a row of 1000 values means 200 points),
    // so the target is sampled with the same number of points as the database
    if ((type == "patches" || type == "edgepatches") && !data.empty()) {
        setPatchPoints((int)data[0].size() / 5);
    }

    // ---- step 2: feature vector of the target ----
    std::vector<float> tfeat;
    if (type == "dnn") {
        // Task 5: we cannot run ResNet18 ourselves, so the target's 512 values
        // are looked up in the CSV by file name instead of being computed
        for (size_t i = 0; i < data.size(); i++) {
            if (fs::path(filenames[i]).filename().string() == targetName) {
                tfeat = data[i];
                break;
            }
        }
        if (tfeat.empty()) {
            printf("%s is not in %s\n", targetName.c_str(), csvFile.c_str());
            return -1;
        }
    }
    else if (computeFeature(type, timg, tfeat) != 0) {
        // Tasks 1-4: compute the feature from the image pixels
        printf("Unknown feature type '%s'\n", type.c_str());
        return -1;
    }

    // ---- step 3: distance from the target to every image ----
    std::vector<Match> matches;
    for (size_t i = 0; i < data.size(); i++) {
        if (data[i].size() != tfeat.size()) continue;   // CSV made with a different feature

        float d = computeDistance(type, tfeat, data[i]);
        std::string name = fs::path(filenames[i]).filename().string();

        if (name == targetName) {
            // sanity check required by the assignment: self-distance must be 0
            printf("Self-distance for %s = %f\n", name.c_str(), d);
            continue;   // don't list the target as its own match
        }
        // where to load this image from for --show:
        // the --dir folder if given, otherwise the path stored in the CSV
        std::string path = imageDir.empty() ? std::string(filenames[i])
                                            : (fs::path(imageDir) / name).string();
        matches.push_back({name, path, d});
    }

    // ---- step 4: sort ascending (smallest distance = best match) ----
    std::stable_sort(matches.begin(), matches.end(),
                     [](const Match &a, const Match &b) { return a.dist < b.dist; });

    if (N > (int)matches.size()) N = (int)matches.size();
    printf("Top %d matches for %s using '%s':\n", N, targetName.c_str(), type.c_str());
    for (int i = 0; i < N; i++) {
        printf("%2d. %s  (distance %.4f)\n", i + 1, matches[i].file.c_str(), matches[i].dist);
    }

    // ---- optional: show the target and matches as pictures ----
    if (show) showResults(timg, targetName, matches, N);

    // csv_util allocated the filename strings with new[], so free them
    for (char *f : filenames) delete[] f;
    return 0;
}
