/*
  CS 5330 Project 2 - Content-based Image Retrieval
  buildDB.cpp

  Program 1 of 2: computes a feature vector for every image in a directory
  and writes them to a CSV file (one row per image: filename, values...).
  This is the slow part, so we run it once per feature type and reuse the CSV.

  Usage:   ./buildDB <image_dir> <feature_type> <output.csv> [--seed N] [--points N]
    --seed N   : random seed for the "patches" / "edgepatches" features (default 1)
    --points N : number of sampled points for those features (default 100)
  Example: ./buildDB Data baseline baseline.csv
           ./buildDB Data edgepatches edge_s1.csv --seed 1
*/

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "features.h"
#include "csv_util/csv_util.h"

namespace fs = std::filesystem;

int main(int argc, char *argv[]) {
    // ---- 1. read command line arguments ----
    if (argc < 4) {
        printf("Usage: %s <image_dir> <feature_type> <output.csv> [--seed N] [--points N]\n", argv[0]);
        return -1;
    }
    std::string dir     = argv[1];
    std::string type    = argv[2];
    std::string csvFile = argv[3];

    // optional: random seed and number of points for the patch-sampling features
    for (int i = 4; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--seed" && i + 1 < argc)        setPatchSeed(atoi(argv[++i]));
        else if (arg == "--points" && i + 1 < argc) setPatchPoints(atoi(argv[++i]));
    }

    // ---- 2. collect all image file names in the directory ----
    std::vector<std::string> files;
    for (const auto &entry : fs::directory_iterator(dir)) {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);   // ".JPG" -> ".jpg"
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".ppm" || ext == ".tif") {
            files.push_back(entry.path().string());
        }
    }
    // directory order is not guaranteed, so sort to get the same CSV every run
    std::sort(files.begin(), files.end());
    printf("Found %zu images in %s\n", files.size(), dir.c_str());

    // ---- 3. compute features for each image and append a row to the CSV ----
    bool first = true;   // first write clears any old file, the rest append
    int written = 0;
    for (const std::string &path : files) {
        cv::Mat img = cv::imread(path);
        if (img.empty()) {
            printf("Skipping unreadable file %s\n", path.c_str());
            continue;
        }

        std::vector<float> feat;
        if (computeFeature(type, img, feat) != 0) {
            printf("Could not compute '%s' feature for %s\n", type.c_str(), path.c_str());
            continue;
        }

        // csv_util takes plain char* strings, so cast away const
        append_image_data_csv((char *)csvFile.c_str(), (char *)path.c_str(), feat, first ? 1 : 0);
        first = false;
        written++;
    }

    printf("Wrote %d feature vectors (%s) to %s\n", written, type.c_str(), csvFile.c_str());
    return 0;
}
