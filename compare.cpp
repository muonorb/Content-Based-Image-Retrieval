/*
  CS 5330 Project 2 - Content-based Image Retrieval
  compare.cpp

  Task 6 helper: runs ONE target image through several methods and shows
  all the results in ONE window, one row per method, so they can be
  compared at a glance:

      row 1: Task 2 (hist)       target | match 1 | match 2 | match 3
      row 2: Task 3 (multihist)  target | match 1 | match 2 | match 3
      row 3: Task 4 (texture)    target | match 1 | match 2 | match 3
      row 4: Task 5 (dnn)        target | match 1 | match 2 | match 3
      row 5: Extension combined  target | match 1 | match 2 | match 3

  The feature CSVs must already exist (made by buildDB, plus ResNet18_olym.csv).
  A method whose CSV is missing is skipped.

  Usage:   ./compare <target_image> [N] [--dir <folder>] [--save <file.jpg>]
                     [--weights <w2> <w3> <w4>]
    N              : matches per method (default 3)
    --dir <folder> : folder with the database images (default Data)
    --save <file>  : also save the comparison window as an image (for the report)
    --weights      : weights of Task 2, 3, 4 in the combined row (default 1 1 1)
  Example: ./compare subjects/pic.1072.jpg 3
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

// one method to compare: its feature type, the CSV with its features,
// and the label shown in the window
struct Method {
    std::string type;
    std::string csv;
    std::string label;
};

// one result = an image file name and its distance to the target
struct Match {
    std::string file;
    float dist;
};

/*
  Finds the top N matches for the target using one method.
  Same steps as query.cpp: load CSV, get target feature, distance to all, sort.
  Returns false if something is missing (CSV not found, target not in CSV...).
*/
static bool findMatches(const Method &m, cv::Mat &timg, const std::string &targetName,
                        int N, std::vector<Match> &out) {
    // load the database of feature vectors for this method
    std::vector<char *> filenames;
    std::vector<std::vector<float>> data;
    if (read_image_data_csv((char *)m.csv.c_str(), filenames, data, 0) != 0) return false;

    // target feature: looked up in the CSV for dnn, computed from pixels otherwise
    std::vector<float> tfeat;
    if (m.type == "dnn") {
        for (size_t i = 0; i < data.size(); i++) {
            if (fs::path(filenames[i]).filename().string() == targetName) {
                tfeat = data[i];
                break;
            }
        }
    }
    else {
        computeFeature(m.type, timg, tfeat);
    }

    // distance from the target to every image (skipping the target itself)
    std::vector<Match> all;
    if (!tfeat.empty()) {
        for (size_t i = 0; i < data.size(); i++) {
            if (data[i].size() != tfeat.size()) continue;
            std::string name = fs::path(filenames[i]).filename().string();
            if (name == targetName) continue;
            all.push_back({name, computeDistance(m.type, tfeat, data[i])});
        }
    }

    // csv_util allocated the filename strings with new[], so free them
    for (char *f : filenames) delete[] f;
    if (all.empty()) return false;

    // sort ascending and keep the best N
    std::stable_sort(all.begin(), all.end(),
                     [](const Match &a, const Match &b) { return a.dist < b.dist; });
    if (N > (int)all.size()) N = (int)all.size();
    out.assign(all.begin(), all.begin() + N);
    return true;
}

/*
  Shrinks an image to a fixed-size tile and writes a label on a black bar
  at the bottom, so every image in the window has the same size.
*/
static cv::Mat makeTile(const cv::Mat &img, const std::string &label) {
    const int W = 240, H = 180;   // tile size in pixels
    cv::Mat tile;
    if (img.empty()) tile = cv::Mat::zeros(H, W, CV_8UC3);   // missing image -> black tile
    else cv::resize(img, tile, cv::Size(W, H));

    cv::rectangle(tile, cv::Rect(0, H - 24, W, 24), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(tile, label, cv::Point(5, H - 8), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    return tile;
}

int main(int argc, char *argv[]) {
    // ---- read command line arguments ----
    if (argc < 2) {
        printf("Usage: %s <target_image> [N] [--dir <folder>] [--save <file.jpg>]"
               " [--weights <w2> <w3> <w4>]\n", argv[0]);
        return -1;
    }
    std::string target = argv[1];
    int N = 3;
    std::string imageDir = "Data";
    std::string saveFile;   // optional: also save the window as an image
    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) imageDir = argv[++i];
        else if (arg == "--save" && i + 1 < argc) saveFile = argv[++i];
        else if (arg == "--weights" && i + 3 < argc) {
            // extension: weights of Task 2, 3, 4 inside the "combined" row
            float w2 = atof(argv[++i]), w3 = atof(argv[++i]), w4 = atof(argv[++i]);
            setCombinedWeights(w2, w3, w4);
        }
        else N = atoi(argv[i]);
    }

    cv::Mat timg = cv::imread(target);
    if (timg.empty()) {
        printf("Cannot read target image %s\n", target.c_str());
        return -1;
    }
    std::string targetName = fs::path(target).filename().string();

    // ---- the methods to compare (one row each) ----
    std::vector<Method> methods = {
        {"hist",      "hist.csv",          "Task 2: color"},
        {"multihist", "multihist.csv",     "Task 3: top/bottom"},
        {"texture",   "texture.csv",       "Task 4: texture"},
        {"dnn",       "ResNet18_olym.csv", "Task 5: DNN"},
        {"combined",  "combined.csv",      "Ext: combined 2+3+4"},   // skipped if CSV missing
    };

    // ---- run every method and build one row of tiles per method ----
    std::vector<cv::Mat> rows;
    for (const Method &m : methods) {
        std::vector<Match> matches;
        if (!findMatches(m, timg, targetName, N, matches)) {
            printf("Skipping %s (could not read %s or find the target in it)\n",
                   m.label.c_str(), m.csv.c_str());
            continue;
        }

        // print the results as text too
        printf("%-20s", m.label.c_str());
        for (const Match &x : matches) printf("  %s (%.4f)", x.file.c_str(), x.dist);
        printf("\n");

        // first tile = target labeled with the method name, then the matches
        std::vector<cv::Mat> tiles;
        tiles.push_back(makeTile(timg, m.label));
        for (int i = 0; i < (int)matches.size(); i++) {
            cv::Mat img = cv::imread((fs::path(imageDir) / matches[i].file).string());
            char label[64];
            snprintf(label, sizeof(label), "#%d %s", i + 1, matches[i].file.c_str());
            tiles.push_back(makeTile(img, label));
        }
        // pad short rows with black tiles so all rows have the same width
        while ((int)tiles.size() < N + 1) tiles.push_back(makeTile(cv::Mat(), ""));

        cv::Mat row;
        cv::hconcat(tiles, row);
        rows.push_back(row);
    }
    if (rows.empty()) return -1;

    // ---- stack the rows into one image ----
    cv::Mat grid;
    cv::vconcat(rows, grid);

    // shrink the whole grid if it is too big for a laptop screen
    const int maxW = 1400, maxH = 850;
    double scale = std::min(1.0, std::min((double)maxW / grid.cols, (double)maxH / grid.rows));
    if (scale < 1.0) cv::resize(grid, grid, cv::Size(), scale, scale, cv::INTER_AREA);

    if (!saveFile.empty()) {
        cv::imwrite(saveFile, grid);
        printf("Saved comparison image to %s\n", saveFile.c_str());
    }

    cv::imshow("Compare methods (press any key to close)", grid);
    cv::waitKey(0);
    cv::destroyAllWindows();
    return 0;
}
