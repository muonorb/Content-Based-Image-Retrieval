/*
  CS 5330 Project 2 - Content-based Image Retrieval
  features.cpp

  Implementation of the feature extraction functions.
*/

#include "features.h"
#include <algorithm>   // std::min
#include <cmath>       // std::sqrt, std::atan2

/* ------------------------------------------------------------------ */
/* Task 1: Baseline - center 7x7 square                                */
/* ------------------------------------------------------------------ */
int baselineFeature(cv::Mat &img, std::vector<float> &feat) {
    feat.clear();

    // image too small to hold a 7x7 block
    if (img.rows < 7 || img.cols < 7) return -1;

    // center pixel (integer division, e.g. 480 rows -> row 240)
    int cr = img.rows / 2;
    int cc = img.cols / 2;

    // walk 3 pixels on each side of the center -> rows cr-3..cr+3, cols cc-3..cc+3
    for (int i = cr - 3; i <= cr + 3; i++) {
        const cv::Vec3b *row = img.ptr<cv::Vec3b>(i);   // pointer to row i (fast access)
        for (int j = cc - 3; j <= cc + 3; j++) {
            // OpenCV stores each pixel as B, G, R - keep all three raw values
            feat.push_back(row[j][0]);
            feat.push_back(row[j][1]);
            feat.push_back(row[j][2]);
        }
    }
    return 0;   // feat now holds 147 values
}

/* ------------------------------------------------------------------ */
/* Task 2: rg chromaticity histogram                                   */
/* ------------------------------------------------------------------ */
/*
  r = R / (R+G+B), g = G / (R+G+B)
  Chromaticity removes brightness, so a dark red and a bright red land in
  the same bin. Only r and g are needed because b = 1 - r - g.
*/
int rgHistFeature(cv::Mat &img, std::vector<float> &feat) {
    const int bins = 16;
    feat.assign(bins * bins, 0.0f);   // 16 x 16 histogram stored flat, all zeros

    for (int i = 0; i < img.rows; i++) {
        const cv::Vec3b *row = img.ptr<cv::Vec3b>(i);
        for (int j = 0; j < img.cols; j++) {
            float B = row[j][0], G = row[j][1], R = row[j][2];
            float sum = R + G + B;

            // pure black pixel: no color info, so treat it as neutral gray
            // (also avoids dividing by zero)
            float r = (sum > 0) ? R / sum : 1.0f / 3.0f;
            float g = (sum > 0) ? G / sum : 1.0f / 3.0f;

            // r, g are in [0, 1] -> bin index 0..15
            // (each bin covers 1/16 of the range; r = 1.0 would give 16,
            //  so clamp it into the last bin)
            int rIdx = std::min((int)(r * bins), bins - 1);
            int gIdx = std::min((int)(g * bins), bins - 1);

            // 2D bin (rIdx, gIdx) stored at position rIdx * 16 + gIdx
            feat[rIdx * bins + gIdx] += 1.0f;
        }
    }

    // We keep the RAW COUNTS here (not normalized). csv_util saves values with
    // only 4 decimals, which would round off small normalized bins and break
    // the "self-distance = 0" check. Counts are whole numbers, so they are
    // saved exactly. Normalizing happens inside histIntersectionDistance().
    return 0;   // feat now holds 256 values
}

/* ------------------------------------------------------------------ */
/* Helper: 3D RGB histogram of one rectangular region                  */
/* ------------------------------------------------------------------ */
/*
  Counts the pixels inside 'region' into bins x bins x bins RGB buckets
  and appends the counts to the end of 'feat'.
  With bins = 8, each channel (0..255) is split into 8 ranges of 32 values,
  giving 8 * 8 * 8 = 512 buckets.
  Raw counts are kept (same reason as Task 2: exact values in the CSV).
  Used by Task 3 (top / bottom halves) and reusable for Task 4.
*/
static void rgbHistogram(cv::Mat &img, cv::Rect region, int bins, std::vector<float> &feat) {
    std::vector<float> hist(bins * bins * bins, 0.0f);   // all buckets start at 0

    for (int i = region.y; i < region.y + region.height; i++) {
        const cv::Vec3b *row = img.ptr<cv::Vec3b>(i);
        for (int j = region.x; j < region.x + region.width; j++) {
            // OpenCV pixel order is B, G, R
            int b = row[j][0], g = row[j][1], r = row[j][2];

            // value 0..255 -> bucket 0..bins-1 (for 8 bins: divide by 32)
            int rb = r * bins / 256;
            int gb = g * bins / 256;
            int bb = b * bins / 256;

            // 3D bucket (rb, gb, bb) stored flat at one position
            hist[(rb * bins + gb) * bins + bb] += 1.0f;
        }
    }

    // add this region's histogram to the end of the feature vector
    feat.insert(feat.end(), hist.begin(), hist.end());
}

/* ------------------------------------------------------------------ */
/* Task 3: Multi-histogram - top half + bottom half                    */
/* ------------------------------------------------------------------ */
int multiHistFeature(cv::Mat &img, std::vector<float> &feat) {
    feat.clear();
    const int bins = 8;
    int half = img.rows / 2;   // row where the image is split

    // top half:    rows 0 .. half-1        -> feat[0 .. 511]
    rgbHistogram(img, cv::Rect(0, 0, img.cols, half), bins, feat);
    // bottom half: rows half .. last row   -> feat[512 .. 1023]
    rgbHistogram(img, cv::Rect(0, half, img.cols, img.rows - half), bins, feat);

    return 0;   // feat now holds 1024 values: [top 512 | bottom 512]
}

/* ------------------------------------------------------------------ */
/* Task 4: Color + texture                                             */
/* ------------------------------------------------------------------ */
/*
  Color:   whole-image RGB histogram, 8 x 8 x 8 = 512 bins
  Texture: histogram of Sobel gradient magnitude (edge strength), 16 bins
           smooth image (sky, wall)    -> most pixels in the low bins
           busy image (leaves, clutter) -> more pixels in the higher bins
*/
int textureColorFeature(cv::Mat &img, std::vector<float> &feat) {
    feat.clear();

    // ---- color part: feat[0 .. 511] ----
    rgbHistogram(img, cv::Rect(0, 0, img.cols, img.rows), 8, feat);

    // ---- texture part: feat[512 .. 527] ----
    // texture is about brightness changes, so work on a grayscale copy
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    // Sobel filters: sx = change left->right, sy = change top->bottom
    // (CV_32F keeps negative values and avoids overflow)
    cv::Mat sx, sy;
    cv::Sobel(gray, sx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sy, CV_32F, 0, 1, 3);

    // edge strength at every pixel = sqrt(sx^2 + sy^2)
    cv::Mat mag;
    cv::magnitude(sx, sy, mag);

    // largest possible magnitude for a 3x3 Sobel on 0..255 values:
    // each direction can reach 4 * 255 = 1020, so sqrt(1020^2 + 1020^2) ~= 1443.
    // Dividing by this maps every magnitude into the range 0..1 before binning.
    const int bins = 16;
    const float maxMag = 1443.0f;
    std::vector<float> hist(bins, 0.0f);

    for (int i = 0; i < mag.rows; i++) {
        const float *row = mag.ptr<float>(i);
        for (int j = 0; j < mag.cols; j++) {
            int idx = std::min((int)(row[j] / maxMag * bins), bins - 1);   // clamp the top value
            hist[idx] += 1.0f;
        }
    }

    // add the texture histogram after the color histogram
    feat.insert(feat.end(), hist.begin(), hist.end());
    return 0;   // feat now holds 528 values: [color 512 | texture 16]
}

/* ------------------------------------------------------------------ */
/* Extension: Combined feature (Tasks 2 + 3 + 4)                       */
/* ------------------------------------------------------------------ */
/*
  Reuses the three existing feature functions and puts their results one
  after the other in a single vector:

    positions    0 ..  255  -> Task 2: rg chromaticity histogram (256)
    positions  256 .. 1279  -> Task 3: top half 512 + bottom half 512
    positions 1280 .. 1807  -> Task 4: whole-image color 512 + texture 16

  combinedDistance() in distance.cpp relies on these positions.
*/
int combinedFeature(cv::Mat &img, std::vector<float> &feat) {
    std::vector<float> f2, f3, f4;
    if (rgHistFeature(img, f2) != 0)       return -1;
    if (multiHistFeature(img, f3) != 0)    return -1;
    if (textureColorFeature(img, f4) != 0) return -1;

    // join them: [f2 | f3 | f4]
    feat.clear();
    feat.insert(feat.end(), f2.begin(), f2.end());
    feat.insert(feat.end(), f3.begin(), f3.end());
    feat.insert(feat.end(), f4.begin(), f4.end());
    return 0;   // feat now holds 1808 values
}

/* ------------------------------------------------------------------ */
/* Task 7: Custom feature - HOG + HSV color in a spatial grid          */
/* ------------------------------------------------------------------ */
/*
  The image is split into a 4 x 4 grid of cells (by fractions of the width
  and height, so it works for any image size). In every cell we measure:

  1. HOG (shape): which DIRECTION the edges point.
     Sobel gives sx, sy at each pixel. Edge strength = sqrt(sx^2 + sy^2),
     edge direction = atan2(sy, sx), folded into 0..180 degrees (an edge going
     "up" or "down" is the same edge). The 180 degrees are split into 9 bins
     of 20 degrees, and each pixel adds its STRENGTH to its direction bin,
     so strong edges count a lot and flat areas count almost nothing.

  2. HSV color: H = the color itself, S = how vivid it is, V = brightness.
     We count pixels into 8 hue x 4 saturation bins and leave V out, so
     shadows and lighting changes do not matter much.

  Layout of the result (hogHsvDistance() relies on it):
    feat[  0 .. 143]  HOG: cell 0 (9 bins), cell 1 (9 bins), ... cell 15
    feat[144 .. 655]  HSV: cell 0 (32 bins), cell 1 (32 bins), ... cell 15
*/
int hogHsvFeature(cv::Mat &img, std::vector<float> &feat) {
    const int grid    = 4;    // 4 x 4 cells
    const int hogBins = 9;    // 9 directions of 20 degrees
    const int hBins   = 8;    // hue bins
    const int sBins   = 4;    // saturation bins
    const int cells   = grid * grid;

    // ---- prepare the images we need ----
    // grayscale + Sobel for the edges (as in Task 4)
    cv::Mat gray, sx, sy;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Sobel(gray, sx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sy, CV_32F, 0, 1, 3);

    // HSV version of the image; in OpenCV H is 0..179 and S is 0..255
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    std::vector<float> hog(cells * hogBins, 0.0f);
    std::vector<float> col(cells * hBins * sBins, 0.0f);

    // ---- visit every pixel once and add it to its cell's histograms ----
    for (int i = 0; i < img.rows; i++) {
        const float *rx = sx.ptr<float>(i);
        const float *ry = sy.ptr<float>(i);
        const cv::Vec3b *rh = hsv.ptr<cv::Vec3b>(i);
        int cellRow = i * grid / img.rows;             // which grid row (0..3)

        for (int j = 0; j < img.cols; j++) {
            int cellCol = j * grid / img.cols;         // which grid column (0..3)
            int cell = cellRow * grid + cellCol;       // cell number 0..15

            // HOG: edge strength and direction
            float mag = std::sqrt(rx[j] * rx[j] + ry[j] * ry[j]);
            float ang = std::atan2(ry[j], rx[j]) * 180.0f / (float)CV_PI;   // -180..180
            if (ang < 0) ang += 180.0f;                                     // fold to 0..180
            int aBin = std::min((int)(ang / (180.0f / hogBins)), hogBins - 1);
            hog[cell * hogBins + aBin] += mag;

            // HSV: hue and saturation bins (brightness V is ignored)
            int hBin = rh[j][0] * hBins / 180;
            int sBin = rh[j][1] * sBins / 256;
            col[cell * hBins * sBins + hBin * sBins + sBin] += 1.0f;
        }
    }

    // raw sums are kept, as in the other tasks; the distance normalizes them
    feat.clear();
    feat.insert(feat.end(), hog.begin(), hog.end());
    feat.insert(feat.end(), col.begin(), col.end());
    return 0;   // feat now holds 656 values
}

/* ------------------------------------------------------------------ */
/* Extension: random patch sampling (plain and edge-guided)            */
/* ------------------------------------------------------------------ */
/*
  1. Resize to 320 x 240 so a position means the same place in every image.
  2. Smooth with a 5 x 5 uniform (box) kernel: each pixel becomes the
     average of its 25 neighbours, so one noisy pixel does not matter.
  3. Pick 100 points at random with a FIXED seed (same seed = same "random"
     choices every run, so the CSV and the query always agree).
       plain:       every pixel has the same chance
       edge-guided: a pixel's chance is proportional to its Sobel edge
                    strength (+ a small floor so flat images still work),
                    so most points land on objects instead of empty background
  4. Store (x, y, B, G, R) for each point, all scaled to 0..1.
  Because edge-guided points depend on each image's own edges, two images get
  DIFFERENT points; patchSetDistance() in distance.cpp handles that.
*/
static int gPatchSeed = 1;
static int gPatchPoints = 100;

void setPatchSeed(int seed) {
    gPatchSeed = seed;
}

void setPatchPoints(int n) {
    if (n > 0) gPatchPoints = n;
}

int patchFeature(cv::Mat &img, std::vector<float> &feat, bool edgeGuided) {
    const int W = 320, H = 240;   // common size for every image
    const int numPoints = gPatchPoints;
    const int border = 2;         // keep the 5 x 5 patch inside the image

    // ---- 1 + 2: resize and apply the 5 x 5 uniform kernel ----
    cv::Mat small, smooth;
    cv::resize(img, small, cv::Size(W, H), 0, 0, cv::INTER_AREA);
    cv::blur(small, smooth, cv::Size(5, 5));

    // ---- chance of each pixel being picked ----
    // edge strength from Sobel (as in Task 4), used only for edge-guided sampling
    cv::Mat gray, sx, sy, mag;
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
    cv::Sobel(gray, sx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sy, CV_32F, 0, 1, 3);
    cv::magnitude(sx, sy, mag);
    float floorW = 0.05f * (float)cv::mean(mag)[0] + 1e-3f;   // small chance for every pixel

    // running total of the chances, pixel by pixel (the "lottery tickets")
    std::vector<float> cum;
    std::vector<cv::Point> pos;
    float total = 0.0f;
    for (int i = border; i < H - border; i++) {
        const float *rm = mag.ptr<float>(i);
        for (int j = border; j < W - border; j++) {
            total += edgeGuided ? (rm[j] + floorW) : 1.0f;
            cum.push_back(total);
            pos.push_back(cv::Point(j, i));
        }
    }

    // ---- 3: draw the points with a fixed seed ----
    cv::RNG rng((uint64)gPatchSeed);
    feat.clear();
    for (int k = 0; k < numPoints; k++) {
        // a random number in 0..total lands in one pixel's range of tickets;
        // pixels with more tickets (stronger edges) are hit more often
        float r = rng.uniform(0.0f, total);
        size_t idx = std::upper_bound(cum.begin(), cum.end(), r) - cum.begin();
        if (idx >= pos.size()) idx = pos.size() - 1;
        cv::Point p = pos[idx];

        // ---- 4: position and averaged color of this point ----
        cv::Vec3b c = smooth.at<cv::Vec3b>(p.y, p.x);
        feat.push_back((float)p.x / W);
        feat.push_back((float)p.y / H);
        feat.push_back(c[0] / 255.0f);
        feat.push_back(c[1] / 255.0f);
        feat.push_back(c[2] / 255.0f);
    }
    return 0;   // feat now holds numPoints x 5 values (500 for 100 points)
}

/* ------------------------------------------------------------------ */
/* Dispatcher: feature name -> feature function                        */
/* ------------------------------------------------------------------ */
int computeFeature(const std::string &type, cv::Mat &img, std::vector<float> &feat) {
    if (type == "baseline") return baselineFeature(img, feat);
    if (type == "hist")      return rgHistFeature(img, feat);
    if (type == "multihist") return multiHistFeature(img, feat);
    if (type == "texture")   return textureColorFeature(img, feat);
    if (type == "combined")  return combinedFeature(img, feat);
    if (type == "custom")    return hogHsvFeature(img, feat);
    if (type == "patches")     return patchFeature(img, feat, false);
    if (type == "edgepatches") return patchFeature(img, feat, true);
    return -1;   // unknown feature type
}
