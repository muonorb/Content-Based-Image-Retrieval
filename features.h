/*
  CS 5330 Project 2 - Content-based Image Retrieval
  features.h

  Declarations for the feature extraction functions.
  Every feature function takes an image (BGR, as loaded by cv::imread) and
  fills a flat std::vector<float>, so it fits in one row of a CSV file.
  New feature types for later tasks get added here.
*/

#ifndef FEATURES_H
#define FEATURES_H

#include <string>
#include <vector>
#include "opencv2/opencv.hpp"

// Task 1: the 7x7 block of pixels at the image center, all 3 channels
// -> 7 * 7 * 3 = 147 values
int baselineFeature(cv::Mat &img, std::vector<float> &feat);

// Task 2: whole-image 2D rg-chromaticity histogram, 16 x 16 bins
// (each bin = raw count of pixels; the distance function normalizes them)
// -> 256 values
int rgHistFeature(cv::Mat &img, std::vector<float> &feat);

// Task 3: two 3D RGB histograms (8 x 8 x 8 bins each), one for the top half
// and one for the bottom half of the image (raw counts)
// -> [top 512 | bottom 512] = 1024 values
int multiHistFeature(cv::Mat &img, std::vector<float> &feat);

// Task 4: whole-image 3D RGB histogram (8 x 8 x 8 = 512 bins) followed by a
// histogram of Sobel gradient magnitudes (16 bins), both raw counts
// -> [color 512 | texture 16] = 528 values
int textureColorFeature(cv::Mat &img, std::vector<float> &feat);

// Extension: the Task 2, 3 and 4 features joined into one long vector
// -> [Task 2: 256 | Task 3: 1024 | Task 4: 528] = 1808 values
int combinedFeature(cv::Mat &img, std::vector<float> &feat);

// Task 7 (custom, for bananas): HOG + HSV color in a 4 x 4 spatial grid
//   HOG: per cell, 9-bin histogram of edge directions weighted by edge strength
//   HSV: per cell, 8 (hue) x 4 (saturation) color histogram, brightness ignored
// -> [HOG 16 cells x 9 = 144 | HSV 16 cells x 32 = 512] = 656 values
int hogHsvFeature(cv::Mat &img, std::vector<float> &feat);

// Extension: random patch sampling
// The image is resized to 320 x 240 and smoothed with a 5 x 5 uniform kernel,
// then N points (default 100) are sampled with a fixed random seed. Each point
// stores its position and its averaged color: (x, y, B, G, R), all scaled to 0..1.
//   edgeGuided = false -> every pixel equally likely ("patches")
//   edgeGuided = true  -> pixels with stronger Sobel edges are more likely ("edgepatches")
// -> N points x 5 values (500 for 100 points)
int patchFeature(cv::Mat &img, std::vector<float> &feat, bool edgeGuided);

// Sets the random seed used by patchFeature() (default 1).
// buildDB and query must use the same seed.
void setPatchSeed(int seed);

// Sets how many points patchFeature() samples (default 100).
// buildDB and query must use the same number.
void setPatchPoints(int n);

// Picks the right feature function from its name on the command line
// ("baseline", "hist", "multihist", "texture", "combined", "custom",
//  "patches", "edgepatches"). Returns non-zero if unknown.
int computeFeature(const std::string &type, cv::Mat &img, std::vector<float> &feat);

#endif
