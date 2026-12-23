#!/bin/bash
#
# CS 5330 Project 2 - Extension: random vs edge-guided patch sampling
# seed_experiment.sh
#
# For each sampling type ("patches" = plain random, "edgepatches" = edge-guided)
# and each seed, this script:
#   1. builds the feature CSV with ./buildDB
#   2. queries every hydrant image with ./query and counts how many of its
#      top 5 matches are also hydrants (score out of 15 x 5 = 75)
#   3. saves each top-10 list, then measures how much the top-10 lists of
#      two different seeds overlap (100% = the seed makes no difference)
# All features and matching are done by the C++ programs; this only runs them.
#
# Usage: bash seed_experiment.sh [points]   (run from the Project 2 folder)
#   points : number of sampled points per image (default 100)
# Example: bash seed_experiment.sh 400

POINTS=${1:-100}
SEEDS="1 2 3 4 5"
TYPES="patches edgepatches"
# the 15 hydrant images (the "correct answers")
HYDRANTS="0135 0136 0141 0146 0149 0161 0162 0458 0487 0572 0885 0893 0897 0989 0990"
OUT=seed_results/points_$POINTS     # folder for the CSVs and top-10 lists
mkdir -p $OUT
echo "######## $POINTS points per image ########"

is_hydrant() {              # returns success if $1 (e.g. 0893) is a hydrant
    case " $HYDRANTS " in *" $1 "*) return 0;; esac
    return 1
}

for TYPE in $TYPES; do
    echo "================ $TYPE ================"
    for SEED in $SEEDS; do
        CSV=$OUT/${TYPE}_s$SEED.csv
        ./buildDB Data $TYPE $CSV --seed $SEED --points $POINTS > /dev/null

        SCORE=0
        for H in $HYDRANTS; do
            # top 10 file names (4-digit numbers only), one per line
            ./query Data/pic.$H.jpg $TYPE $CSV 10 --seed $SEED \
                | grep -E "^ *[0-9]+\. " | awk '{print substr($2,5,4)}' \
                > $OUT/${TYPE}_s${SEED}_$H.txt
            # count hydrants in the top 5
            for M in $(head -5 $OUT/${TYPE}_s${SEED}_$H.txt); do
                is_hydrant $M && SCORE=$((SCORE + 1))
            done
        done
        echo "seed $SEED: hydrants in top 5 = $SCORE / 75"
    done

    # ---- stability: overlap of top-10 lists between every pair of seeds ----
    TOTAL=0; PAIRS=0
    for S1 in $SEEDS; do
        for S2 in $SEEDS; do
            [ $S1 -ge $S2 ] && continue          # each pair once
            for H in $HYDRANTS; do
                # number of images that appear in both top-10 lists
                SAME=$(sort $OUT/${TYPE}_s${S1}_$H.txt $OUT/${TYPE}_s${S2}_$H.txt | uniq -d | wc -l)
                TOTAL=$((TOTAL + SAME)); PAIRS=$((PAIRS + 1))
            done
        done
    done
    # average overlap as a percentage of the 10 results
    echo "average top-10 overlap between seeds = $((TOTAL * 10 / PAIRS))%"
done
