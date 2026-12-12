# README figures

[Build instructions](../BENCHMARKS.md#reproduce-the-readme-figures) · [Workflow](workflow.svg) · [Performance](performance.svg) · [Alignment](alignment.svg)

## Scope and design

The [drawing script](../scripts/draw_workflow.py) follows one illustrative locus through a paired-end ChIP-seq run. It computes the pileup from the retained fragments. The diagram measures 183 × 67 mm. The SVG, PDF and 300 dpi PNG contain the same drawing.

The [plotting script](../scripts/plot_benchmarks.py) draws the two quantitative figures from the CSV files below. Matplotlib draws each figure on one canvas. It writes editable SVGs for the README and PDF, PNG and 600 dpi TIFF copies for print. All marks represent measurements or simulations. The figures contain no photographic or microscopy images.

The desktop figures span 183 mm, about 830 pixels in the README. At viewport widths up to 640 pixels the README requests stacked panels drawn on an 82 mm canvas. Both layouts use 7 pt text and bold 8 pt panel letters. They share data, units, limits and legends.

| Mark | Meaning |
| --- | --- |
| Filled blue circle, `#006BA5` | nvichip |
| Open vermilion square, `#B04A25` | Bowtie2 for alignment, Bowtie2 with samtools and MACS3 for peaks |
| Grey line | Results from the same input |
| Black dot | Agreement between workflows for one library |

## Performance and peak agreement

[Desktop](performance.svg) measures 183 × 50 mm. [Stacked](performance-mobile.svg) measures 82 × 95 mm. Sizes below give the width and height of each plotting area in mm, excluding labels.

| Panel | Observation | Desktop | Stacked | Data |
| --- | --- | ---: | ---: | --- |
| a | Time to peaks and QC for each mouse library | 38 × 15.5 | 60 × 16 | [Timings](qc-runs.csv), [CPU times](mouse-comparison.csv) |
| b | Base-pair Jaccard for two mouse and four fly libraries | 38 × 12 | 60 × 13 | [Mouse](mouse-comparison.csv), [fly](replicate-checks.csv) |
| c | Peak interval and summit for each of 31 paired-end mouse peaks | 108.5 × 38 | 65 × 31 | [Coordinates](mouse-peak-positions.csv) |

Panel a shows the median and full range of four nvichip runs on a log axis. Each CPU time comes from one run that also wrote alignments and extra QC reports. These speedups describe two libraries on one machine.

Panel b divides the intersection of covered bases by their union. Each fly point compares the same library across workflows. Panel c orders peaks by MACS3 width and measures positions relative to the MACS3 midpoint. Close agreement in coverage can coexist with different boundaries or summits. Agreement alone cannot establish biological accuracy.

## Alignment against known origins

[Desktop](alignment.svg) measures 183 × 33 mm. [Stacked](alignment-mobile.svg) measures 82 × 65 mm.

| Panel | Observation | Desktop | Stacked | Data |
| --- | --- | ---: | ---: | --- |
| a | Correct retained pairs per 100,000 inputs | 71 × 24 | 60 × 24 | [Simulations](pair-origins.csv) |
| b | Incorrect retained pairs per 100,000 inputs | 71.5 × 24 | 60 × 24 | [Simulations](pair-origins.csv) |

Each read length has three simulations. Lines pair the aligners by seed. Both mates must pass MAPQ 30 and match the simulated contig, position and strand to count as correct. Panel a magnifies the range from 83,750 to 86,750 pairs. Panel b includes zero. nvichip retained more correct pairs at both lengths. The decrease in errors was confined to 2×50 bp reads. Both figures report descriptive comparisons without significance tests.

## Layout checks

The blank-area check measures the share of the canvas where a 10 mm or 15 mm square would fit without touching a mark. The targets are 20% and 5%, respectively, with a 30% limit for eligible panels. The initial layouts used the real data. The first assembled figures below kept their dimensions through final export.

| Layout | Height (mm) | 10 mm | 15 mm | Eligible panels | Gaps (mm) |
| --- | ---: | ---: | ---: | --- | --- |
| Original performance | 121 | 59.1% | 40.5% | Unmeasured | Unmeasured |
| Original alignment | 74 | 67.2% | 56.0% | Unmeasured | Unmeasured |
| Initial performance | 58 | 44.4% | 37.9% | c 49.1% | 4.6, 2.5, 1.6 |
| Initial alignment | 40 | 53.9% | 49.1% | a 53.2%, b 45.9% | 2.5 |
| Final performance | 50 | 39.5% | 11.5% | c 45.9% | 2.1, 2.5, 1.6 |
| Final alignment | 33 | 48.3% | 44.2% | None | 2.5 |
| Stacked performance | 95 | 33.6% | 11.4% | c 23.5% | 2.5, 1.8 |
| Stacked alignment | 65 | 47.7% | 37.5% | None | 2.4 |

The figures exceed the blank-area targets inside the axes. We kept the full span of the widest mouse peak and the separation between read lengths. The desktop and stacked versions preserve all measured positions, ranges and paired observations.

We checked the rendered SVGs and PDFs at desktop and phone widths, compared every plotted value across layouts and checked that labels remain selectable. In greyscale, the circle and square distinguish the two methods. In panel c, nvichip is also on the left of each pair. The workflow diagram has a single layout and opens at full size from the README.
