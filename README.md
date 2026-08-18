# Raster Pixel Grid Generation and Coordinate Mapping System

**Author:** Arya Utkarsh | 2411021060543  
**Course:** Computer Graphics | Raster Graphics

## Overview

This project is a Python-based software frame buffer implementation from scratch. It demonstrates the fundamental concepts of computer graphics, including rasterization algorithms, pixel addressing, and 2D viewing transformations (World $\rightarrow$ NDC $\rightarrow$ Device). The system uses NumPy for the frame buffer backend and Matplotlib solely for rendering the final raster grid to visualize the discrete pixelated nature of the algorithms.

## Features & Implemented Algorithms

1. **Software Frame Buffer (`RasterGrid`)**:
   - Customizable resolution.
   - Clipping (Scissor Test) to restrict drawing.
   - Memory calculation and frame buffer reporting.
2. **Scan Conversion (Rasterization)**:
   - **Lines**: DDA (Digital Differential Analyzer) and Bresenham's Line Algorithm.
   - **Circles**: Midpoint Circle Algorithm (8-way symmetry).
   - **Polygons**: Edge traversal and Scanline Polygon Fill Algorithm.
   - **Fills**: 4-connected Stack-based Boundary Fill.
3. **Coordinate Mapping (`CoordinateMapper`)**:
   - Two-dimensional viewing transformations.
   - Maps Continuous World Coordinates $\rightarrow$ Normalized Device Coordinates (NDC) $\rightarrow$ Discrete Device Pixels.
   - Supports zooming, panning, and inverse mapping (picking).

## Requirements

Ensure you have Python 3.x installed along with the following libraries:

```bash
pip install numpy matplotlib
```

## How to Run

You can run all the demonstrations sequentially, or choose a specific demo to execute.

```bash
# Run all demonstrations
python PixelGenerator.py

# Run a specific demonstration (e.g., Demo 3)
python PixelGenerator.py --demo 3
```

## Demonstrations

The script includes 5 comprehensive demos, each outputting a rendered image (`out1_...` to `out5_...`):

- **Demo 1: Raster Pixel Grid Generation & Addressing** (`out1_pixel_grid.png`)  
  Demonstrates individual pixel addressing, memory mapping, and the visible staircase effect on a low-resolution $16 \times 12$ grid.
- **Demo 2: World $\rightarrow$ NDC $\rightarrow$ Device Coordinate Mapping** (`out2_coordinate_mapping.png`)  
  Draws the same world-space object across two different viewports with different windows, effectively demonstrating zoom and viewport restriction (scissoring).
- **Demo 3: Scan Conversion Algorithms** (`out3_algorithms.png`)  
  A visual comparison between floating-point DDA and integer-based Bresenham line algorithms, alongside midpoint circles and polygon filling.
- **Demo 4: Resolution Comparison** (`out4_resolution.png`)  
  Shows the same geometric shapes rasterized at four different resolutions ($20\times20$, $40\times40$, $80\times80$, $160\times160$) to illustrate pixelation and frame buffer size scaling.
- **Demo 5: Mathematical Function Plotting** (`out5_function_plot.png`)  
  Plots $y = \sin(x)$ and $y = 0.6 \cos(x)$ by mapping real-world trigonometric domains into the discrete frame buffer using the `CoordinateMapper`.

## License
This project was created for educational purposes to demonstrate core Computer Graphics principles.

