# Segmentation Based Classification of 3D Urban Point Clouds

## Quick Start

### Installation and Execution

```bash
./run.sh          # Linux/Mac/WSL
# or
./run.bat         # Windows
```

The run script creates a virtual environment, installs dependencies, downloads the dataset if needed, and executes the pipeline.

### My Computer Configuration

The project was developed and tested on a Windows 11 Home system equipped with an AMD Ryzen 7 5800H CPU with Radeon Graphics, 16 GB of RAM, and an Nvidia RTX 3070 Laptop GPU with 8GB VRAM, running Python 3.8. 

### Expected Outputs

After running the pipeline with the default configuration, expect approximately 99% data reduction, transforming over 41 million points into thousands of voxels and tens of segments. The full `domfountain_station2` dataset processes in about 2 minutes, excluding download time, with memory usage peaking during voxelization. The pipeline generates several output files in the `results/` directory, including voxel-level classifications (`classified_voxels_*.csv`), aggregated segment-level results (`segment_level_classification.csv`), and intermediate data (`super_voxels_*.csv`, `ground_voxels_*.csv`, `segmented_voxels_*.csv`). The pipeline detects classes including Building, Road, Tree, Pole, Car, Pedestrian, and Wall.

---

# Implementation

## Overview

The pipeline has five stages:

Data Loading parses raw spatial coordinates and attributes. Voxelisation structures the data into super-voxels using a Radius Nearest Neighbor (r-NN) approach. The Transformation stage computes feature descriptors, including moments and surface normals. Segmentation clusters super-voxels into objects using the Link-Chain Method based on spatial and attribute adjacency. Classification labels the segments as Building, Road, Tree, Pole, Car, Pedestrian, and Wall based on geometric rules.

## Theoretical Framework

The mathematical models driving the implementation are defined below.

### Processing Pipeline

Linear transformation pipeline:

The linear transformation pipeline begins with an input of raw point cloud data consisting of unstructured coordinates. The first intermediate goal is to creating Super-Voxels to structure the data and reduce redundancy from 40 million points to thousands. The second intermediate goal introduces Segments, clustering voxels into physical objects based on similarity. The end goal is to produce Classified Objects by assigning semantic labels, such as Ground or Building, to each segment.

### r-NN Voxelisation

This transforms unstructured point data into manageable units called *Super-Voxels*. The algorithm partitions space adaptively using a bottom-up approach, creating voxels only where data exists. A voxel is defined as the set $N$ of points neighboring a randomly selected seed point $P_{seed}$, such that the distance to the seed is within the fixed radius $r$ of 0.15 m:

$$
N = \{ P_k \in \mathcal{S} \mid \| P_k - P_{seed} \|_2 \le r \}
$$

Here, $N$ represents the subset of neighboring points forming the voxel, while $P_k$ is a candidate point from the global point cloud. $\mathcal{S}$ denotes the set of all unvisited points in the cloud, and $P_{seed}$ is the randomly selected seed point. Once defined, points assigned to set $N$ are removed from the global set $\mathcal{S}$ in a strict partitioning process.

### Spatial Indexing

This optimizes neighbor search speed from linear to logarithmic time using a K-Dimensional Tree. This method recursively bisects the space using axis-aligned hyperplanes. The construction complexity is $\mathcal{O}(N \log N)$, while the average query complexity is optimized to $\mathcal{O}(\log N)$.
  
*   **Visualization**:

    ![KD-Tree Structure](assets/kd_tree_diagram.png)
    
    *Conceptual visualization of space partitioning using a KD-Tree in a 2D space with x and y coordinates.*

### 2.3 Surface Normal Estimation

Extracts geometric features like planar orientation from each super-voxel for classification.

Surface normals are estimated via **Principal Component Analysis** of the voxel's covariance matrix $\mathbf{C}$ to describe local geometry. The process begins with computing the covariance matrix $\mathbf{C}$ representing spatial spread:
   
   $$
   \mathbf{C} = \frac{1}{m-1} \sum (\mathbf{x}_k - \mathbf{\mu}) (\mathbf{x}_k - \mathbf{\mu})^T
   $$

   Where:
   *   $\mathbf{C}$: The $3 \times 3$ covariance matrix representing spatial spread.
   *   $m$: The total number of points within the current voxel.
   *   $\mathbf{x}_k$: The spatial coordinates vector $(x, y, z)$ of the $k$-th point.
   *   $\mathbf{\mu}$: The mean position vector or centroid of the voxel.

**Eigen Decomposition**:

   $$
   \mathbf{C} \mathbf{v} = \lambda \mathbf{v}
   $$

   Where:
   *   $\mathbf{v}$: An eigenvector of the covariance matrix.
   *   $\lambda$: The corresponding scalar eigenvalue.

**Normal Vector**: The eigenvector $\mathbf{v}_{min}$ corresponding to the **smallest eigenvalue** $\lambda_{min}$ represents the surface normal $\vec{n}$.

![PCA](assets/PCA.png)

### 2.4 Link-Chain Segmentation

Groups similar super-voxels into complete physical objects or segments.

Adjacent s-voxels are clustered into coherent segments using a **Link-Chain** strategy.

* **Linkage Criteria**: Two s-voxels $V_i$ and $V_j$ are linked if they satisfy the following thresholds:

  1. **Spatial Proximity**: $$\| V_{i(xyz)} - V_{j(xyz)} \| < D_{th}$$

  2. **Color Similarity**: $$\| V_{i(RGB)} - V_{j(RGB)} \| < C_{th}$$

  3. **Intensity Similarity**: $$| V_{i(I)} - V_{j(I)} | < I_{th}$$

  Where:
  *   $V_i, V_j$: The two adjacent super-voxels being compared.
  *   $D_{th}$: Threshold distance for spatial proximity.
  *   $C_{th}$: Threshold for RGB color difference.
  *   $I_{th}$: Threshold for intensity difference.

* **Chaining**: All voxels that are connected to each other form a single segment.

### 2.5 Geometric Classification

Assigns semantic labels like "Building" to each segment based on its aggregate properties.

Labels are assigned based on geometric descriptors.

* **Ground**: These are identified by large planar segments with normal vectors parallel to the global Z-axis where $\vec{n} \approx [0,0,1]$.

* **Buildings**: These segments are characterized by vertical surfaces where $\vec{n} \cdot \vec{z} \approx 0$.

* **Poles**: These are objects exhibiting high vertical linearity where $\lambda_1 \gg \lambda_2 \approx \lambda_3$.

## 3. Directory Structure

```
.
├── code/
│   ├── main.py
│   └── utils.py
├── data/
├── results/
├── assets/
├── (Annotated) Article.pdf
├── My Notes.pdf
├── report.pdf
├── requirements.txt
├── run.bat
├── run.sh
├── .gitignore
└── README.md
```

## 4. Usage

The `run.sh` script facilitates cross-platform execution. It creates a virtual environment, installs dependencies, downloads the dataset if missing, and executes the pipeline.

### Running on Windows (Command Prompt)
Double-click `run.bat` or run it from the command line:
```cmd
run.bat
```

### Running on Linux/Mac/WSL (Bash)
Execute the script in the terminal:
```bash
./run.sh
```

**Note:**
- If a virtual environment is not present, one will be created automatically.
- If the script is executed from within an active virtual environment, the active python interpreter will be utilized.

## Reproducibility Details

### Random Seeds

To ensure reproducibility, a random seed value of 42 is set in `code/main.py` and utilized in `code/utils.py` for various stochastic processes, including the voxelization process. This ensures deterministic voxel seed selection during r-NN partitioning, preventing scan-line bias while maintaining consistency across different runs.

### Expected Metrics

The following metrics are expected when processing the full domfountain_station2 dataset:

| Metric | Expected Value | Description |
|--------|----------------|-------------|
| Input Points | 41,268,288 | Raw point cloud size |
| Super-Voxels | 160,208 | After r-NN voxelization |
| Ground Voxels | 62,505 | Horizontal surfaces or roads |
| Object Voxels | 97,703 | Non-ground voxels for segmentation |
| Final Segments | 63 | Distinct classified objects |
| Data Reduction | 99.9998% | From 41M points to 63 segments |
| Processing Time | ~2 minutes | End-to-end pipeline execution |

### Verification Steps

To verify successful execution:

1. **Check Results Directory:** Confirm that `results/` contains the following CSV files:
   - `super_voxels_*.csv` representing the voxelization output
   - `ground_voxels_*.csv` containing the separated ground plane
   - `segmented_voxels_*.csv` showing the link-chain clustering
   - `classified_voxels_*.csv` displaying the final classification
   - `segment_level_classification.csv` aggregated for CloudCompare visualization

2. **Inspect Classification Results:** Open `segment_level_classification.csv` and verify:
   - Presence of multiple object classes such as Building, Road, Tree, Pole, Car, Pedestrian, and Wall
   - Reasonable dimensional values for example buildings with a height greater than 3m
   - Total segment count matches expected range

3. **Verify Runtime:** Confirm processing time is within expected range:
   - Full dataset of 41M points taking approximately 2 minutes
   - Subset of 1M points taking less than 1 minute

4. **Memory Check:** Ensure memory usage stayed below available RAM without system swapping

### Configuration Parameters

Default parameters (defined in `code/main.py`):

```python
RANDOM_SEED = 42                    # Reproducibility
VOXEL_RADIUS = 0.15                 # r-NN voxelization radius in meters
C_D = 0.5                           # Link-chain inter-distance constant in meters
MAX_POINTS = None                   # Process entire dataset without sampling
SAVE_INTERMEDIATES = True           # Save outputs at each pipeline stage
SIMPLIFIED = True                   # Use simplified CSV output containing only essential columns
```

These can be overridden via environment variables or by selecting "Configure" when running `run.sh`/`run.bat`.

### Classification Thresholds

All geometric classification thresholds are defined in `code/utils.py` in the `CLASSIFICATION_THRESHOLDS` dictionary:

- **Building:** Height $\geq$ 3m, Width and Depth $\geq$ 3m, more than 80% vertical normals
- **Pole:** Height $\geq$ 2m, Diameter $\leq$ 0.5m
- **Car:** Height $\in [1,2]$m, Width and Depth $\geq$ 1.5m, Near ground at less than 0.5m
- **Tree:** Barycenter above geometric center, Green ratio $\geq$ 1.1
- **Pedestrian:** Height $\in [1.5,2]$m, Thin with diameter $\leq$ 0.8m, Ground-level at less than 0.3m
- **Wall:** Height $\geq$ 1.5m, more than 80% vertical, Connected to ground at less than 0.3m

### Dependencies

All dependencies are pinned in `requirements.txt`:

```
numpy
pandas
scipy
matplotlib
tqdm
py7zr
```

The run scripts automatically install dependencies if missing.