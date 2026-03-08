import pandas as pd
import numpy as np
import os
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix
from tqdm import tqdm

import sys
import shutil
import subprocess
import py7zr

# --- Configuration Constants ---

# Available datasets from Semantic3D
DATASETS = {
    "1": {
        "name": "bildstein_station1_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/bildstein_station1_xyz_intensity_rgb.7z",
        "description": "Bildstein Station 1 (Rural church in Austria) - Training Set"
    },
    "2": {
        "name": "bildstein_station3_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/bildstein_station3_xyz_intensity_rgb.7z",
        "description": "Bildstein Station 3 (Rural church in Austria) - Training Set"
    },
    "3": {
        "name": "bildstein_station5_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/bildstein_station5_xyz_intensity_rgb.7z",
        "description": "Bildstein Station 5 (Rural church in Austria) - Training Set"
    },
    "4": {
        "name": "domfountain_station1_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/domfountain_station1_xyz_intensity_rgb.7z",
        "description": "Domfountain Station 1 (Cathedral in Feldkirch, Urban) - Training Set"
    },
    "5": {
        "name": "domfountain_station2_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/domfountain_station2_xyz_intensity_rgb.7z",
        "description": "Domfountain Station 2 (Cathedral in Feldkirch, Urban) - Training Set"
    },
    "6": {
        "name": "domfountain_station3_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/domfountain_station3_xyz_intensity_rgb.7z",
        "description": "Domfountain Station 3 (Cathedral in Feldkirch, Urban) - Training Set"
    },
    "7": {
        "name": "neugasse_station1_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/neugasse_station1_xyz_intensity_rgb.7z",
        "description": "Neugasse Station 1 (Street in St. Gallen, Urban) - Training Set"
    },
    "8": {
        "name": "sg27_station1_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/sg27_station1_intensity_rgb.7z",
        "description": "SG27 Station 1 (Railroad tracks) - Training Set"
    },
    "9": {
        "name": "sg27_station2_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/sg27_station2_intensity_rgb.7z",
        "description": "SG27 Station 2 (Urban town square) - Training Set"
    },
    "10": {
        "name": "sg27_station4_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/sg27_station4_intensity_rgb.7z",
        "description": "SG27 Station 4 (Rural village) - Training Set"
    },
    "11": {
        "name": "sg27_station5_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/sg27_station5_intensity_rgb.7z",
        "description": "SG27 Station 5 (Suburban crossing)  - Training Set"
    },
    "12": {
        "name": "sg27_station9_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/sg27_station9_intensity_rgb.7z",
        "description": "SG27 Station 9 (Urban soccer field) - Training Set"
    },
    "13": {
        "name": "sg28_station4_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/sg28_station4_intensity_rgb.7z",
        "description": "SG28 Station 4 (Urban town square) - Training Set"
    },
    "14": {
        "name": "untermaederbrunnen_station1_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/untermaederbrunnen_station1_xyz_intensity_rgb.7z",
        "description": "Untermaederbrunnen Station 1 (Fountain in Balgach, Rural) - Training Set"
    },
    "15": {
        "name": "untermaederbrunnen_station3_xyz_intensity_rgb",
        "url": "https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/untermaederbrunnen_station3_xyz_intensity_rgb.7z",
        "description": "Untermaederbrunnen Station 3 (Fountain in Balgach, Rural) - Training Set"
    }
}

# All available classes that can be classified
ALL_CLASSES = ['Building', 'Road', 'Tree', 'Pole', 'Car', 'Pedestrian', 'Wall']

# This is for vizualization only
COLOR_MAP = {
    'Road': [128, 128, 128],            # Gray
    'Building': [255, 0, 0],            # Red
    'Pole': [255, 255, 0],              # Yellow
    'Tree': [0, 255, 0],                # Green
    'Car': [0, 0, 255],                 # Blue
    'Pedestrian': [255, 192, 203],      # Pink
    'Wall': [100, 100, 100],            # Light Gray
    'Unclassified': [200, 200, 200]     # Light Gray
}

CLASSIFICATION_THRESHOLDS = {
    'Road': {
        'min_horizontality': 0.8,  # Ground voxels have normals predominantly along Z-axis (>80%)
    },
    'Building': {
        'min_height': 3.0,
        'min_width_depth': 3.0,
        'min_verticality': 0.8,  # Percentage of vertical normals
    },
    'Pole': {
        'min_height': 2.0,
        'max_width_depth': 0.5,
    },
    'Car': {
        'min_height': 1.0,
        'max_height': 2.0,
        'min_width': 1.5,
        'min_depth': 1.5,
        'max_ground_distance': 0.5,  # Must be near ground
    },
    'Tree': {
        'min_barycenter_height_diff': 0.0,  # Barycenter above geometric center
        'min_green_ratio': 1.1,  # Green channel must be 10% higher than red and blue
    },
    'Pedestrian': {
        'min_height': 1.5,
        'max_height': 2.0,
        'max_width_depth': 0.8,
        'max_ground_distance': 0.3,  # Must be connected to ground
    },
    'Wall': {
        'min_height': 1.5,  # to avoid small objects
        'min_verticality': 0.8,
        'min_width_depth': 1.0,
        'max_ground_distance': 0.3,  # Must be connected to ground
    }
}

# --- Data Loading & Saving ---

def download_file(url, dest_path):
    print(f"Downloading from {url} to {dest_path}...")
    try:
        # Using curl for progress bar
        subprocess.run(["curl", "-o", dest_path, url], check=True)
        print("Download complete.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Download failed: {e}")
        return False
    except FileNotFoundError:
        print("Error: 'curl' command not found. Please install curl.")
        return False

def extract_7z(archive_path, output_dir):
    print(f"Extracting {archive_path} to {output_dir}...")
    try:
        with py7zr.SevenZipFile(archive_path, mode='r') as z:
            names = z.getnames()
            z.extractall(path=output_dir)
        print("Extraction complete.")
        return names
    except Exception as e:
        print(f"Failed to extract: {e}")
        return []

def verify_data(file_path):
    if not os.path.exists(file_path):
        print(f"FAILED: File not found at {file_path}")
        return False

    print(f"Verifying {file_path}...")
    try:
        with open(file_path, 'r') as f:
            # Read first few lines to check format
            for i in range(5):
                line = f.readline()
                if not line:
                    break
                parts = line.strip().split()
                # Expecting 7 columns: X Y Z Intensity R G B
                if len(parts) != 7:
                    print(f"WARNING: Line {i+1} has {len(parts)} columns, expected 7.")
                else:
                    # Check if values are numeric
                    try:
                        [float(x) for x in parts]
                    except ValueError:
                        pass

        print("Verification complete. Header check passed.")
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"File size: {size_mb:.2f} MB")
        return True

    except Exception as e:
        print(f"Error reading file: {e}")
        return False

def ensure_dataset_exists(name):
    "Ensure dataset exists; download if missing. Returns path to .txt."
    if not name: return None
    
    # Find dataset info by name
    info = None
    for k, v in DATASETS.items():
        if v['name'] == name:
            info = v
            break
            
    if not info:
        print(f"Error: Unknown dataset name '{name}'")
        return None

    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    base_name = info["name"]
    archive_name = base_name + ".7z"
    txt_name = base_name + ".txt"
    
    archive_path = os.path.join(data_dir, archive_name)
    txt_path = os.path.join(data_dir, txt_name)

    if os.path.exists(txt_path):
        return txt_path

    print(f"Dataset '{base_name}' missing locally.")
    
    # Check archive
    if not os.path.exists(archive_path):
        if not download_file(info["url"], archive_path):
            return None
    else:
        print(f"Archive found: {archive_name}")

    extracted_files = extract_7z(archive_path, data_dir)
    if extracted_files:
        try:
            os.remove(archive_path)
            print(f"Deleted archive: {archive_name}")
        except OSError as e:
            print(f"Warning: Could not delete archive: {e}")

        # If the expected file was extracted
        if os.path.exists(txt_path):
            return txt_path
            
        # If filename mismatch
        # Find the largest .txt file from extracted list
        candidates = [f for f in extracted_files if f.endswith('.txt') or f.endswith('.asc')]
        
        if candidates:
            # If multiple, picking the one that matches the archive content
            actual_file = candidates[0]
            actual_path = os.path.join(data_dir, actual_file)
            
            if os.path.exists(actual_path):
                print(f"Renaming {actual_file} to {txt_name}...")
                try:
                    os.rename(actual_path, txt_path)
                    return txt_path
                except OSError as e:
                    print(f"Could not rename file: {e}")
                    return actual_path # Return the actual path if rename fails
                    
        print(f"Error: Extracted files do not contain likely data candidates: {extracted_files}")
        return None
    
    return None

def select_dataset_interactive():
    """
    Interactive CLI to select a dataset.
    Lists all available datasets.
    If selected dataset is missing, downloads it.
    PRINTS the final absolute path of the dataset to stdout (last line).
    """
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    print("\nAvailable Semantic3D Datasets:")
    print(f"{'ID':<4} {'Status':<10} {'Name':<40} {'Description'}")
    print("-" * 100)

    for key, info in DATASETS.items():
        txt_path = os.path.join(data_dir, info['name'] + ".txt")
        status = "[Local]" if os.path.exists(txt_path) else "[Remote]"
        print(f"{key:<4} {status:<10} {info['name']:<40} {info['description']}")

    while True:
        default_id = '5'
        choice = input(f"\nSelect dataset ID [default: {default_id}]: ").strip()
        if not choice:
            choice = default_id
            
        if choice.lower() == 'q':
            sys.exit(0) # Exit cleanly

        if choice in DATASETS:
            info = DATASETS[choice]
            txt_path = ensure_dataset_exists(info['name'])
            
            if txt_path:
                print(f"\nSELECTED_DATASET_PATH:{txt_path}")
                return txt_path
            else:
                print("Failed to prepare dataset.")
        else:
            print("Invalid selection.")

def load_point_cloud(file_path, nrows=None):
    """Load point cloud data from file with optimized data types."""
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None
    try:
        dtypes = {
            'x': np.float32, 'y': np.float32, 'z': np.float32,
            'intensity': np.int32, 'r': np.uint8, 'g': np.uint8, 'b': np.uint8
        }
        return pd.read_csv(
            file_path, sep=' ', header=None, names=dtypes.keys(),
            dtype=dtypes, engine='c', nrows=nrows
        )
    except Exception as e:
        print(f"Failed to load: {e}")
        return None

def remove_ground(df, horizontality_threshold=None):
    """
    Remove ground voxels based on surface normal horizontality.
    Ground voxels have normals predominantly along Z-axis (>80% threshold by default).
    Returns non-ground voxels, ground voxels.

    Ground assumed flat and used as object separator. Classification uses
    surface normals perpendicular to ground plane.

    Args:
        df: DataFrame with voxel data including V_nz
        horizontality_threshold: Threshold for ground detection. If None, uses value from CLASSIFICATION_THRESHOLDS['Road']
    """
    if df.empty:
        return df, pd.DataFrame(columns=df.columns)

    # Get threshold from CLASSIFICATION_THRESHOLDS
    if horizontality_threshold is None:
        horizontality_threshold = CLASSIFICATION_THRESHOLDS.get('Road', {}).get('min_horizontality', 0.8)

    is_ground = np.abs(df['V_nz']) > horizontality_threshold

    ground_df = df[is_ground].copy()
    ground_df['class_label'] = 'Road'

    obj_df = df[~is_ground].copy()

    return obj_df, ground_df

def save_dataframe(df, filename, output_dir, max_points=None, simplified_output=False):
    """Save dataframe to CSV with optional column filtering and ordering."""
    if df is None or df.empty: return
    filepath = os.path.join(output_dir, filename)
    if os.path.exists(filepath): return

    print(f"Saving {filename}...")
    try:
        df_save = df.head(max_points) if max_points else df
        cols = df_save.columns.tolist()

        preferred_order = [
            'x', 'y', 'z', 'V_x', 'V_y', 'V_z', 'centroid_x', 'centroid_y', 'centroid_z',
            'r', 'g', 'b', 'V_r', 'V_g', 'V_b', 'mean_r', 'mean_g', 'mean_b',
            'intensity', 'V_I', 'mean_intensity',
            'V_nx', 'V_ny', 'V_nz', 'normal_x', 'normal_y', 'normal_z',
            'segment_id', 'class_label'
        ]

        ordered_cols = [c for c in preferred_order if c in cols]
        ordered_cols.extend([c for c in cols if c not in ordered_cols])
        df_save = df_save[ordered_cols]

        if simplified_output:
            keep_cols = {
                'x','y','z','V_x','V_y','V_z','r','g','b','V_r','V_g','V_b','intensity','V_I',
                'V_nx','V_ny','V_nz','normal_x','normal_y','normal_z','class_label','segment_id'
            }
            df_save = df_save[[c for c in ordered_cols if c in keep_cols]]

        if 'point_indices' in df_save.columns:
            df_save = df_save.drop(columns=['point_indices'])

        df_save.to_csv(filepath, index=False)
        print(f"Saved {len(df_save)} rows.")
    except Exception as e:
        print(f"Error saving {filename}: {e}")

def aggregate_voxels_to_segments(voxels_df):
    """
    Aggregate voxels to segment-level for efficient CloudCompare rendering.

    Each segment is represented by a single point with aggregated properties:
    - Centroid: weighted barycenter based on number of points per voxel
    - Color: mean RGB values
    - Normal: averaged and normalized surface normal
    - Metadata: bounding box dimensions, voxel count

    Args:
        voxels_df: DataFrame with columns V_x, V_y, V_z, V_r, V_g, V_b, V_I,
                   V_nx, V_ny, V_nz, segment_id, class_label, point_indices

    Returns:
        DataFrame with one row per segment containing aggregated features
    """
    if voxels_df is None or voxels_df.empty:
        return pd.DataFrame()

    if 'segment_id' not in voxels_df.columns:
        print("Warning: No segment_id column found. Cannot aggregate.")
        return pd.DataFrame()

    segment_aggregates = []

    for segment_id in tqdm(voxels_df['segment_id'].unique(), desc="Aggregating Segments"):
        seg_voxels = voxels_df[voxels_df['segment_id'] == segment_id]

        # Skip empty segments
        if seg_voxels.empty:
            continue

        # Get class label
        class_label = seg_voxels['class_label'].iloc[0] if 'class_label' in seg_voxels.columns else 'Unclassified'

        # Compute weighted barycenter
        # Weight by number of raw points in each voxel
        if 'point_indices' in seg_voxels.columns:
            weights = seg_voxels['point_indices'].apply(len).values
        else:
            weights = np.ones(len(seg_voxels))

        if np.sum(weights) == 0:
            continue

        centroids = seg_voxels[['V_x', 'V_y', 'V_z']].values
        barycenter = np.average(centroids, axis=0, weights=weights)

        # Compute mean color
        mean_color = seg_voxels[['V_r', 'V_g', 'V_b']].mean().values

        # Compute mean intensity
        mean_intensity = seg_voxels['V_I'].mean() if 'V_I' in seg_voxels.columns else 0

        # Compute dominant normal. averaged normal, normalized
        if all(col in seg_voxels.columns for col in ['V_nx', 'V_ny', 'V_nz']):
            normals = seg_voxels[['V_nx', 'V_ny', 'V_nz']].values
            avg_normal = np.mean(normals, axis=0)
            norm = np.linalg.norm(avg_normal)
            if norm > 0:
                avg_normal = avg_normal / norm
            else:
                avg_normal = np.array([0, 0, 1])  # Default to Z-up
        else:
            avg_normal = np.array([0, 0, 1])

        # Compute bounding box
        if all(col in seg_voxels.columns for col in ['V_sx', 'V_sy', 'V_sz']):
            dims = seg_voxels[['V_sx', 'V_sy', 'V_sz']].values
            min_bound = np.min(centroids - dims/2.0, axis=0)
            max_bound = np.max(centroids + dims/2.0, axis=0)
            bbox_dims = max_bound - min_bound
        else:
            bbox_dims = np.array([0, 0, 0])

        segment_aggregates.append({
            'segment_id': segment_id,
            'class_label': class_label,
            'centroid_x': barycenter[0],
            'centroid_y': barycenter[1],
            'centroid_z': barycenter[2],
            'mean_r': mean_color[0],
            'mean_g': mean_color[1],
            'mean_b': mean_color[2],
            'mean_intensity': mean_intensity,
            'normal_x': avg_normal[0],
            'normal_y': avg_normal[1],
            'normal_z': avg_normal[2],
            'bbox_width': bbox_dims[0],
            'bbox_height': bbox_dims[2],
            'bbox_depth': bbox_dims[1],
            'num_voxels': len(seg_voxels)
        })

    return pd.DataFrame(segment_aggregates)

# --- Voxelization ---

class RNN_Voxelisation:
    """
    r-NN voxelization for point cloud data.

    Reduces data by grouping points into voxels based on Euclidean distance.
    Voxels are cuboids with varying sizes determined by contained points'
    min/max values along each axis to preserve structural profiles.
    """

    def __init__(self, df, radius=0.1):
        self.df = df
        self.radius = radius
        self.points = df[['x', 'y', 'z']].values

    def voxelize(self):
        """
        Perform r-NN voxelization:
        1. Select root point
        2. Find neighbors within radius r (maximum voxel size = 2r)
        3. Assign to voxel and mark as used
        4. Repeat until all points assigned

        Each point belongs to exactly one voxel, preventing over-segmentation.
        """
        n_points = len(self.points)
        visited = np.zeros(n_points, dtype=bool)
        tree = cKDTree(self.points)
        super_voxels = []
        data = self.df[['x', 'y', 'z', 'intensity', 'r', 'g', 'b']].values

        pbar = tqdm(total=n_points, desc="Voxelization")

        indices = np.arange(n_points)
        np.random.shuffle(indices)

        for i in indices:
            if visited[i]: continue

            root_point = self.points[i]
            neighbor_indices = tree.query_ball_point(root_point, self.radius)
            valid_neighbors = [idx for idx in neighbor_indices if not visited[idx]]

            if not valid_neighbors: continue

            visited[valid_neighbors] = True
            pbar.update(len(valid_neighbors))

            subset = data[valid_neighbors]
            points_xyz = subset[:, :3]
            min_bound = np.min(points_xyz, axis=0)
            max_bound = np.max(points_xyz, axis=0)

            geo_center = (min_bound + max_bound) / 2.0
            dims = max_bound - min_bound
            means = np.mean(subset, axis=0)

            # Surface normal via PCA: eigenvector of smallest eigenvalue
            normal = np.array([0, 0, 1])
            if len(subset) >= 3:
                centered = subset[:, :3] - means[:3]
                try:
                    cov = np.cov(centered, rowvar=False)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    normal = eigvecs[:, 0]
                except: pass

            super_voxels.append({
                'V_x': geo_center[0], 'V_y': geo_center[1], 'V_z': geo_center[2],
                'V_I': means[3], 'V_r': means[4], 'V_g': means[5], 'V_b': means[6],
                'V_var_I': np.var(subset[:, 3]),
                'V_var_r': np.var(subset[:, 4]), 'V_var_g': np.var(subset[:, 5]), 'V_var_b': np.var(subset[:, 6]),
                'V_nx': normal[0], 'V_ny': normal[1], 'V_nz': normal[2],
                'V_sx': dims[0], 'V_sy': dims[1], 'V_sz': dims[2],
                'point_indices': np.array(valid_neighbors)
            })

        pbar.close()
        return pd.DataFrame(super_voxels)

# --- Segmentation ---

class LinkChainSegmentation:
    """
    Link-chain segmentation for voxel grouping based on spatial and color similarity.

    Unlike region growing where growing region properties may influence boundaries,
    link-chain considers only adjacent boundary conditions. No specific seed point
    needed, no directional constraints. More adapted to sharp structural changes
    in urban environments.
    """

    def __init__(self, voxels_df, c_D=0.25):
        self.df = voxels_df
        self.c_D = c_D  # Inter-distance constant to handle holes, occlusions
        self.centroids = voxels_df[['V_x', 'V_y', 'V_z']].values
        self.dims = voxels_df[['V_sx', 'V_sy', 'V_sz']].values
        self.rgb = voxels_df[['V_r', 'V_g', 'V_b']].values
        self.rgb_var = voxels_df[['V_var_r', 'V_var_g', 'V_var_b']].values
        self.inte = voxels_df['V_I'].values
        self.inte_var = voxels_df['V_var_I'].values
        self.tree = cKDTree(self.centroids)
        self.adj = None

    def build_adjacency(self):
        """Build adjacency matrix based on spatial and color similarity."""
        n = len(self.centroids)
        adj = lil_matrix((n, n), dtype=bool)

        # Maximum possible adjacent distance: largest voxel diagonal + c_D
        # Voxel diagonal = sqrt(3) * max_dimension, plus safety margin
        max_dim = np.max(self.dims)
        search_radius = np.sqrt(3) * max_dim + self.c_D + 0.1  # Small buffer

        for i in tqdm(range(n), desc="Adjacency"):
            neighbors = self.tree.query_ball_point(self.centroids[i], search_radius)
            for j in neighbors:
                if i != j and self.check_similarity(i, j):
                    adj[i, j] = True
        self.adj = adj.tocsr()

    def check_similarity(self, i, j):
        """
        Check if two voxels are similar based on spatial, color, and intensity criteria.
        - Spatial distance: abs(V_P - V_n) <= (w_D + c_D)
        - Color difference: abs(V_P_RGB - V_n_RGB) <= 3 * sqrt(w_C)
        - Intensity difference: abs(V_P_I - V_n_I) <= 3 * sqrt(w_I)
        """
        dist = np.abs(self.centroids[i] - self.centroids[j])
        w_D = (self.dims[i] + self.dims[j]) / 2.0
        if np.any(dist > (w_D + self.c_D)): return False

        color_diff = np.abs(self.rgb[i] - self.rgb[j])
        color_thresh = 3 * np.sqrt(max(self.rgb_var[i].max(), self.rgb_var[j].max()))
        if np.any(color_diff > color_thresh): return False

        inte_diff = abs(self.inte[i] - self.inte[j])
        inte_thresh = 3 * np.sqrt(max(self.inte_var[i], self.inte_var[j]))
        if inte_diff > inte_thresh: return False

        return True

    def segment_voxels(self):
        """Segment voxels using link-chain method."""
        if self.adj is None:
            self.build_adjacency()

        n = len(self.df)

        # Create principal links with their secondary links
        visited = np.zeros(n, dtype=bool)
        principal_links = []

        for i in tqdm(range(n), desc="Finding Principal Links"):
            if visited[i]:
                continue

            # Specify s-voxel i as a principal link
            principal_idx = i

            # Find all secondary links attached to this principal
            secondary_indices = self.adj[i].nonzero()[1].tolist()
            secondary_indices = [s for s in secondary_indices if not visited[s]]

            # Create the link structure
            link = {
                'principal': principal_idx,
                'secondaries': secondary_indices,
                'all_voxels': [principal_idx] + secondary_indices
            }
            principal_links.append(link)

            # Mark all voxels in this link as visited
            visited[link['all_voxels']] = True

        # Link all principal links to form a chain and remove redundant secondary links.
        # Use union-find to merge principal links that should be connected
        parent = {i: i for i in range(len(principal_links))}

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            root_x, root_y = find(x), find(y)
            if root_x != root_y:
                parent[root_y] = root_x

        # Check if any principal links should be merged
        # Create reverse lookup: voxel_id -> link_id for fast lookup
        voxel_to_link = {}
        for link_idx, link in enumerate(principal_links):
            for voxel_idx in link['all_voxels']:
                voxel_to_link[voxel_idx] = link_idx

        # Two principal links merge if their principal voxels are adjacent
        print("Linking Principal Links...")
        for i in tqdm(range(len(principal_links)), desc="Linking Chains"):
            principal_i = principal_links[i]['principal']
            # Get all neighbors of the principal voxel
            neighbors = self.adj[principal_i].nonzero()[1]

            # Check if any neighbor belongs to a different principal link
            for neighbor_voxel in neighbors:
                j = voxel_to_link.get(neighbor_voxel)
                if j is not None and j != i:
                    union(i, j)

        # Assign final segment IDs
        seg_map = np.full(n, -1, dtype=int)

        for link_idx, link in enumerate(principal_links):
            final_segment_id = find(link_idx)
            for voxel_idx in link['all_voxels']:
                seg_map[voxel_idx] = final_segment_id

        # Relabel segments consecutively
        unique_labels = np.unique(seg_map)
        mapping = {old: new for new, old in enumerate(unique_labels)}

        self.df['segment_id'] = np.array([mapping[s] for s in seg_map])
        return self.df

# --- Classification ---

class SegmentFeatureExtractor:
    """
    Extract geometric and color features from segmented voxels.

    Features include surface normals, geometrical center/barycenter, color, and
    intensity - used for classification via geometrical models and local descriptors.
    """

    def __init__(self, segments, voxels, raw):
        self.segments = segments

    def features(self, sid):
        """Extract features for a single segment ID."""
        sv = self.segments[self.segments['segment_id'] == sid]
        if sv.empty: return None

        sv_centers = sv[['V_x', 'V_y', 'V_z']].values
        sv_dims = sv[['V_sx', 'V_sy', 'V_sz']].values

        min_bound = np.min(sv_centers - sv_dims/2.0, axis=0)
        max_bound = np.max(sv_centers + sv_dims/2.0, axis=0)
        geom_center = (min_bound + max_bound) / 2.0
        bbox_dims = max_bound - min_bound

        weights = sv['point_indices'].apply(len).values
        if np.sum(weights) == 0: return None
        barycenter = np.average(sv_centers, axis=0, weights=weights)

        normals = sv[['V_nx', 'V_ny', 'V_nz']].values
        z_dots = np.abs(np.dot(normals, [0, 0, 1]))

        return {
            'segment_id': sid,
            'num_voxels': len(sv),
            'bbox_height': bbox_dims[2], 'bbox_width': bbox_dims[0], 'bbox_depth': bbox_dims[1],
            'pct_horizontal': np.mean(z_dots > 0.8),  # For ground classification
            'pct_vertical': np.mean(z_dots < 0.2),    # For building facades
            'barycenter_height_diff': barycenter[2] - geom_center[2],  # For trees/vegetation
            'geom_center_z': geom_center[2],
            'bbox_min_z': min_bound[2],  # Bottom of bounding box. For ground-level objects
            'mean_r': sv['V_r'].mean(), 'mean_g': sv['V_g'].mean(), 'mean_b': sv['V_b'].mean(),
            'mean_intensity': sv['V_I'].mean()
        }

class GeometricClassifier:
    """
    Rule-based geometric classifier for urban objects.

    Simple classification method sufficient when objects are distinctly different
    and correctly segmented. Uses geometrical shape descriptors: pedestrians/poles
    are long and thin, cars/vegetation are broad and short, roads are flat planes,
    buildings are large vertical blocks.
    """

    def __init__(self, segments, voxels, raw, active_classes, thresholds=None, ground_level=None):
        self.segments = segments
        self.extractor = SegmentFeatureExtractor(segments, voxels, raw)
        self.classes = active_classes
        self.thresholds = thresholds or {}
        self.ground_level = ground_level  # Estimated ground Z level

    def _matches_class(self, row, class_name):
        """
        Check if a segment matches the criteria for a given class.

        This method generically evaluates all thresholds defined in CLASSIFICATION_THRESHOLDS
        for the given class. Supported threshold types:
        - min_*/max_*: Direct comparisons with row features
        - Special criteria: Custom logic for complex checks
        """
        if class_name not in self.thresholds:
            return False

        th = self.thresholds[class_name]

        # Check basic dimensional thresholds
        if 'min_height' in th and row['bbox_height'] <= th['min_height']:
            return False
        if 'max_height' in th and row['bbox_height'] >= th['max_height']:
            return False
        if 'min_width' in th and row['bbox_width'] <= th['min_width']:
            return False
        if 'max_width' in th and row['bbox_width'] >= th['max_width']:
            return False
        if 'min_depth' in th and row['bbox_depth'] <= th['min_depth']:
            return False
        if 'max_depth' in th and row['bbox_depth'] >= th['max_depth']:
            return False

        # Width/depth combined
        if 'min_width_depth' in th:
            if max(row['bbox_width'], row['bbox_depth']) <= th['min_width_depth']:
                return False
        if 'max_width_depth' in th:
            if max(row['bbox_width'], row['bbox_depth']) >= th['max_width_depth']:
                return False

        # Verticality check
        if 'min_verticality' in th:
            if row['pct_vertical'] <= th['min_verticality']:
                return False

        # Horizontality check
        if 'min_horizontality' in th:
            if row['pct_horizontal'] <= th['min_horizontality']:
                return False

        # Ground distance check
        if 'max_ground_distance' in th:
            height_above_ground = row['bbox_min_z'] - self.ground_level
            if height_above_ground >= th['max_ground_distance']:
                return False

        # Barycenter height difference
        if 'min_barycenter_height_diff' in th:
            if row['barycenter_height_diff'] <= th['min_barycenter_height_diff']:
                return False

        # Green color ratio
        if 'min_green_ratio' in th:
            green_ratio = th['min_green_ratio']
            is_green = (row['mean_g'] > row['mean_r'] * green_ratio) and \
                      (row['mean_g'] > row['mean_b'] * green_ratio)
            if not is_green:
                return False

        # All criteria passed
        return True

    def classify_all_segments(self):
        """Classify all segments using geometric rules."""
        unique_sids = self.segments['segment_id'].unique()
        all_feats = []

        for sid in tqdm(unique_sids, desc="Feature Extraction"):
            if (f := self.extractor.features(sid)):
                all_feats.append(f)

        df_feats = pd.DataFrame(all_feats)
        if df_feats.empty: return df_feats

        # Estimate ground level if not provided using 10th percentile of min Z values
        if self.ground_level is None:
            self.ground_level = df_feats['bbox_min_z'].quantile(0.1)

        df_feats['class_label'] = 'Unclassified'

        unclassified = df_feats['class_label'] == 'Unclassified'

        for idx, row in df_feats[unclassified].iterrows():
            label = 'Unclassified'

            # Try each class in priority order
            for class_name in self.classes:
                if self._matches_class(row, class_name):
                    label = class_name
                    break

            df_feats.at[idx, 'class_label'] = label

        return df_feats
