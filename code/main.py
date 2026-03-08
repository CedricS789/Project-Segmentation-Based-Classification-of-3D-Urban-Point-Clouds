import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.cm as cm
from utils import load_point_cloud, RNN_Voxelisation, LinkChainSegmentation, GeometricClassifier, save_dataframe, remove_ground, aggregate_voxels_to_segments, ALL_CLASSES, COLOR_MAP, CLASSIFICATION_THRESHOLDS

RANDOM_SEED = 42
VOXEL_RADIUS = float(os.environ.get('VOXEL_RADIUS', '0.15'))
C_D = float(os.environ.get('C_D', '0.5'))
MAX_POINTS = os.environ.get('MAX_POINTS', 'None')
MAX_POINTS = None if MAX_POINTS == 'None' else int(MAX_POINTS)
SAVE_INTERMEDIATES = os.environ.get('SAVE_INTERMEDIATES', 'True') == 'True'
SIMPLIFIED = os.environ.get('SIMPLIFIED', 'True') == 'True'
USED_CLASSES = ['Building', 'Road', 'Tree', 'Pole', 'Car', 'Pedestrian', 'Wall']
DEFAULT_DATASET_NAME = 'domfountain_station2_xyz_intensity_rgb'

def main():
    """Pipeline for 3D point cloud segmentation."""
    print("--- 3D Urban Point Cloud Segmentation ---")

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    print(f"Random seed set to: {RANDOM_SEED}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = os.environ.get('DATASET_PATH', os.path.join(base_dir, "data", f"{DEFAULT_DATASET_NAME}.txt"))

    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)

    print("\nLoading Data...")
    if not os.path.exists(data_path):
        # Check if the filename matches a known dataset name
        basename = os.path.splitext(os.path.basename(data_path))[0]
        from utils import ensure_dataset_exists
        print(f"Dataset not found at {data_path}. Checking if it can be downloaded...")
        
        resolved_path = ensure_dataset_exists(basename)
        if resolved_path:
            data_path = resolved_path
            print(f"Dataset prepared at: {data_path}")
        else:
            print(f"Error: Dataset {data_path} not found and could not be downloaded.")
            return

    raw = load_point_cloud(data_path, nrows=MAX_POINTS)
    if raw is None: return

    print(f"\nVoxelising (r={VOXEL_RADIUS}m)...")
    s_voxels = RNN_Voxelisation(raw, radius=VOXEL_RADIUS).voxelize()
    if SAVE_INTERMEDIATES:
        viz_voxels = s_voxels.copy()
        if not viz_voxels.empty:
            # Assign unique color to each voxel for visualization
            n_voxels = len(viz_voxels)
            voxel_ids = np.arange(n_voxels)
            colors = cm.get_cmap('hsv')(voxel_ids % 256 / 256.0)[:, :3]
            viz_voxels['V_r'], viz_voxels['V_g'], viz_voxels['V_b'] = (colors * 255).astype(np.uint8).T
        save_dataframe(viz_voxels, f"super_voxels_colored_{len(s_voxels)}.csv", out_dir, simplified_output=SIMPLIFIED)
        save_dataframe(s_voxels, f"super_voxels_{len(s_voxels)}.csv", out_dir, simplified_output=SIMPLIFIED)

    print("\nRemoving Ground...")
    obj_voxels, ground_voxels = remove_ground(s_voxels)
    if SAVE_INTERMEDIATES:
        save_dataframe(ground_voxels, f"ground_voxels_{len(ground_voxels)}.csv", out_dir, simplified_output=SIMPLIFIED)

    print(f"\nSegmenting (c_D={C_D}m)...")
    seg_voxels = LinkChainSegmentation(obj_voxels, c_D=C_D).segment_voxels()

    if SAVE_INTERMEDIATES:
        viz = seg_voxels.copy()
        if not viz.empty:
            colors = cm.get_cmap('jet')((viz['segment_id'] % 100) / 100.0)[:, :3]
            viz['V_r'], viz['V_g'], viz['V_b'] = (colors * 255).astype(np.uint8).T
        save_dataframe(seg_voxels, f"segmented_voxels_{len(seg_voxels)}.csv", out_dir, simplified_output=SIMPLIFIED)
        save_dataframe(viz, f"segmented_voxels_colored_{len(viz)}.csv", out_dir, simplified_output=SIMPLIFIED)

    print("\nClassifying...")
    classifier = GeometricClassifier(seg_voxels, s_voxels, raw, active_classes=USED_CLASSES, thresholds=CLASSIFICATION_THRESHOLDS)
    classified_segs = classifier.classify_all_segments()
    classified_segs = classified_segs[classified_segs['class_label'] != 'Unclassified']

    seg_to_class = dict(zip(classified_segs['segment_id'], classified_segs['class_label']))
    res_voxels = seg_voxels[seg_voxels['segment_id'].isin(classified_segs['segment_id'])].copy()
    res_voxels['class_label'] = res_voxels['segment_id'].map(seg_to_class)

    res_voxels = pd.concat([res_voxels, ground_voxels], ignore_index=True)

    if SAVE_INTERMEDIATES:
        save_dataframe(classified_segs, f"classified_segments_stats_{len(classified_segs)}.csv", out_dir)
        viz_cls = res_voxels.copy()
        colors = np.array([COLOR_MAP.get(l, [128,128,128]) for l in viz_cls['class_label']])
        viz_cls['V_r'], viz_cls['V_g'], viz_cls['V_b'] = colors.T
        save_dataframe(viz_cls, f"classified_voxels_colored_{len(viz_cls)}.csv", out_dir, simplified_output=SIMPLIFIED)

    save_dataframe(res_voxels, f"classified_voxels_{len(res_voxels)}.csv", out_dir, simplified_output=SIMPLIFIED)

    # Generate segment-level export for CloudCompare
    print("\nGenerating segment-level export...")
    segment_export = aggregate_voxels_to_segments(res_voxels)
    if not segment_export.empty:
        save_dataframe(segment_export, "segment_level_classification.csv", out_dir, simplified_output=False)
        print(f"Segment-level export created: {len(segment_export)} segments")

    print("Done.")

if __name__ == "__main__":
    main()
