import pandas as pd
import shutil
import os

# Paths
BASE_DIR = r"c:/Users/tirup/Desktop/capstone/capstone"
SOURCE_IMG_DIR = os.path.join(BASE_DIR, "NewDataset", "preprocessed_images")
CSV_PATH = os.path.join(BASE_DIR, "NewDataset", "full_df.csv")
TARGET_DIR = os.path.join(BASE_DIR, "dataset_hypertension")

# Classes to extract
# N: Normal
# H: Hypertension
# target column logic: [N, D, G, C, A, H, M, O]
# Normal: [1, 0, 0, 0, 0, 0, 0, 0] -> Index 0
# Hypertension: [0, 0, 0, 0, 0, 1, 0, 0] -> Index 5

def prepare_dataset():
    if not os.path.exists(CSV_PATH):
        print(f"Error: CSV file not found at {CSV_PATH}")
        return

    if not os.path.exists(SOURCE_IMG_DIR):
        print(f"Error: Source image directory not found at {SOURCE_IMG_DIR}")
        return

    print("Reading CSV...")
    df = pd.read_csv(CSV_PATH)
    
    # Create target directories
    normal_dir = os.path.join(TARGET_DIR, "Normal")
    hypertension_dir = os.path.join(TARGET_DIR, "Hypertension")
    
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(hypertension_dir, exist_ok=True)
    
    print(f"Created target directories at {TARGET_DIR}")

    normal_count = 0
    hypertension_count = 0
    
    print("Processing images...")
    
    for index, row in df.iterrows():
        # Using 'labels' column which contains lists like ['N'], ['H'], ['D', 'H'] etc.
        # We want strict single label or primary label matching?
        # Let's use the 'target' keywords from 'Diagnostic Keywords' or strict checking.
        # Looking at csv sample:
        # labels ['N'] -> Normal
        # labels ['H'] -> Hypertension
        
        # Safe string check on labels
        labels = str(row['labels'])
        filename_left = str(row['Left-Fundus'])
        filename_right = str(row['Right-Fundus'])
        
        # Determine label
        is_normal = 'N' in labels and 'H' not in labels and 'D' not in labels # Strict Normal to avoid noise
        is_hypertension = 'H' in labels
        
        # We need to find which specific file corresponds to the label or if both do.
        # The CSV has 'filename' column which seems to be the representative image?
        # Let's look at the CSV snippet again. 
        # Line 2: 0_right.jpg, labels ['N']
        # Line 21: 23_right.jpg, labels ['H']
        
        # It seems the dataset row often targets specific eye logic, OR specific 'filename' column from earlier snippet
        # The snippet viewed earlier had a 'filename' column at the end! 
        # Let's use that valid 'filename' column if it exists and matches the logic.
        
        target_file = row.get('filename')
        
        if not target_file or not isinstance(target_file, str):
            continue
            
        full_source_path = os.path.join(SOURCE_IMG_DIR, target_file)
        
        if not os.path.exists(full_source_path):
            # Try checking if it's just missing path issue or named differently?
            # Sometimes CSV refs ../input/..., we need just basename
            basename = os.path.basename(target_file)
            full_source_path = os.path.join(SOURCE_IMG_DIR, basename)
            if not os.path.exists(full_source_path):
                continue

        if is_hypertension:
            shutil.copy(full_source_path, os.path.join(hypertension_dir, os.path.basename(full_source_path)))
            hypertension_count += 1
        elif is_normal:
            shutil.copy(full_source_path, os.path.join(normal_dir, os.path.basename(full_source_path)))
            normal_count += 1

    print(f"Done.")
    print(f"Normal images: {normal_count}")
    print(f"Hypertension images: {hypertension_count}")

if __name__ == "__main__":
    prepare_dataset()
