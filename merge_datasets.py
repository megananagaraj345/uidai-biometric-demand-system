import os
import pandas as pd

# Set your folder paths
base_path = r"C:\Users\megan\OneDrive\Documents\UIDAI_Hackathon_Project"

demographic_path = os.path.join(base_path, "demographic")
biometric_path = os.path.join(base_path, "biometric")
enrolment_path = os.path.join(base_path, "enrolment")

# Function to load and combine all CSV files from a folder
def load_all_csv(folder_path):
    csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
    df_list = []

    for file in csv_files:
        file_path = os.path.join(folder_path, file)
        df_list.append(pd.read_csv(file_path))

    return pd.concat(df_list, ignore_index=True)

# Load datasets
demographic_df = load_all_csv(demographic_path)
biometric_df = load_all_csv(biometric_path)
enrolment_df = load_all_csv(enrolment_path)

# Merge them on common columns
merged_df = demographic_df.merge(biometric_df, on=["state", "district", "pincode"], how="left")
merged_df = merged_df.merge(enrolment_df, on=["state", "district", "pincode"], how="left")

# Save final merged file
output_path = os.path.join(base_path, "merged_data.csv")
merged_df.to_csv(output_path, index=False)

print("Merged file created successfully:", output_path)
