import pandas as pd
import glob
import os

# Set the folder path where your CSV files are located
input_folder_path = './data/all_phenotypic_csv'
output_folder_path = './data/all_phenotypic_single_df'

# Get a list of all CSV files in the folder
csv_files = glob.glob(os.path.join(input_folder_path, '*.csv'))

print(csv_files)


df = pd.DataFrame()
for file in csv_files:
    print(file+" ... processing...") 
    new_df = pd.read_csv(file)
    dataset_name = os.path.basename(file).split('_')[0]
    print(f"Dataset: {dataset_name}")
    new_df['dataset'] = dataset_name  # Add a new column with the dataset name
    new_df["id"] = new_df['dataset'] + '-' + new_df["ScanDir ID"].astype(str) 
    
    df = pd.concat([df, new_df], ignore_index=True)

# Display the result
#df.to_csv(os.path.join(output_folder_path, 'all_phenotypic_df.csv'), index=False)



print("df head")
print(df.head())
print("no Rows: ", len(df))