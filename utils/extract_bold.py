"""
!/usr/bin/env python
"""
# coding: utf-8

# # __Extracción señal BOLD__
# 
# Este muestra un flujo de trabajo para:
# 
# 1. Se descargan los datos preprocesados por el pipeline de Athena en la zona de NYU [(imagenes disponibles aquí)](https://https://www.nitrc.org/frs/?group_id=383)
# 2. Preparar volúmenes de rs-fMRI preprocesados (espacio MNI).
# 3. Extraer la señal BOLD de las imagenes
# 

from nilearn.image import resample_to_img
import nibabel as nib
import os
import glob
import pandas as pd
import torch
import re
import glob
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import joblib


class PreloadedTimeseriesDataset(Dataset):
        """
        Carga en RAM sólo las series ROI×T (mucho más pequeñas que los volúmenes 4D)
        y luego extrae ventanas temporalmente sin I/O de disco en cada epoch.
        """
        def __init__(self, df, atlas_data,
                    n_rois=18,
                    window_size=10,
                    stride=10,
                    transform=None,
                    pad_short=False):
            self.df          = df.reset_index(drop=True)
            self.atlas       = atlas_data.astype(int)
            self.n_rois      = n_rois
            self.window_size = window_size
            self.stride      = stride
            self.transform   = transform
            self.pad_short   = pad_short

            # Precompute voxel indices per ROI
            self.roi_idxs = {roi: np.where(self.atlas == roi)
                            for roi in range(1, n_rois+1)}

            # 1) Preload **only** the ROI time-series for each subject
            self.ts_list = []
            for path in self.df["nii"]:
                vol4d = nib.load(path).get_fdata()         # (X,Y,Z,T)
                T     = vol4d.shape[3]
                ts    = np.zeros((n_rois, T), dtype=np.float32)
                for roi, (xs, ys, zs) in self.roi_idxs.items():
                    
                    if xs.size == 0: continue
                    roi_vals = vol4d[xs, ys, zs, :]        # (n_voxels, T)
                    ts[roi-1,:] = roi_vals.mean(axis=0)
                self.ts_list.append(ts)                   # guardo sólo n_rois×T floats

            # 2) Construyo index_map de (sujeto, ventana)
            self.index_map = []
            for sid, ts in enumerate(self.ts_list):
                T = ts.shape[1]
                if T < window_size:
                    if not pad_short:
                        continue
                    n_wins = 1
                else:
                    n_wins = (T - window_size)//stride + 1
                for w in range(n_wins):
                    self.index_map.append((sid, w))

        def __len__(self):
            return len(self.index_map)

        def __getitem__(self, ix):
            sid, w = self.index_map[ix]
            ts_full = self.ts_list[sid]                 # (n_rois, T)
            start   = w * self.stride
            end     = start + self.window_size
            clip    = ts_full[:, start:end]             # (n_rois, window_size)

            L = clip.shape[1]
            if L < self.window_size and self.pad_short:
                pad_width = self.window_size - L
                clip = np.pad(clip,
                            ((0,0),(0,pad_width)),
                            mode="constant")

            if self.transform:
                clip = self.transform(clip)             # e.g. zscore_per_roi

            x = torch.from_numpy(clip.T)                # (window_size, n_rois)
            y = int(self.df.loc[sid, "label"])
            return x, y



def search_files(base_dir, dir_name, file_name, single_phenotype_file=True):
    """
    Recursively searches for files matching 'file_name' within directories containing 'dir_name' under 'base_dir'.
    
    Args:
        base_dir (str): The root directory to start searching from.
        dir_name (str): The directory name to look for (case-insensitive).
        file_name (str): The file name to match.
        single_phenotype_file (bool): If True, returns after finding the first match.
    
    Returns:
        list: List of matching file paths.
    """
    # Loop through all directories and subdirectories
    phenotypic_csv_list = []
    for root, dirs, files in os.walk(base_dir):
        # Check if dir_name is part of the directory path
         if dir_name.lower() in root.lower():  # case-insensitive search
            
            for file in files:

                if file_name in file:
                    file_path = os.path.join(root, file)
                    phenotypic_csv_list.append(file_path)
                    if single_phenotype_file:
                        return phenotypic_csv_list

                    
    
    return phenotypic_csv_list

def extract_from_dir(dir_name, parent_dir='../raw_data', 
                     output_dir="../data", 
                     single_phenotype_file=True, 
                     atlas_path = "output_rois/18/mis18_rois_multilabel.nii.gz",
                     n_rois=18,
                     rois_names_path  =  "output_rois/18/mis18_rois_names.txt"):
    
    """
    Extracts BOLD time series from rs-fMRI NIfTI files for subjects passing quality control, using a specified atlas, and saves the results and ROI names to disk.

    Args:
        dir_name (str): Name of the dataset directory to process.
        parent_dir (str): Parent directory containing raw data.
        output_dir (str): Directory to save output files.
        single_phenotype_file (bool): If True, stops after finding the first phenotypic CSV file.
        atlas_path (str): Path to the atlas NIfTI file.
        rois_names_path (str): Path to the text file containing ROI names.

    Returns:
        None. Saves extracted time series and ROI names to disk.
    """
   
    base_dir = r"raw_data/{}_preproc*".format(dir_name)

    
    
    pheno_csv_list = search_files(parent_dir,dir_name, "phenotypic", single_phenotype_file)
    print("Phenotypic CSV found:", pheno_csv_list)
    df_pheno = pd.DataFrame()
    for pheno_csv in pheno_csv_list:
        temp_df_pheno  = pd.read_csv(pheno_csv)
        df_pheno = pd.concat([df_pheno, temp_df_pheno], ignore_index=True)

    print("Phenotypic CSV loaded:", df_pheno.shape)
    df_pheno  = df_pheno[["ScanDir ID", "DX", "QC_Rest_1"]]
    df_pheno  = df_pheno[df_pheno["QC_Rest_1"] == 1]  # solo QC=1
    print("*** VALID Phenotypic CSV loaded: ***", df_pheno.shape)


    # 3) Busca recursivamente todos los NIfTI de resting state
    #    Aquí buscamos cualquier carpeta part*, luego subcarpeta , luego carpetas de sujeto
    
    print(os.path.join(base_dir, dir_name, "*", "snw*session_1_rest_1.nii.gz"))
    nii_paths = glob.glob(
        os.path.join(base_dir, f"*{dir_name}*", "*", "snw*session_1_rest_1.nii.gz"),
        recursive=True
    )
    print("NIfTI files found:", nii_paths)


    
    records = []
    for p in nii_paths:
        print("Processing:", os.path.basename(p))
        subj = os.path.basename(os.path.dirname(p))

        try:
            sid = int(subj)
        except ValueError:
            continue

        # Comprueba el CSV fenotípico
        row = df_pheno[df_pheno["ScanDir ID"] == sid]
        if row.empty:
            continue

        # Verifica que sea un 4D real
        vol = nib.load(p).get_fdata()
        if vol.ndim != 4:
            print(f"SKIP (ndim={vol.ndim}):", os.path.basename(p))
            continue

        # Todo OK, guardamos
        records.append({
            "ScanDir ID": sid,
            "nii": p,
            "label_raw": int(row["DX"].iloc[0])
        })

    
    df_samples = pd.DataFrame(records)
    
    df_samples["label"] = (df_samples["label_raw"] > 0).astype(int)
    df_samples.drop(columns="label_raw", inplace=True)

    print("Volúmenes 4D válidos encontrados:", len(df_samples))


    # ## __Preparación de las imágenes__
    # 
    # - **Objetivo:** a partir de los ficheros `sfnwmrda<ID>_session_1_rest_*.nii.gz` extraer ventanas de tiempo que sirvan como tokens.
    # - **Por qué usar ventanas:** la señal BOLD varía con el tiempo; en lugar de promediar todo el volumen (que perdería dinámica), se divide la serie en fragmentos de _W_ TRs para capturar patrones temporales.

    # ## __Preparar Atlas__
    # 
    # Se extrae la información de los ROIs seleccionados

    
    # read rois_names_path txt
    with open(rois_names_path, "r") as f:
        rois_names = [line.strip() for line in f.readlines()]

    # str to comma separated
    rois_names = ", ".join(rois_names)

    atlas_img = nib.load(atlas_path)
    fmri_path = df_samples.iloc[0]["nii"]
    fmri_img  = nib.load(fmri_path)
    # Remuestrea atlas al espacio de ese fMRI
    atlas_rs  = resample_to_img(atlas_img, fmri_img, interpolation="nearest")


    atlas_data_rs = atlas_rs.get_fdata().astype(int)
    print("Shape atlas remuestreado:", atlas_data_rs.shape)


    def zscore_per_roi(ts: np.ndarray) -> np.ndarray:

        mu  = ts.mean(axis=1, keepdims=True)
        sigma = ts.std(axis=1, keepdims=True)
        return (ts - mu) / (sigma + 1e-6)


    print("Preloading timeseries dataset...")
    ts_ds_samples = PreloadedTimeseriesDataset(
        df_samples, 
        atlas_data_rs,
        n_rois=n_rois, 
        window_size=5, 
        stride=5
    )

    ts_ds_samples_list  = ts_ds_samples.ts_list    # lista de arrays (18, T_i)
    ts_ds_samples_labels   = ts_ds_samples.df["label"].astype(int).tolist()
    ts_ds_samples_id = [f"{dir_name}-{id}" for id in ts_ds_samples.df["ScanDir ID"].astype(int).tolist()]

    data = {"id": ts_ds_samples_id,
            "data": ts_ds_samples_list,
            "labels": ts_ds_samples_labels,
            "rois_names": rois_names}
    

    output_file = f"{output_dir}/{dir_name}.pkl"
    output_rois_name_file = f"{output_dir}/{dir_name}_rois_names.csv"
    print(f"writing time series to file {output_file}... ")

    df_rois_names = pd.read_csv(rois_names_path, header=None, names=["roi_name"])
    df_rois_names.to_csv(output_rois_name_file, index=False)

    
    print(f"writing rois to file: {output_rois_name_file}")
    joblib.dump(data, f"{output_file}")

    print("Done!")


print("Torch CUDA available:", torch.cuda.is_available())


dir_list = [
    {
    "dir_name": "NYU",
    "rois_labels": "rois_20_labels_nyu",
    "single_phenotype_file": True,
    },
    {
    "dir_name": "NeuroIMAGE",
    "rois_labels": "rois_20_labels_NeuroIMAGE",
    "single_phenotype_file": True,
    },
    {
    "dir_name": "KKI",
    "rois_labels": "rois_20_labels_KKI",
    "single_phenotype_file": True,
    },
    {
    "dir_name": "OHSU",
    "rois_labels": "rois_20_labels_OSHU",
    "single_phenotype_file": True,
    }, 
    {
    "dir_name": "Peking",
    "rois_labels": "rois_20_labels_Peking",
    "single_phenotype_file": False,
    },
    ] 


n_rois = 20

output_dir = f"./data/raw-bold-data/{n_rois}-rois-dataset"

if not os.path.exists(f"{output_dir}"):
    os.makedirs(f"{output_dir}")

for dataset in dir_list:
    
    rois_labels = dataset["rois_labels"]
    rois_labels = "rois_20_labels_COMPLETA"
    print(10*"*")
    print("processing {} ...".format(dataset["dir_name"]))
    print(10*"*")

    atlas_path = f"data-extraction/output_rois/{rois_labels}/mis-{rois_labels}_rois_multilabel.nii.gz"
    rois_names_path  =  f"data-extraction/output_rois/{rois_labels}/mis-{rois_labels}_rois_names.csv"

    extract_from_dir(dir_name=dataset["dir_name"], 
                     single_phenotype_file=dataset["single_phenotype_file"], # if you want to load multiple phenotypic CSVs, set single_phenotype_file to False
                     parent_dir='./raw_data', 
                     output_dir=output_dir,
                     atlas_path=atlas_path,
                     n_rois=n_rois,
                     rois_names_path=rois_names_path) 