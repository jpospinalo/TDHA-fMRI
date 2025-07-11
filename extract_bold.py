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

# In[1]:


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


# In[2]:


print("Torch CUDA available:", torch.cuda.is_available())


# In[5]:



dir_list = ["Peking"] #, "NeuroIMAGE"]

def search_files(base_dir, dir_name, file_name, unique_file=True):
    # Loop through all directories and subdirectories
    phenotypic_csv_list = []
    for root, dirs, files in os.walk(base_dir):
        # Check if dir_name is part of the directory path
         if dir_name.lower() in root.lower():  # case-insensitive search
            
            for file in files:

                if file_name in file:
                    file_path = os.path.join(root, file)
                    phenotypic_csv_list.append(file_path)
                    if unique_file:
                        return phenotypic_csv_list

                    
    
    return phenotypic_csv_list

def extract_from_dir(dir_name, parent_dir='raw_data', output_dir="data", single_phenotype_file=True):
    # 1) Ruta padre donde tienes las carpetas part1…part4
   
    base_dir = r"raw_data/{}_preproc_part*".format(dir_name)

    # 2) Carga y filtra tu CSV fenotípico de NYU
   
    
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
    print("Searching for NIfTI files in:", base_dir, dir_name)
    print(os.path.join(base_dir, dir_name, "*", "snw*session_1_rest_1.nii.gz"))
    nii_paths = glob.glob(
        os.path.join(base_dir, f"*{dir_name}*", "*", "snw*session_1_rest_1.nii.gz"),
        recursive=True
    )
    print("NIfTI files found:", nii_paths)


    # ## __Carga de datos de imágenes de NYU__

    # 0 = TDC (Typical Developmental Control), también a veces llamado TCP (Typical Control Participant).
    # 
    # 1 = ADHD combinado (Combined Type)
    # 
    # 2 = ADHD de tipo inatento (Predominantly Inattentive)
    # 
    # 3 = ADHD de tipo hiperactivo/impulsivo (Predominantly Hyperactive/Impulsive)

    # ## __Se usan imágenes preprocesadas con pipeline Athenas__
    # 
    # ### __Variable objetivo__ :
    # 
    # La columna DX es la variable objetivo y codifica el diagnóstico de cada sujeto:
    # 
    # 0 = TDC (“Typical Developmental Control”): niño sano, sin diagnóstico de TDAH.
    # 
    # 1 = ADHD (“Attention-Deficit/Hyperactivity Disorder”): sujeto con diagnóstico de TDAH.

    # In[ ]:

    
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


    # In[ ]:

    
    df_samples = pd.DataFrame(records)
    
    df_samples["label"] = (df_samples["label_raw"] > 0).astype(int)
    df_samples.drop(columns="label_raw", inplace=True)

    print("Volúmenes 4D válidos encontrados:", len(df_samples))


    # ## __División Train-Validation__
    # 

    # In[ ]:


    
    train_df, val_df = train_test_split(
        df_samples,
        test_size=0.2,
        stratify=df_samples["label"],
        random_state=42
    )
    print("Train:", train_df.shape, " Val:", val_df.shape)


    # In[ ]:


    print(train_df.head())
    print(val_df.head())


    # ## __Preparación de las imágenes__
    # 
    # - **Objetivo:** a partir de los ficheros `sfnwmrda<ID>_session_1_rest_*.nii.gz` extraer ventanas de tiempo que sirvan como tokens.
    # - **Por qué usar ventanas:** la señal BOLD varía con el tiempo; en lugar de promediar todo el volumen (que perdería dinámica), se divide la serie en fragmentos de _W_ TRs para capturar patrones temporales.

    # ## __Preparar Atlas__
    # 
    # Se extrae la información de los 18 ROIs seleccionados

    # In[ ]:


    atlas_path = r"./mis18_rois_multilabel.nii.gz"
    #atlas_path = r"C:\\Users\\andre\\Downloads\\MRIcroGL_windows\\MRIcroGL\\Resources\\atlas\\aal.nii.gz"


    # In[ ]:


    atlas_img = nib.load(atlas_path)
    fmri_path = train_df.iloc[0]["nii"]
    fmri_img  = nib.load(fmri_path)
    # Remuestrea atlas al espacio de ese fMRI
    atlas_rs  = resample_to_img(atlas_img, fmri_img, interpolation="nearest")


    # In[ ]:


    atlas_data_rs = atlas_rs.get_fdata().astype(int)
    print("Shape atlas remuestreado:", atlas_data_rs.shape)


    # ## __Segmentar por rois y tomar señal bold__

    # In[ ]:



    def zscore_per_roi(ts: np.ndarray) -> np.ndarray:

        mu  = ts.mean(axis=1, keepdims=True)
        sigma = ts.std(axis=1, keepdims=True)
        return (ts - mu) / (sigma + 1e-6)


    # In[ ]:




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
                self.ts_list.append(ts)                   # guardo sólo 18×T floats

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


    # In[ ]:


    ts_ds_train = PreloadedTimeseriesDataset(
        train_df, atlas_data_rs,
        n_rois=18, window_size=5, stride=5
    )
    ts_ds_val = PreloadedTimeseriesDataset(
        val_df, atlas_data_rs,
        n_rois=18, window_size=5, stride=5
    )


    # In[ ]:


    train_ts_list  = ts_ds_train.ts_list    # lista de arrays (18, T_i)
    train_labels   = ts_ds_train.df["label"].astype(int).tolist()
    val_ts_list    = ts_ds_val.ts_list
    val_labels     = ts_ds_val.df["label"].astype(int).tolist()


    # In[ ]:

    
    train_ts_list[0]


    # In[ ]:




    # Aplanamos cada serie de (X, Y) → (X * Y,)
    train_data = [ts.flatten() for ts in train_ts_list]
    val_data   = [ts.flatten() for ts in val_ts_list]
    
    # Agregamos la columna de la etiqueta
    train_rows = [np.append(ts, label) for ts, label in zip(train_data, train_labels)]
    val_rows   = [np.append(ts, label) for ts, label in zip(val_data, val_labels)]

    # Creamos los DataFrames
    df_train = pd.DataFrame(train_rows)
    df_val   = pd.DataFrame(val_rows)
    
    column_names = [f"col_{i}" for i in range(train_ts_list[0].shape[0] * train_ts_list[0].shape[1])] + ["label"]


    df_train.columns = column_names
    df_val.columns   = column_names

    # Guardamos a CSV
    df_train.to_csv(f"{output_dir}/{dir_name}_train_timeseries.csv", index=False)
    df_val.to_csv(f"{output_dir}/{dir_name}_val_timeseries.csv", index=False)


for dir_name in dir_list:
    print("processing ", dir_name)
    extract_from_dir(dir_name, single_phenotype_file=False)  # if you want to load multiple phenotypic CSVs, set single_phenotype_file to False