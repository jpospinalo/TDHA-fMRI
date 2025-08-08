import nibabel as nib
import pandas as pd
import numpy as np
import os


# 1) Ruta de tu atlas original y carga
base_dir = "./data-extraction/atlas"
out_put_dir = "./data-extraction/output_rois"
rois_names_file = "aal116NodeNames.csv"

atlas_path = f"{base_dir}/aal.nii.gz"
aal_img    = nib.load(atlas_path)
aal_data   = aal_img.get_fdata()
rois_names_path = f"{base_dir}/{rois_names_file}"
df_rois_names = pd.read_csv(rois_names_path)



print(df_rois_names)

def mask_rois(aal_data, labels):
    """
    Crea un mapa de etiquetas para las regiones de interés (ROIs) especificadas.
    
    Parameters:
    - aal_data: Datos del atlas AAL.
    - labels: Lista de etiquetas de las ROIs a incluir.
    
    Returns:
    - label_map: Mapa de etiquetas con las ROIs especificadas.
    """
    label_map = np.zeros_like(aal_data, dtype=np.int16)
    for new_val, lab in enumerate(labels, start=1):
        label_map[aal_data == lab] = new_val
    return label_map


dir_list = [
     {
    "dir_name": "COMPLETA",
    "rois_labels": "rois_20_labels_COMPLETA",
    "rois": [4, 5, 9, 10, 16, 20, 27, 32, 56, 58, 59, 60, 61, 62, 68, 69, 82, 92, 99, 105]
    },
    {
    "dir_name": "NYU",
    "rois_labels": "rois_20_labels_nyu",
    "rois": [61, 41, 102, 42, 14, 44, 8, 101, 94, 99, 7, 28, 19, 24, 98, 49, 68, 107, 26, 89]
    },
    {
    "dir_name": "NeuroIMAGE",
    "rois_labels": "rois_20_labels_NeuroIMAGE",
    "rois": [6, 16, 24, 31, 38, 41, 43, 56, 63, 69, 70, 73, 77, 81, 85, 87, 102, 108, 110, 116]
    },
    {
    "dir_name": "KKI",
    "rois_labels": "rois_20_labels_KKI",
    "rois": [8, 76, 85, 59, 25, 36, 89, 103, 22, 63, 62, 21, 107, 97, 51, 108, 88, 47, 72, 99]
    },
    {
    "dir_name": "OHSU",
    "rois_labels": "rois_20_labels_OSHU",
    "rois": [12, 29, 20, 104, 21, 68, 46, 44, 52, 64, 51, 65, 81, 94, 86, 78, 50, 83, 92, 72]
    },
    {
    "dir_name": "Peking",   
    "rois_labels": "rois_20_labels_Peking",
    "rois": [113, 36, 60, 34, 33, 96, 68, 38, 20, 108, 47, 13, 27, 35, 69, 42, 100, 84, 1, 90]
    },
    
    ] 

rois_18_labels = [1,2,3,4,5,6,29,30,31,32,67,68,71,72,73,74,77,78]
rois_20_labels_KKI = [8, 76, 85, 59, 25, 36, 89, 103, 22, 63, 62, 21, 107, 97, 51, 108, 88, 47, 72, 99]
rois_20_labels_completa = [4, 5, 9, 10, 16, 20, 27, 32, 56, 58, 59, 60, 61, 62, 68, 69, 82, 92, 99, 105]
rois_20_labels_nyu = [61, 41, 102, 42, 14, 44, 8, 101, 94, 99, 7, 28, 19, 24, 98, 49, 68, 107, 26, 89]
rois_20_labels_NeuroIMAGE = [6, 16, 24, 31, 38, 41, 43, 56, 63, 69, 70, 73, 77, 81, 85, 87, 102, 108, 110, 116]
rois_20_labels_OSHU  = [12, 29, 20, 104, 21, 68, 46, 44, 52, 64, 51, 65, 81, 94, 86, 78, 50, 83, 92, 72]
rois_20_labels_PEKING = [ 113, 36, 60, 34, 33, 96, 68, 38, 20, 108, 47, 13, 27, 35, 69, 42, 100, 84, 1, 90]

rois_39_labels = [3, 4, 7, 8, 11, 12, 23, 24, 27, 28, 29, 30, 31, 32, 35, 36, 37, 38, 59, 60, 61, 62, 63, 64 ,65 ,66, 77, 78, 83, 84, 85, 86, 95, 96, 99, 100, 109, 110, 111]
rois_116_labels = df_rois_names['id'].tolist()

for  dir_info in dir_list:
    
    labels = dir_info['rois']

    rois_labels = dir_info['rois_labels']

    n_rois = len(labels)

    rois_dir = f"{n_rois}"
    if not os.path.exists(f"{out_put_dir}/{rois_labels}"):
        os.makedirs(f"{out_put_dir}/{rois_labels}")


    # label-map de 1 a n_rois
    label_map = mask_rois(aal_data, labels)

    # save multilabel NIfTI
    out_lbl = f"{out_put_dir}/{rois_labels}/mis-{rois_labels}_rois_multilabel.nii.gz"


    if os.path.exists(out_lbl): 
        os.remove(out_lbl)


    nib.save(nib.Nifti1Image(label_map, aal_img.affine, aal_img.header), out_lbl)

    df_selected_rois = df_rois_names[df_rois_names['id'].isin(labels)]

    #save the selected ROIs names
    out_csv = f"{out_put_dir}/{rois_labels}/mis-{rois_labels}_rois_names.csv"

    # write the DataFrame to a CSV file
    df_selected_rois.to_csv(out_csv, index=False)
    print(f"Saved {n_rois} ROIs to {out_lbl} and names to {out_csv}")