import nibabel as nib
import pandas as pd
import numpy as np
import os


# 1) Ruta de tu atlas original y carga
base_dir = "./bold-data-extraction/atlas"
out_put_dir = "./bold-data-extraction/output_rois"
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
    "dir_name": "NYU",
    "rois_labels": "rois_19_labels_nyu",
    "rois": [77, 78, 73, 74, 71, 72, 7, 8, 59, 60, 12, 64, 31, 32, 30, 35, 36, 67]
    },
    
    ] 

rois_19_labels = [77, 78, 73, 74, 71, 72, 7, 8, 59, 60, 12, 64, 31, 32, 30, 35, 36, 67]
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