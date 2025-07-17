import nibabel as nib
import numpy as np
import os


# 1) Ruta de tu atlas original y carga
base_dir = "./atlas"
out_put_dir = "output_rois"

atlas_path = f"{base_dir}/aal.nii.gz"
aal_img    = nib.load(atlas_path)
aal_data   = aal_img.get_fdata()

# 2) Tus etiquetas de interés y nombres (ahora 18)
labels = [1,2,3,4,5,6,29,30,31,32,67,68,71,72,73,74,77,78]
names  = [
    'Precentral_L','Precentral_R','Frontal_Sup_L','Frontal_Sup_R',
    'Frontal_Sup_Orb_L','Frontal_Sup_Orb_R','Insula_L','Insula_R',
    'Cingulum_Ant_L','Cingulum_Ant_R','Precuneus_L','Precuneus_R',
    'Caudate_L','Caudate_R','Putamen_L','Putamen_R','Thalamus_L','Thalamus_R'
]
n_rois = len(labels)

rois_dir = f"{n_rois}"
if not os.path.exists(f"{out_put_dir}/{rois_dir}"):
    os.makedirs(f"{out_put_dir}/{rois_dir}")


# 3) Label-map de 1 a n_rois
label_map = np.zeros_like(aal_data, dtype=np.int16)
for new_val, lab in enumerate(labels, start=1):
    label_map[aal_data == lab] = new_val

# 4) Guarda el multilabel NIfTI
out_lbl = f"{out_put_dir}/{rois_dir}/mis{n_rois}_rois_multilabel.nii.gz"


if os.path.exists(out_lbl): 
    os.remove(out_lbl)


nib.save(nib.Nifti1Image(label_map, aal_img.affine, aal_img.header), out_lbl)
# guardar names en archivo de texto
with open(f"{out_put_dir}/{rois_dir}/mis{n_rois}_rois_names.txt", "w") as f:
    for name in names:
        f.write(f"{name}\n")

