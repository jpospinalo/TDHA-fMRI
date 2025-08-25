import joblib
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union




def load_multisite_data(
    n_rois: int = 18,
    base_path: Optional[Union[str, Path]] = None,
    dir_list: Optional[List[Dict[str, Any]]] = None
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], List[Any], List[Any], List[int]]:
    '''
    dir_list = [
        {
        "dir_name": "NYU",
        "single_phenotype_file": True,
        },
        {
        "dir_name": "NeuroIMAGE",
        "single_phenotype_file": True,
        },
        {
        "dir_name": "KKI",
        "single_phenotype_file": True,
        },
        {
        "dir_name": "OHSU",
        "single_phenotype_file": True,
        },
        {
        "dir_name": "Peking",
        "single_phenotype_file": False,
        },
        ]
'''


    dir_list = [
        {"dir_name": "NYU", "single_phenotype_file": True},
    ]


    """
    Carga datos BOLD y etiquetas de múltiples sitios desde archivos .pkl.

    Parámetros
    ----------
    n_rois : int, opcional (default=18)
        Usado para la ruta por defecto si base_path es None.
    base_path : str | Path | None
        Carpeta donde están los archivos {site}.pkl.
        Si es None, se usa: <carpeta_de_este_módulo>/../data/raw-bold-data/{n_rois}-rois-dataset
    dir_list : list[dict], requerido
        Ej: [{"dir_name": "NYU", "single_phenotype_file": True}, ...]

    Retorna
    -------
    all_data : dict[str, {"data": list, "labels": list}]
    site2idx : dict[str, int]
    train_ts_list : list
    train_labels : list
    train_sites : list[int]
    """
    if dir_list is None:
        raise ValueError("Se debe proporcionar una lista de sitios (dir_list).")

    # Ruta por defecto robusta (relativa al archivo de este módulo)
    if base_path is None:
        module_dir = Path(__file__).resolve().parent
        base_path = module_dir.parent.parent / "data" / "raw-bold-data" / f"{n_rois}-rois-dataset"


    base_dir = Path(base_path)

    if not base_dir.exists():
        raise FileNotFoundError(f"La ruta base no existe: {base_dir.resolve()}")

    all_data: Dict[str, Dict[str, Any]] = {}
    site2idx: Dict[str, int] = {}
    train_ts_list: List[Any] = []
    train_labels: List[Any] = []
    train_sites: List[int] = []

    for idx, dataset in enumerate(dir_list):
        dir_name = dataset["dir_name"]
        site2idx[dir_name] = idx

        pkl_path = base_dir / f"{dir_name}.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"No se encontró el archivo: {pkl_path.resolve()}")

        data = joblib.load(pkl_path)
        if "data" not in data or "labels" not in data:
            raise KeyError(
                f"El archivo {pkl_path.name} debe contener claves 'data' y 'labels'. "
                f"Claves presentes: {list(data.keys())}"
            )

        ts_list, labels = data["data"], data["labels"]

        # Guardar por sitio
        all_data[dir_name] = {"data": ts_list, "labels": labels}

        # Extender listas globales
        train_ts_list.extend(ts_list)
        train_labels.extend(labels)
        train_sites.extend([idx] * len(ts_list))

    return all_data, site2idx, train_ts_list, train_labels, train_sites

