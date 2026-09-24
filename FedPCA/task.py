# task.py

from pathlib import Path
import pandas as pd
from .TabData import TabData

DATASETS = [
#    Path("/PROJECTS/GOE/TGP_HGDP/testData_1transposed.tsv.gz"),
#    Path("/PROJECTS/GOE/TGP_HGDP/testData_2transposed.tsv.gz"),
#    Path("/PROJECTS/GOE/TGP_HGDP/testData_3transposed.tsv.gz"),
#    Path("/PROJECTS/GOE/TGP_HGDP/testData_4transposed.tsv.gz"),

     Path("/Users/sumudusamarasinghe/Documents/Flwr_FedPCA/FedPCA/data/testData_1transposed.tsv.gz"),
     Path("/Users/sumudusamarasinghe/Documents/Flwr_FedPCA/FedPCA/data/testData_2transposed.tsv.gz"),
     Path("/Users/sumudusamarasinghe/Documents/Flwr_FedPCA/FedPCA/data/testData_3transposed.tsv.gz"),
     Path("/Users/sumudusamarasinghe/Documents/Flwr_FedPCA/FedPCA/data/testData_4transposed.tsv.gz"),    
]

def load_dataset(partition_id: int):
    print("partition_id =", partition_id)
    print("number of datasets =", len(DATASETS))
    if partition_id < 0 or partition_id >= len(DATASETS):
        raise ValueError(
                f"Invalid partition_id {partition_id}. "
                f"Available partition IDs: 0-{len(DATASETS)-1}"
                #f"partition_id {partition_id} exceeds available datasets {len(DATASETS)}"
        )

    dataset_path = DATASETS[partition_id]

    print(
        f"Loading dataset for partition {partition_id}: "
        f"{dataset_path}"
    )
    
    df = pd.read_csv(
        #DATASETS[partition_id],
        dataset_path,
        sep="\t",
        index_col=0,
        compression="gzip",
    )

    tabdata = TabData.from_file(
        #filename=DATASETS[partition_id],
        filename=dataset_path,
        header=0,
        index=0,
        sep="\t",
        keep_original=True,
        federated_dimension="columns",
    )

    print(
        f"Loaded partition {partition_id}: "
        f"df shape={df.shape}, "
        f"TabData shape={tabdata.data.shape}"
    )


    return df, tabdata
