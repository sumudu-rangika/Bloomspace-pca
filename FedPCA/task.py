from pathlib import Path
from typing import Optional, Union
import pandas as pd
from .TabData import TabData

DATASETS = [
    "testData_1transposed.tsv.gz",
    "testData_2transposed.tsv.gz",
    "testData_3transposed.tsv.gz",
    "testData_4transposed.tsv.gz",
]


def load_dataset(
    partition_id: int,
    data_dir: Union[str, Path],
    data_file: Optional[Union[str, Path]] = None,
):
    """Load a client's genotype dataset from a directory, explicit filename, or direct file path."""
    print("partition_id =", partition_id)

    if data_file:
        candidate = Path(data_file)
        if candidate.is_absolute() or candidate.exists():
            dataset_path = candidate
        else:
            dataset_path = Path(data_dir) / candidate
    elif Path(data_dir).is_file():
        dataset_path = Path(data_dir)
    else:
        print("number of datasets =", len(DATASETS))
        if partition_id < 0 or partition_id >= len(DATASETS):
            raise ValueError(
                f"Invalid partition_id {partition_id}. "
                f"Available partition IDs: 0-{len(DATASETS)-1}"
            )
        dataset_path = Path(data_dir) / DATASETS[partition_id]

    print(
        f"Loading dataset for partition {partition_id}: "
        f"{dataset_path}"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(
        dataset_path,
        sep="\t",
        index_col=0,
    )

    tabdata = TabData.from_file(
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
