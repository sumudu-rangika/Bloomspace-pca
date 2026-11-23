# client_app.py

import os 
import warnings
import numpy as np
import hashlib
import pickle
from pathlib import Path
from typing import Any, Optional
from flwr.app import Context, Message, MetricRecord, RecordDict, ArrayRecord, ConfigRecord
from flwr.clientapp import ClientApp
from .task import load_dataset
from .FC_Federated_PCA import FCFederatedPCA
#from .COParams import COParams
from .TabData import TabData
from flwr.common import Array
from .SVD import SVD
from . import secagg
from .utils import decode_complex_config, encode_complex_config

# Flower ClientApp
app = ClientApp()

PCA_STATE_KEY = "pca-state"
PCA_STATE_FILE_KEY = "pca-file"
SCALED_DATA_FILE_KEY = "scaled-data-file"

def init_pca(
    partition_id: int,
    k: int,
    n_iter: int,
    random_seed: int,
    data_dir: str,
    output_dir: str,
    log_transform: bool = True,
) -> FCFederatedPCA:
    pca = FCFederatedPCA(
        k=k,
        n_iter=n_iter,
        random_seed=random_seed,
        log_transform=log_transform,
    )

    # Configure client-specific output directory once
    pca.setup_client_output(partition_id, base_output_dir=output_dir)

    print(
        f"Client {partition_id} output directory: "
        f"{pca.output_dir}"
    )

    print(f"Loading dataset for client {partition_id} from {data_dir}")

    pca.df, pca.tabdata = load_dataset(partition_id, data_dir=data_dir)
    print("dataset loaded")
    print(f"df shape: {pca.df.shape}")
    print(f"TabData shape: {pca.tabdata.data.shape}")

    pca.k = k
    pca.n_iter = n_iter

        # // Create the SVD object ONCE
    print("..... before SVD init")
    if pca.pca is None:
        pca.pca = SVD(
            H=None,
            G=None,
            S=None,
            tabdata=pca.tabdata,
            k=pca.k,
        )
        print(f"..... SVD initialized for {partition_id=}")

    # // Each client load dataset only once
    print(
        f"PID={os.getpid()}, "
        f"partition={partition_id}, "
        f"pca_id={id(pca)} "
        f"output_dir={pca.output_dir}"
    )

    return pca


def _state_paths(context: Context) -> tuple[Path, Path]:
    """Return node- and run-specific local state paths."""
    partition_id = int(context.node_config["partition-id"])
    state_dir = (
        Path(str(context.run_config["output-dir"]))
        / ".client_state"
        / f"run_{context.run_id}"
        / f"client_{partition_id}"
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / "pca.pkl", state_dir / "scaled.npy"


def save_pca_state(
    context: Context,
    pca: FCFederatedPCA,
    *,
    persist_scaled: bool = False,
) -> None:
    """Persist one logical client's state without embedding the data matrix."""
    pca_file, scaled_file = _state_paths(context)

    if persist_scaled:
        np.save(scaled_file, np.asarray(pca.tabdata.scaled))
    elif not scaled_file.exists():
        raise RuntimeError(
            f"Scaled-data state file is missing: {scaled_file}"
        )

    scaled = pca.tabdata.scaled
    pca.tabdata.scaled = None
    temporary_file = pca_file.with_suffix(".tmp")
    try:
        with temporary_file.open("wb") as handle:
            pickle.dump(pca, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_file, pca_file)
    finally:
        pca.tabdata.scaled = scaled

    context.state[PCA_STATE_KEY] = ConfigRecord(
        {
            PCA_STATE_FILE_KEY: str(pca_file),
            SCALED_DATA_FILE_KEY: str(scaled_file),
        }
    )


def load_pca_state(context: Context) -> FCFederatedPCA:
    """Restore the PCA state belonging to the current logical client."""
    if PCA_STATE_KEY not in context.state:
        raise RuntimeError(
            "PCA state is missing for this client. "
            "The check_row_names stage must run first."
        )

    state_config = context.state[PCA_STATE_KEY]
    pca_file = Path(str(state_config[PCA_STATE_FILE_KEY]))
    scaled_file = Path(str(state_config[SCALED_DATA_FILE_KEY]))

    if not pca_file.is_file() or not scaled_file.is_file():
        raise RuntimeError(
            "PCA state files are missing for this client: "
            f"{pca_file}, {scaled_file}"
        )

    with pca_file.open("rb") as handle:
        pca = pickle.load(handle)
    if not isinstance(pca, FCFederatedPCA):
        raise TypeError(
            f"Invalid PCA state type: {type(pca).__name__}"
        )

    pca.tabdata.scaled = np.load(scaled_file, mmap_mode="r+")
    if pca.pca is not None:
        pca.pca.tabdata = pca.tabdata
    return pca




def config_reply(msg: Message, context: Context):
    """Factory returning a reply callable with _stage, _partition_id, and automatic SecAgg masking."""
    incoming_cfg = decode_complex_config(msg.content.get("config", {}))
    stage = incoming_cfg.get("_stage")
    partition_id = int(context.node_config["partition-id"])

    def reply(
        arrays: Optional[dict] = None,
        metadata: Optional[dict] = None,
        metrics: Optional[dict] = None,
        config: Optional[dict] = None,
        mask: bool = True,
    ) -> Message:
        cfg: dict[str, Any] = {
            "_stage": stage,
            "_partition_id": partition_id,
            **(config or {}),
        }

        records = RecordDict({"config": ConfigRecord(encode_complex_config(cfg))})

        if arrays:
            if mask:
                arrays = secagg.mask_arrays(arrays, context, incoming_cfg)

            records["arrays"] = ArrayRecord({
                k: v if isinstance(v, Array) else Array(np.asarray(v))
                for k, v in arrays.items()
            })
            
        if metadata:
            records["metadata"] = ConfigRecord(metadata)
        if metrics:
            records["metrics"] = MetricRecord(metrics)

        return Message(content=records, reply_to=msg)

    return reply


@app.query("secagg")
def secagg_handler(msg: Message, context: Context) -> Message:
    """Ephemeral SecAgg key setup."""
    pk1 = secagg.client_setup(context.state)
    return config_reply(msg, context)(config={"pk1": pk1})


@app.query("pca")
def query(msg: Message, context: Context):
    """ Client receives the initial message from the Server App; Starting the Client App """

    partition_id = int(context.node_config["partition-id"])
    config = decode_complex_config(msg.content.get("config", {}))
    stage = config.get("_stage")
    reply = config_reply(msg, context)

    if stage == "check_row_names":
        data_dir = str(context.run_config["data-dir"])
        output_dir = str(context.run_config["output-dir"])
        pca = init_pca(
            partition_id,
            int(config["k"]),
            int(config["n_iter"]),
            int(config["random_seed"]),
            data_dir=data_dir,
            output_dir=output_dir,
            log_transform=bool(config.get("log_transform", True)),
        )
        pca.experimental_block_krylov = bool(config.get("experimental_block_krylov", False))
    else:
        pca = load_pca_state(context)

    #-------------------------------------------------------
    # // Preprocessing - read input files & collect metadata
    #-------------------------------------------------------
    if stage == "check_row_names":
        result = pca.read_input_files(pca.tabdata)
        arrays = {
            "SAMPLE_COUNT": result["SAMPLE_COUNT"],
            "NAN": result["NAN"],
        }
        metadata = {
            "feature_hash": hash_feature_index(pca.df),
            "n_features": int(pca.df.shape[0]),
        }

        print(f"Client {partition_id}: {pca.df.shape[0]} features, {metadata['feature_hash']=}")

        # The DataFrame and original matrix are no longer needed after
        # validating feature identity; retain only the working matrix.
        pca.df = None
        pca.tabdata.data = None
        save_pca_state(context, pca, persist_scaled=True)
        return reply(arrays=arrays, metadata=metadata, mask=False)

    #----------------------------------------------------------------
    # // Preprocessing - compute mean for each feature across samples 
    #----------------------------------------------------------------
    elif stage == "compute_means":
        local_stats = pca.compute_sums()

        save_pca_state(context, pca)
        return reply(
            arrays={
                "LOCAL_SUMS": local_stats["LOCAL_SUMS"],
                "VALID_COUNTS": local_stats["VALID_COUNTS"],
            }
        )
    
    #-----------------------------------------------------------------------
    # // Preprocessing - compute sum of sqrs for each feature across samples
    #-----------------------------------------------------------------------
    elif stage == "compute_std":
        global_mean = msg.content["arrays"]["GLOBAL_MEAN"].numpy()
        result = pca.compute_sum_of_squares(global_mean)

        sum_of_sqrs = result["SUM_OF_SQUARES"]
        save_pca_state(context, pca)
        return reply(arrays={"sum_of_sqrs": sum_of_sqrs})
    
    #-------------------------------------------------------------------------------------------------------------------
    # // Preprocessing - perform centering, mean imputation, scaling, select highly variable features to standadise data
    #-------------------------------------------------------------------------------------------------------------------
    elif stage == "apply_scaling":
        incoming = msg.content["arrays"]

        std = incoming["STDS"].numpy().astype(np.float64)
        variances = incoming["VARIANCES"].numpy().astype(np.float64)
        select = incoming["SELECT"].numpy().astype(np.int64)
        remove = incoming["REMOVE"].numpy().astype(np.int64)

        incoming_data = {
            "STDS": std,
            "VARIANCES": variances,
            "SELECT": select,
            "REMOVE": remove,
        }

        result = pca.apply_scaling(incoming_data, highly_variable=True)
        print("Scaled data shape:", pca.tabdata.scaled.shape)

        save_pca_state(context, pca, persist_scaled=True)
        return reply(arrays={"tabdata_scaled_shape": result}, mask=False)

    #--------------------------
    # // Start power iterations
    #--------------------------
    # // All clients receive the same initial randon H from server 
    # // Client first update the local G; and then iteratively update the local H
    elif stage == "iter":
        H_global = msg.content["arrays"]["H_GLOBAL"].numpy()
        print("msg: received H_GLOBAL", H_global.shape)

        result = pca.update_h(H_global, stage)

        save_pca_state(context, pca)
        return reply(arrays={"H_LOCAL": result})

    #----------------------
    # // Reduced covariance
    #----------------------
    elif stage == "reduced":
        H_global = msg.content["arrays"]["H_GLOBAL"].numpy()
        print("msg: received final H_GLOBAL", H_global.shape)

        result = pca.update_h(H_global, stage)

        save_pca_state(context, pca)
        return reply(arrays={"REDUCED_COV": result}, metadata=pca.basis_diagnostics)

    #--------------------------------------------------------------------------------
    # // Compute local g and compute local eigenvector norm (start of Gram Algorithm)
    #--------------------------------------------------------------------------------
    elif stage == "compute_final_h":
        u_global = msg.content["arrays"]["U_GLOBAL"].numpy()
        current_vector = msg.content["config"]["CURRENT_VECTOR"]
        print("received U_GLOBAL", u_global.shape)

        pca_G = pca.project_u(u_global)
        local_eigenvector_norm = pca.compute_local_eigenvector_norm(current_vector)

        print("compute_final_h/project_u() stage finished") 

        save_pca_state(context, pca)
        return reply(
            arrays={"LOCAL_EIGENVECTOR_NORM": local_eigenvector_norm["LOCAL_EIGENVECTOR_NORM"]}
        )
    
    #------------------------
    # // compute local conorm
    #------------------------ 
    elif stage == "compute_local_conorm":
        current_vector = msg.content["config"]["CURRENT_VECTOR"]

        local_conorms = pca.calculate_local_vector_conorms(current_vector)

        save_pca_state(context, pca)
        return reply(arrays={"LOCAL_CONORMS": local_conorms["LOCAL_CONORMS"]})
    
    #----------------------
    # // compute local norm
    #----------------------
    elif stage == "compute_local_norm":
        global_conorms = msg.content["arrays"]["GLOBAL_CONORMS"].numpy()
        current_vector = msg.content["config"]["CURRENT_VECTOR"]
        print("STEP 10: received GLOBAL_CONORMS")
        
        pca.orthogonalise_current(global_conorms, current_vector)
        
        local_eigenvector_norm = pca.compute_local_eigenvector_norm(current_vector)
        #local_eigenvector_norm = result["LOCAL_EIGENVECTOR_NORM"]
        #orthonormalisation_done = result["ORTHONORMALISATION_DONE"]        
 
        #arrays = {
        #    "LOCAL_ORTHOGONALISE": local_eigenvector_norm,
        #    "ORTHONORMALISATION_DONE": orthonormalisation_done,
        #}        

        #print("STEP 9: compute  finished")

        save_pca_state(context, pca)
        return reply(
            arrays={"LOCAL_EIGENVECTOR_NORM": local_eigenvector_norm["LOCAL_EIGENVECTOR_NORM"]}
        )

    #--------------------------------------------
    # // Normalize one distributed column of G
    #--------------------------------------------
    elif stage == "normalise_g_column":
        global_eigenvector_norm = msg.content["arrays"]["GLOBAL_EIGENVECTOR_NORM"].numpy()
        current_vector = msg.content["config"]["CURRENT_VECTOR"]
        pca.normalise_current_vector(global_eigenvector_norm, current_vector)

        save_pca_state(context, pca)
        return reply(metrics={"NORMALISED": 1.0}, mask=False)

    #-------------------------------------------------
    # // Store singular values, update H, and validate G
    #-------------------------------------------------
    elif stage == "finalise_g_update_h":
        singular_values = msg.content["arrays"]["SINGULAR_VALUES"].numpy()
        pca.finalise_orthonormalised_matrix(singular_values)
        h_local = pca.send_h()
        local_g_gram = pca.pca.G.T @ pca.pca.G

        save_pca_state(context, pca)
        return reply(
            arrays={
                "H_LOCAL": h_local["H_LOCAL"],
                "LOCAL_G_GRAM": local_g_gram,
            }
        )

    #------------------------------------------------------------
    # // Build the small projected covariance for Rayleigh-Ritz
    #------------------------------------------------------------
    elif stage == "compute_ritz_gram":
        h_basis = msg.content["arrays"]["H_GLOBAL"].numpy()
        local_ritz_gram = pca.compute_local_ritz_gram(h_basis)

        save_pca_state(context, pca)
        return reply(arrays={"LOCAL_RITZ_GRAM": local_ritz_gram})

    #----------------------------------------------------------
    # // Rotate and finalize mutually consistent H, G, and S
    #----------------------------------------------------------
    elif stage == "apply_ritz_rotation":
        rotation = msg.content["arrays"]["RITZ_ROTATION"].numpy()
        singular_values = msg.content["arrays"]["SINGULAR_VALUES"].numpy()
        result = pca.apply_ritz_rotation(rotation, singular_values)

        save_pca_state(context, pca)
        return reply(
            arrays={
                "H_LOCAL": result["H_LOCAL"],
                "LOCAL_G_GRAM": result["LOCAL_G_GRAM"],
            }
        )
    
    #-----------------------
    # // compute projections
    #----------------------- 
    elif stage == "get_h_and_compute_projections":
        global_H_matrix = msg.content["arrays"]["H_GLOBAL"].numpy()
        total_sum_squares = float(
            msg.content["arrays"]["TOTAL_SUM_SQUARES"].numpy().reshape(-1)[0]
        )
        total_samples = int(msg.content["config"]["TOTAL_SAMPLES"])
        share_pc_scores = bool(msg.content["config"]["SHARE_PC_SCORES"])
        pca.save_h(global_H_matrix)
        pc_scores, score_error = pca.compute_pc_scores()

        pca.save_local_pc_scores()
        pca.save_explained_variance(total_samples, total_sum_squares)
        pca.save_pca()
        pca.save_scaled_data()

        save_pca_state(context, pca)
        metrics = {"PC_SCORE_RELATIVE_ERROR": score_error}
        if share_pc_scores:
            return reply(
                arrays={"PC_SCORES": pc_scores},
                metrics=metrics,
                config={
                    "SAMPLE_IDS": [
                        str(sample_id)
                        for sample_id in pca.tabdata.columns
                    ]
                },
                mask=False,
            )

        metrics["FINISHED"] = 1.0
        return reply(metrics=metrics, mask=False)

    #---------------------
    # // share projections 
    #---------------------
    elif stage == "share_pc_scores":
        pooled_scores = msg.content["arrays"]["PC_SCORES"].numpy()
        sample_ids = msg.content["config"]["SAMPLE_IDS"]
        pca.save_pooled_pc_scores(pooled_scores, sample_ids)

        #tell server that this client finished
        save_pca_state(context, pca)
        return reply(metrics={"FINISHED": 1.0})


    else:
        raise ValueError(f"Unknown stage {stage}")

#    eturn message(arrays={"H_LOCAL": H_local})
#    return message(arrays=arrays)


def hash_feature_index(df) -> str:
    """Hash feature IDs and their order without sending the IDs to the server."""
    digest = hashlib.sha256()
    for feature_id in df.index:
        digest.update(str(feature_id).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

