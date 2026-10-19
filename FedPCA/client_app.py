# client_app.py
   
import os 
import warnings
import numpy as np
import hashlib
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

pca : Optional[FCFederatedPCA] = None
PARTITION_ID : Optional[int] = None

def init_pca(
    partition_id: int,
    k: int,
    n_iter: int,
    data_dir: str,
    output_dir: str,
    log_transform: bool = True,
):
    global pca
    pca = FCFederatedPCA(k=k, n_iter=n_iter, log_transform=log_transform)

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




def config_reply(msg: Message, context: Context):
    """Factory returning a reply callable with _stage, _partition_id, and automatic SecAgg masking."""
    incoming_cfg = decode_complex_config(msg.content.get("config", {}))
    stage = incoming_cfg.get("_stage")

    def reply(
        arrays: Optional[dict] = None,
        metadata: Optional[dict] = None,
        metrics: Optional[dict] = None,
        config: Optional[dict] = None,
        mask: bool = True,
    ) -> Message:
        cfg: dict[str, Any] = {"_stage": stage, **(config or {})}
        if PARTITION_ID is not None:
            cfg["_partition_id"] = PARTITION_ID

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

    global PARTITION_ID
    if PARTITION_ID is None:
        PARTITION_ID = int(context.node_config["partition-id"])

    config = decode_complex_config(msg.content.get("config", {}))
    stage = config.get("_stage")
    reply = config_reply(msg, context)

    #-------------------------------------------------------
    # // Preprocessing - read input files & collect metadata 
    #-------------------------------------------------------
    if stage == "check_row_names":
        data_dir = str(context.run_config["data-dir"])
        output_dir = str(context.run_config["output-dir"])
        log_transform_flag = bool(config.get("log_transform", True))
        random_seed = int(config.get("random_seed", 42))
        os.environ["SVDS_RANDOM_STATE"] = str(random_seed)
        np.random.seed(random_seed)
        init_pca(
            PARTITION_ID,
            int(config["k"]),
            int(config["n_iter"]),
            data_dir=data_dir,
            output_dir=output_dir,
            log_transform=log_transform_flag,
        )

        result = pca.read_input_files(pca.tabdata)
        arrays = {
            "SAMPLE_COUNT": result["SAMPLE_COUNT"],
            "NAN": result["NAN"],
        }
        metadata = {
            "feature_hash": hash_feature_index(pca.df),
            "n_features": int(pca.df.shape[0]),
        }

        print(f"Client {PARTITION_ID}: {pca.df.shape[0]} features, {metadata['feature_hash']=}")
        return reply(arrays=arrays, metadata=metadata, mask=False)

    #----------------------------------------------------------------
    # // Preprocessing - compute mean for each feature across samples 
    #----------------------------------------------------------------
    elif stage == "compute_means":
        local_sums = pca.compute_sums()
	
        #"col_count": col_count,
        return reply(arrays={"local_sums": local_sums})
    
    #-----------------------------------------------------------------------
    # // Preprocessing - compute sum of sqrs for each feature across samples
    #-----------------------------------------------------------------------
    elif stage == "compute_std":
        global_mean = msg.content["arrays"]["GLOBAL_MEAN"].numpy()
        result = pca.compute_sum_of_squares(global_mean)

        sum_of_sqrs = result["SUM_OF_SQUARES"]        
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

        return reply(arrays={"H_LOCAL": result})

    #----------------------
    # // Reduced covariance
    #----------------------
    elif stage == "reduced":
        H_global = msg.content["arrays"]["H_GLOBAL"].numpy()
        print("msg: received final H_GLOBAL", H_global.shape)

        result = pca.update_h(H_global, stage)

        return reply(arrays={"REDUCED_COV": result})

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
        
        return reply(
            arrays={"LOCAL_EIGENVECTOR_NORM": local_eigenvector_norm["LOCAL_EIGENVECTOR_NORM"]}
        )
    
    #------------------------
    # // compute local conorm
    #------------------------ 
    elif stage == "compute_local_conorm":
        global_eigenvector_norm = msg.content["arrays"]["GLOBAL_EIGENVECTOR_NORM"].numpy()
        #orthonormalisation_done = (msg.content["config"]["ORTHONORMALISATION_DONE"])
        current_vector = msg.content["config"]["CURRENT_VECTOR"]
        print("STEP 8: received GLOBAL_EIGENVECTOR_NORM")

        local_conorms = pca.calculate_local_vector_conorms(global_eigenvector_norm, current_vector)
        print("STEP 9: compute local_conorms finished")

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

        return reply(
            arrays={"LOCAL_ORTHOGONALISE": local_eigenvector_norm["LOCAL_EIGENVECTOR_NORM"]}
        )

    #------------
    # // update h
    #------------
    elif stage == "normalise_g_upgate_h":
        global_eigenvector_norm = msg.content["arrays"]["GLOBAL_EIGENVECTOR_NORM"].numpy()
        pca.normalise_orthogonalised_matrix(global_eigenvector_norm)
        h_local = pca.send_h()

        return reply(arrays={"H_LOCAL": h_local["H_LOCAL"]})
    
    #-----------------------
    # // compute projections
    #----------------------- 
    elif stage == "get_h_and_compute_projections":
        global_H_matrix = msg.content["arrays"]["H_GLOBAL"].numpy()
        pca.save_h(global_H_matrix)
        projections = pca.compute_projections()

        return reply(arrays={"PROJECTIONS": projections}, mask=False)

    #---------------------
    # // share projections 
    #---------------------
    elif stage == "share_projections":
        final = msg.content["arrays"]["PROJECTIONS"].numpy()

        #save local projections
        pca.save_projections(final)

        #save global projections
        #pca.pca.projections = final
        #pca.pca.save_projections(
        #pca.projection_file + ".all",
        #sep=str(pca.output_delimiter)
        #)

        #save remaining pca results
        #pca.save_explained_variance()
        pca.save_pca()
        pca.save_scaled_data()
        pca.save_logs()
        # pca.copy_input_to_output()

        #tell server that this client finished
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

