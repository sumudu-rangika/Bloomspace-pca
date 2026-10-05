# server_app.py

import time
from collections.abc import Iterable
from logging import INFO
from typing import Optional

import flwr
import numpy as np
from flwr.app import Context, Message, MessageType, RecordDict, ConfigRecord, ArrayRecord, message_type
from flwr.common.logger import log
from flwr.common import Array
from flwr.serverapp import Grid, ServerApp
import pydantic

from .grid_utils import broadcast_all
from .FC_Federated_PCA import FCFederatedPCA
from .Aggregator_FC_Federated_PCA import AggregatorFCFederatedPCA
from .utils import data_print

app = ServerApp()

class RunConfig(pydantic.BaseModel):
    expected_clients: int = pydantic.Field(ge=2)
    num_components: int
    n_iter: int = pydantic.Field(gt=0)
    random_seed: int
    # centering_tolerance: float
    # h_orthonormality_tolerance: float

    @property
    def k(self):
        return self.num_components


class Query:

    def __init__(self, grid: Grid,  rc: RunConfig, all_node_ids: list[int]):
        self.grid = grid
        self.rc = rc
        self.all_node_ids = all_node_ids

    def send(self, config: Optional[dict] = None, arrays: Optional[dict] = None) -> list[Message]:
        assert config or arrays, "Either config or arrays is required."

        content = {}
        if config:
            content["config"] = ConfigRecord(config)
        if arrays:
            content["arrays"] = ArrayRecord({
                k: v if isinstance(v, Array) else Array(np.asarray(v))
                for k, v in arrays.items()
            })

        messages = [
            Message(content=RecordDict(content), message_type=MessageType.QUERY, dst_node_id=i)
            for i in self.all_node_ids
        ]

        replies = self.grid.send_and_receive(messages)
        # TODO: require_successful_replies and sorting force materializing replies into a list in memory,
        #       which is problematic for large request counts where streaming/generators are preferred.
        #       However, sorting deterministically by partition ID is strictly enforced because:
        #       1) Floating-point addition is non-associative, causing numerical drift across aggregation rounds.
        #       2) Global projections (projections.csv.all) concatenation requires a fixed, reproducible client order.
        replies = sorted(replies, key=lambda r: int(r.content["config"]["partition_id"]))
        self._require_successful_replies(replies, config)

        return replies

    def _require_successful_replies(self, replies: list[Message], config: Optional[dict] = None) -> None:
        """Fail immediately if any required client reply is absent or erroneous."""
        stage = config["stage"]
        expected_clients = self.rc.expected_clients
        errors = sum(reply.has_error() for reply in replies)
        successes = len(replies) - errors
        if successes != expected_clients:
            err_msg = f"'{stage=}' received {successes}/{expected_clients} successful replies ({errors} errors)"
            raise RuntimeError(err_msg)

        for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")

@app.main()
def main(grid: Grid, context: Context) -> None:
    """
    This ServerApp
     - initializes preprocessing, a randon H marix (n_featurs x k), broadcast it to all clients,
     - iteratively aggregates updated client H matrices and sends the aggregated H to all clients,
     - generates reduced covariance matrices,
     - performs Federated Gram-Schmidt algorithm,
     - finalize and save PCA results
    """

    print("👋 Hello from the ServerApp! Server Started..........")

    rc = RunConfig(**context.run_config)

    expected_clients = rc.expected_clients
    k = rc.num_components
    n_iter = rc.n_iter

    # TODO: this all_node_ids looks problematic (not anyone can be part of federation rounds)
    all_node_ids = wait_for_exactly_n_clients(grid, expected_clients)
    query = Query(grid, rc, all_node_ids)

    aggregator = AggregatorFCFederatedPCA(k=k, n_iter=n_iter)

    #------------------------------------------------------------------------
    # // STEP 1: Feature validation (every site must share the same features)
    #------------------------------------------------------------------------
    # Send an initialisation message to every client requesting information about the features for validation across all clients

    replies = query.send(config={"stage": "check_row_names", "k": k, "n_iter": n_iter})

    n_features = validate_feature_alignment(replies, expected_clients)
    total_samples = 0
    #nans = []
    for reply in replies:
            sample_count = reply.content["arrays"]["SAMPLE_COUNT"].numpy()
            #nan = reply.content["arrays"]["NAN"].numpy()

            total_samples += np.sum(sample_count)
            #nans.append(nan)

    #assign total_samples parameter to aggregator
    aggregator.total_samples = total_samples

    print("Received results from clients:", len(replies))
    #print(nans)
    print(total_samples)

    #---------------------------------------------
    # // STEP 2: Federated global mean calculation
    #---------------------------------------------
    #Receive local feature sums from clients, aggregate and broadcast global feature means to all clients 
    replies = query.send(config={"stage": "compute_means"})

    local_sums = []
    for reply in replies:
            local_sum = reply.content["arrays"]["local_sums"].numpy()
            local_sums.append(local_sum)
    #print("local_sums:", local_sums)

    aggregate_result = aggregator.compute_means(local_sums)
    print("aggregate MEANS shape:", aggregate_result["MEANS"].shape)
    print("aggregate MEANS size:", aggregate_result["MEANS"].size)
    aggregate_sum = aggregate_result["MEANS"]
    log(
        INFO,
        "Global mean computed: shape=%s, min=%.6g, max=%.6g",
        aggregate_sum.shape,
        float(np.min(aggregate_sum)),
        float(np.max(aggregate_sum)),
    )

    #------------------------------------------------------------------------------
    # // STEP 3: Broadcast aggregate sums and Federated global variance calculation
    #------------------------------------------------------------------------------

    replies = query.send(
        config={"stage": "compute_std"},
        arrays={"GLOBAL_MEAN": aggregate_sum},
    )

    sum_of_sqrs = []
    for reply in replies:
            sum_of_sqr = reply.content["arrays"]["sum_of_sqrs"].numpy()  
            sum_of_sqrs.append(sum_of_sqr)
    data_print("sum of sqrs from clients:", sum_of_sqrs)

    aggregate_results = aggregator.compute_std(sum_of_sqrs)

    #----------------------------------------------------------------------------
    # // STEP 4: Broadcast aggregate sum_of_sqrs to all clients for apply scaling
    #---------------------------------------------------------------------------- 
    replies = query.send(
        config={"stage": "apply_scaling"},
        arrays={
            "STDS": aggregate_results["STDS"],
            "SELECT": aggregate_results["SELECT"],
            "REMOVE": aggregate_results["REMOVE"],
            "VARIANCES": aggregate_results["VARIANCES"],
        },
    )

    tabdata_scaled_shapes = []
    for reply in replies:
        tabdata_scaled_shape = reply.content["arrays"]["tabdata_scaled_shape"].numpy()
        tabdata_scaled_shapes.append(tabdata_scaled_shape)
    print("tabdata_scaled_shapes:", tabdata_scaled_shapes)

    #------------------------------------------------------------------------------
    # // STEP 5: Start power iteration; Server generates initial random H matrix
    #------------------------------------------------------------------------------
    print("Server initializes a random global H matrix .....")

    np.random.seed(rc.random_seed)
    H_global = np.random.randn(
            n_features,
            k        
    ).astype(np.float64)
    
    print(type(H_global))
    print("Initial H:", H_global.shape)
  
    # // Iterative federated H updates 
    for rnd in range(n_iter):
        print(f"\n========== Iteration {rnd+1} ==========")
        
        # Send current global H to every client
        replies = query.send(
            config={"stage": "iter"},
            arrays={"H_GLOBAL": H_global},
        )
        log(INFO, "Received %s results: updated H matrices", len(replies))
    
        H_list = []
        for reply in replies:
            H_local = reply.content["arrays"]["H_LOCAL"].numpy()
            print("Received H_LOCAL:", H_local.shape)
            H_list.append(H_local)
        print("H_list length:", len(H_list))

        # // Aggregate local H matrices received from all clients
        stage, H_global = aggregator.aggregate_h(H_list) 
        print("Next stage:", stage)
        print("Aggregated H:", H_global.shape)

    #------------------------------
    # // STEP 6: Reduced covariance
    #------------------------------ 
    print(f"\n========== Iteration {rnd+1} ==========")

    replies = query.send(
        config={"stage": "reduced"},
        arrays={"H_GLOBAL": H_global},
    )
    
    # // Receive reduce covariance matrices
    reduced_list = []
    for i, reply in enumerate(replies):
        reduced = reply.content["arrays"]["REDUCED_COV"].numpy()

        print(f"Client {i} reduced covariance:", reduced.shape)

        reduced_list.append(reduced)

        #print("Finished.")

    # // Add up the reduced covariance matrices element-wise and compute a SVD
    u_global = aggregator.aggregate_randomized(reduced_list)

    print("U global shape:", u_global.shape)
    #print(u_global[:5, :5])
    
    print("Finished SVD; Broadcasting u to clients...")
    
    # // Send u_global result to all clients and wait for all client responses 
    current_vector = 0
    replies = query.send(
        config={"stage": "compute_final_h", "CURRENT_VECTOR": current_vector},
        arrays={"U_GLOBAL": u_global},
    )

    local_eigenvector_norm_list = []
    for reply in replies:
        local_eigenvector_norm = reply.content["arrays"]["LOCAL_EIGENVECTOR_NORM"].numpy()
        print("Received LOCAL_EIGENVECTOR_NORM:", local_eigenvector_norm.shape)
        local_eigenvector_norm_list.append(local_eigenvector_norm)
    print("local_eigenvector_norm_list length:", len(local_eigenvector_norm_list))
    
    #-----------------------------------------
    # // STEP 7: Starts Gram-Schmidt Algorithm 
    #-----------------------------------------
    
    #----------------------------------------
    # // Perform aggregarte eigenvector norms
    #----------------------------------------  
    #current_vector = 0
    orthonormalisation_done = False

    global_eigenvector_norm, orthonormalisation_done = aggregator.aggregate_eigenvector_norms(local_eigenvector_norm_list)
    
    while not orthonormalisation_done:
        stage = "compute_local_conorm"
        print("Processing vector:", current_vector)
        
        replies = query.send(
            config={"stage": stage, "CURRENT_VECTOR": current_vector},
            arrays={"GLOBAL_EIGENVECTOR_NORM": global_eigenvector_norm},
        )
        
        local_conorms_list = []
        for reply in replies:
            local_conorms = reply.content["arrays"]["LOCAL_CONORMS"].numpy()
            print("Received LOCAL_CONORMS:", local_conorms.shape)
            local_conorms_list.append(local_conorms)

        print("local_conorms_list length:", len(local_conorms_list))

        #------------------------------------
        # // Perform aggregarte local_conorms 
        #------------------------------------
        global_conorms = aggregator.aggregate_conorms(local_conorms_list)
        #current_vector = current_vector + 1
        
        # // Send global_conorms to all clients and wait for all client responses
        replies = query.send(
            config={"stage": "compute_local_norm", "CURRENT_VECTOR": current_vector},
            arrays={"GLOBAL_CONORMS": global_conorms},
        )

        local_eigenvector_norm_list = []
        for reply in replies:
            local_eigenvector_norm = reply.content["arrays"]["LOCAL_ORTHOGONALISE"].numpy()
            #local_eigenvector_norm = arrays["LOCAL_ORTHOGONALISE"].numpy()      
            #orthonormalisation_done = arrays["ORTHONORMALISATION_DONE"].numpy()      

            print("Received LOCAL_ORTHOGONALISE:", local_eigenvector_norm.shape)
            #print(""Received ORTHONORMALISATION_DONE:", orthonormalisation_done)

            local_eigenvector_norm_list.append(local_eigenvector_norm)
        
        print("local_eigenvector_norm_list length:", len(local_eigenvector_norm_list))
        
        #---------------------------------
        # // Perform aggregate local norms
        #--------------------------------- 
        global_eigenvector_norm, orthonormalisation_done = aggregator.aggregate_eigenvector_norms(local_eigenvector_norm_list)

        current_vector += 1

        print("Next current_vector:", current_vector)
        if current_vector >= k:
            orthonormalisation_done = True
            print("All eigenvectors processed.")
            print("current_vector:", current_vector, "k:", k)
        else:
            orthonormalisation_done = False
            print("More eigenvectors remain.")

    stage = "normalise_g_upgate_h"
            
    replies = query.send(
        config={"stage": stage},
        arrays={"GLOBAL_EIGENVECTOR_NORM": global_eigenvector_norm},
    )

    H_list = []
    for reply in replies:
        h_local = reply.content["arrays"]["H_LOCAL"].numpy()
        #print("Received LOCAL_ORTHOGONALISE:", local_eigenvector_norm.shape)
        H_list.append(h_local)
    print("h_local_list length:", len(H_list))
            
    #------------------------------------------------
    # // STEP 8: Perform aggregate local h and finish
    #------------------------------------------------
    global_H_matrix = aggregator.aggregate_h2(H_list)
            
    replies = query.send(
        config={"stage": "get_h_and_compute_projections"},
        arrays={"H_GLOBAL": global_H_matrix},
    )

    projections_list = []
    for reply in replies:
        projections = reply.content["arrays"]["PROJECTIONS"].numpy()
        #print("Received LOCAL_ORTHOGONALISE:", local_eigenvector_norm.shape)
        projections_list.append(projections)
        print("projections_list length:", len(projections_list))
    data_print(projections_list)
     
    #-------------------------------------
    # // STEP 9: Perform share projections
    #-------------------------------------
    final = aggregator.redistribute_projections(projections_list)
            
    replies = query.send(
        config={"stage": "share_projections"},
        arrays={"PROJECTIONS": final["PROJECTIONS"]},
    )
    
    print("NUMBER OF REPLIES:", len(replies))
    for i, reply in enumerate(replies):
        print(f"REPLY {i}:")
        data_print(reply)
        data_print("CONTENT:", reply.content)
    
    finished_clients = 0
    for reply in replies:
        if "metrics" in reply.content:
            if reply.content["metrics"].get("FINISHED") == 1.0:
                finished_clients +=1
    
    if finished_clients == expected_clients:
       stage = "terminal"
       print("COMPLETED")
    else:
        print(
            f"ERROR: {finished_clients}/{expected_clients} "
            "clients reported FINISHED"
    )


def wait_for_exactly_n_clients(grid: Grid, expected_clients: int) -> list[int]:
    """Wait until all expected sites are connected; never sample clients."""
    node_ids: list[int] = []
    while len(node_ids) < expected_clients:
        node_ids = list(grid.get_node_ids())
        if len(node_ids) < expected_clients:
            log(
                INFO,
                "Waiting for clients: %s/%s connected",
                len(node_ids),
                expected_clients,
            )
            time.sleep(2)

    if len(node_ids) != expected_clients:
        raise RuntimeError(
            f"Expected exactly {expected_clients} clients, "
            f"but found {len(node_ids)}"
        )
    log(INFO, "All %s expected clients are connected", expected_clients)
    return node_ids


def require_successful_replies(
    replies: Iterable[Message],
    expected_clients: int,
    stage: str,
) -> None:
    """Fail immediately if any required client reply is absent or erroneous."""
    replies = list(replies)
    errors = sum(reply.has_error() for reply in replies)
    successes = len(replies) - errors
    if successes != expected_clients:
        raise RuntimeError(
            f"Stage '{stage}' received {successes}/{expected_clients} "
            f"successful replies ({errors} errors)"
        )


def validate_feature_alignment(
    replies: Iterable[Message],
    expected_clients: int,
) -> int:
    """Verify identical feature count, IDs, and ordering at every client."""
    hashes: list[str] = []
    feature_counts: list[int] = []

    for reply in replies:
        metadata = reply.content["metadata"]
        hashes.append(str(metadata["feature_hash"]))
        feature_counts.append(int(metadata["n_features"]))

    if len(hashes) != expected_clients:
        raise RuntimeError(
            f"Feature validation received {len(hashes)}/{expected_clients} clients"
        )
    if len(set(feature_counts)) != 1:
        raise ValueError(
            f"Clients contain different feature counts: {feature_counts}"
        )
    if len(set(hashes)) != 1:
        raise ValueError("Feature IDs or their order differ between clients")

    n_features = feature_counts[0]
    print(
        f"Feature alignment validated: {n_features} identical ordered features"
    )
    return n_features 
