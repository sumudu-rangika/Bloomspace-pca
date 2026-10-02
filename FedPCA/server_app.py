# server_app.py

import random
import time
from collections.abc import Iterable
from logging import INFO
import numpy as np
from flwr.app import Context, Message, MessageType, RecordDict, ConfigRecord, ArrayRecord
from flwr.common.logger import log
from flwr.common import Array
from flwr.serverapp import Grid, ServerApp
from .grid_utils import broadcast_all
from .FC_Federated_PCA import FCFederatedPCA
from .Aggregator_FC_Federated_PCA import AggregatorFCFederatedPCA

app = ServerApp()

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

    # from .debug_utils import server_settrace
    # server_settrace()

    print("👋 Hello from the ServerApp! Server Started..........")

    expected_clients = int(context.run_config["expected-clients"])
    #centering_tolerance = float(context.run_config["centering-tolerance"])
    k = int(context.run_config["num_components"])
    n_iter = int(context.run_config["n_iter"])
    random_seed = int(context.run_config["random-seed"])
    #h_tolerance = float(context.run_config["h-orthonormality-tolerance"])

    if expected_clients < 2 :
        raise ValueError("expected-clients must be >= 2 ")
    if n_iter <= 0:
        raise ValueError("num-pre-iterations must be > 0")

    all_node_ids = wait_for_exactly_n_clients(grid, expected_clients)

    aggregator = AggregatorFCFederatedPCA(k=k, n_iter=n_iter)
    np.random.seed(42)

    #------------------------------------------------------------------------
    # // STEP 1: Feature validation (every site must share the same features)
    #------------------------------------------------------------------------
    # Send an initialisation message to every client requesting information about the features for validation across all clients
    messages = []
    for node_id in all_node_ids:
            msg = Message(
                    content = RecordDict({
                        "config": ConfigRecord({
                            "stage": "check_row_names",
                            "k": k,
                            "n_iter": n_iter,
                        }),
                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
            )
            messages.append(msg)

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
    )

    n_features = validate_feature_alignment(replies, expected_clients)
    total_samples = 0
    #nans = []
    for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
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
    messages = []
    for node_id in all_node_ids:
            msg = Message(
                    content = RecordDict({
                        "config": ConfigRecord({
                            "stage": "compute_means"
                        }),
                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
            )

            messages.append(msg)

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="compute_means",
    )

    local_sums = []
    for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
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
    messages = []
    for node_id in all_node_ids:
        messages.append(
                    Message(
                        content=RecordDict({
                            "config": ConfigRecord({
                            "stage": "compute_std"
                        }),

                        "arrays": ArrayRecord({
                            "GLOBAL_MEAN": Array(
                                aggregate_sum.astype(np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="compute_std",
    )

    sum_of_sqrs = []
    for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
            sum_of_sqr = reply.content["arrays"]["sum_of_sqrs"].numpy()  
            sum_of_sqrs.append(sum_of_sqr)
    print("sum of sqrs from clients:", sum_of_sqrs)

    aggregate_results = aggregator.compute_std(sum_of_sqrs)

    #----------------------------------------------------------------------------
    # // STEP 4: Broadcast aggregate sum_of_sqrs to all clients for apply scaling
    #---------------------------------------------------------------------------- 
    messages = []
    for node_id in all_node_ids:
        messages.append(
                    Message(
                        content=RecordDict({
                            "config": ConfigRecord({
                            "stage": "apply_scaling"
                        }),

                        "arrays": ArrayRecord({
                            "STDS": Array(np.asarray(aggregate_results["STDS"], dtype=np.float64)),
                            "SELECT": Array(np.asarray(aggregate_results["SELECT"], dtype=np.float64)),       
                            "REMOVE": Array(np.asarray(aggregate_results["REMOVE"], dtype=np.float64)),
                            "VARIANCES": Array(np.asarray(aggregate_results["VARIANCES"], dtype=np.float64)),
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="broadcast_mean",
    )

    tabdata_scaled_shapes = []
    for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
            tabdata_scaled_shape = reply.content["arrays"]["tabdata_scaled_shape"].numpy()
            tabdata_scaled_shapes.append(tabdata_scaled_shape)
    print("tabdata_scaled_shapes:", tabdata_scaled_shapes)

    #------------------------------------------------------------------------------
    # // STEP 5: Start power iteration; Server generates initial random H matrix
    #------------------------------------------------------------------------------
    print("Server initializes a random global H matrix .....")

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
        messages = []
        for node_id in all_node_ids:
            msg = Message(
                    content = RecordDict({
                        "config": ConfigRecord({
                            "stage": "iter"
                        }),
                   
                        "arrays": ArrayRecord({
                            "H_GLOBAL": Array(
                                H_global.astype(np.float64)
                             )           
                        }),
                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
            )

            messages.append(msg)
    
        # // Send messages (random H) and wait for all clients to send results (updated H)
        replies = grid.send_and_receive(messages)
        require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
        )
        log(INFO, "Received %s/%s results: updated H matrices", len(replies), len(messages))
    
        H_list = []
        for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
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

    messages = []

    for node_id in all_node_ids:
        messages.append(
                Message(
                    content=RecordDict({
                        "config": ConfigRecord({
                            "stage": "reduced"
                        }),

                        "arrays": ArrayRecord({
                            "H_GLOBAL": Array(
                                H_global.astype(np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
    )
    
    # // Receive reduce covariance matrices
    reduced_list = []
    for i, reply in enumerate(replies):
        if not reply.has_content():
            raise RuntimeError(
                    f"Client {i} returned no content."
            )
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
    messages = []

    for node_id in all_node_ids:
        messages.append(
                Message(
                    content=RecordDict({
                        "config": ConfigRecord({
                            "stage": "compute_final_h",
                            "CURRENT_VECTOR": current_vector
                        }),

                        "arrays": ArrayRecord({
                            "U_GLOBAL": Array(
                                u_global.astype(np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )
    
    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
    )

    local_eigenvector_norm_list = []
    for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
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
        
        messages = []

        for node_id in all_node_ids:
           messages.append(
                Message(
                    content=RecordDict({
                        "config": ConfigRecord({
                            #"ORTHONORMALISATION_DONE": orthonormalisation_done,
                            "CURRENT_VECTOR": current_vector,
                            "stage": stage
                        }),

                        "arrays": ArrayRecord({
                            "GLOBAL_EIGENVECTOR_NORM": Array(
                                np.asarray(global_eigenvector_norm, dtype=np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )    
        replies = grid.send_and_receive(messages)  
        require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
        )
        
        local_conorms_list = []
        for reply in replies:
            if not reply.has_content():
               raise RuntimeError("Client returned no content.")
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
        messages = []

        for node_id in all_node_ids:
            messages.append(
                Message(
                   content=RecordDict({
                       "config": ConfigRecord({
                            "stage": "compute_local_norm",
                            "CURRENT_VECTOR": current_vector
                        }),

                        "arrays": ArrayRecord({
                            "GLOBAL_CONORMS": Array(
                                np.asarray(global_conorms, dtype=np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )

        replies = grid.send_and_receive(messages)
        require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
        )

        local_eigenvector_norm_list = []
        for reply in replies:
            if not reply.has_content():
                raise RuntimeError("Client returned no content.")
            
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
            
    messages = []
    for node_id in all_node_ids:
        messages.append(
                Message(
                    content=RecordDict({
                        "config": ConfigRecord({
                            "stage": stage
                        }),

                        "arrays": ArrayRecord({
                            "GLOBAL_EIGENVECTOR_NORM": Array(
                                np.asarray(global_eigenvector_norm, dtype=np.float64) 
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )

            )
    

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
    )

    H_list = []
    for reply in replies:
            if not reply.has_content():
               raise RuntimeError("Client returned no content.")
            h_local = reply.content["arrays"]["H_LOCAL"].numpy()
            #print("Received LOCAL_ORTHOGONALISE:", local_eigenvector_norm.shape)
            H_list.append(h_local)
    print("h_local_list length:", len(H_list))
            
    #------------------------------------------------
    # // STEP 8: Perform aggregate local h and finish
    #------------------------------------------------
    global_H_matrix =  aggregator.aggregate_h2(H_list)
            
    messages = []
    for node_id in all_node_ids:
        messages.append(
                    Message(
                        content=RecordDict({
                            "config": ConfigRecord({
                            "stage": "get_h_and_compute_projections"
                        }),

                        "arrays": ArrayRecord({
                            "H_GLOBAL": Array(
                                global_H_matrix.astype(np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="check_row_names",
    )

    projections_list = []
    for reply in replies:
        if not reply.has_content():
                    raise RuntimeError("Client returned no content.")
        projections = reply.content["arrays"]["PROJECTIONS"].numpy()
        #print("Received LOCAL_ORTHOGONALISE:", local_eigenvector_norm.shape)
        projections_list.append(projections)
        print("projections_list length:", len(projections_list))
    print(projections_list)
     
    #-------------------------------------
    # // STEP 9: Perform share projections
    #-------------------------------------
    final = aggregator.redistribute_projections(projections_list)
            
    messages = []
    for node_id in all_node_ids:
        messages.append(
                    Message(
                        content=RecordDict({
                            "config": ConfigRecord({
                            "stage": "share_projections"
                        }),

                        "arrays": ArrayRecord({
                            "PROJECTIONS": Array(
                                final["PROJECTIONS"].astype(np.float64)
                            )
                        }),

                    }),
                    message_type=MessageType.QUERY,
                    dst_node_id=node_id,
                )
            )

    replies = grid.send_and_receive(messages)
    require_successful_replies(
        replies,
        expected_clients,
        stage="share_projections",
    )
    
    print("NUMBER OF REPLIES:", len(replies))
    for i, reply in enumerate(replies):
        print(f"REPLY {i}:")
        print(reply)
        print("CONTENT:", reply.content)
    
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
