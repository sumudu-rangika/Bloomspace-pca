# server_app.py

import time
from collections import UserDict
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

from .grid_utils import Broadcast
from .FC_Federated_PCA import FCFederatedPCA
from .Aggregator_FC_Federated_PCA import AggregatorFCFederatedPCA
from .utils import data_print
from .secagg import SecureSum

app = ServerApp()

class RunConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(
        extra="ignore",
        alias_generator=lambda s: s.replace("_", "-"),
        populate_by_name=True,
    )

    expected_clients: int = pydantic.Field(ge=2)
    num_components: int = pydantic.Field(gt=0)
    n_iter: int = pydantic.Field(gt=0)
    random_seed: int
    log_transform: bool = True
    experimental_block_krylov: bool = False
    share_pc_scores: bool = False
    pc_score_tolerance: float = pydantic.Field(default=1e-10, gt=0.0)
    g_orthonormality_tolerance: float = pydantic.Field(
        default=1e-8,
        gt=0.0,
    )
    svd_residual_tolerance: float = pydantic.Field(default=1e-3, gt=0.0)

    # centering_tolerance: float
    # h_orthonormality_tolerance: float

    secagg_mode: str
    secagg_clipping_range_mean: float
    secagg_clipping_range_var: float
    secagg_clipping_range_power: float
    secagg_clipping_range_redcov: float
    secagg_clipping_range_gram_schmidt: float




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
    k = rc.num_components

    # TODO: this all_node_ids looks problematic (not anyone can be part of federation rounds)
    all_node_ids = wait_for_exactly_n_clients(grid, rc.expected_clients)
    broadcast = Broadcast(grid, all_node_ids)
    aggregate = SecureSum(broadcast, mode=rc.secagg_mode)
    print(f"[server] secure aggregation: mode={rc.secagg_mode!r}")

    aggregator = AggregatorFCFederatedPCA(
        k=k,
        n_iter=rc.n_iter,
        random_seed=rc.random_seed,
    )
    if rc.experimental_block_krylov:
        from .block_krylov import ReorthogonalizedHistory
        aggregator.krylov_history = ReorthogonalizedHistory(k)
    print(f"EXPERIMENTAL BLOCK KRYLOV: {rc.experimental_block_krylov}", flush=True)

    #------------------------------------------------------------------------
    # // STEP 1: Feature validation (every site must share the same features)
    #------------------------------------------------------------------------
    # Send an initialisation message to every client requesting information about the features for validation across all clients
    replies = broadcast.send(
        "pca::check_row_names",
        config={
            "k": k,
            "n_iter": rc.n_iter,
            "random_seed": rc.random_seed,
            "log_transform": rc.log_transform,
            "experimental_block_krylov": rc.experimental_block_krylov,
        },
    )

    n_features = validate_feature_alignment(replies, rc.expected_clients)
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
    mean_stats = aggregate(
        "pca::compute_means",
        clipping_range=rc.secagg_clipping_range_mean,
    )
    if not isinstance(mean_stats, dict):
        raise RuntimeError(
            "Mean aggregation must return LOCAL_SUMS and VALID_COUNTS"
        )
    global_mean = aggregator.compute_means(
        mean_stats["LOCAL_SUMS"],
        mean_stats["VALID_COUNTS"],
    )["MEANS"]

    log(
        INFO,
        "Global mean computed: shape=%s, min=%.6g, max=%.6g",
        global_mean.shape,
        float(np.min(global_mean)),
        float(np.max(global_mean)),
    )

    #------------------------------------------------------------------------------
    # // STEP 3: Broadcast aggregate sums and Federated global variance calculation
    #------------------------------------------------------------------------------
    sqrs_sums = aggregate(
        "pca::compute_std",
        arrays={"GLOBAL_MEAN": global_mean},
        clipping_range=rc.secagg_clipping_range_var,
    )
    aggregate_results = aggregator.compute_std(sqrs_sums)
    total_sum_squares = float(
        np.asarray(
            aggregate_results.pop("TOTAL_SUM_SQUARES"),
            dtype=np.float64,
        ).reshape(-1)[0]
    )
    if not np.isfinite(total_sum_squares) or total_sum_squares <= 0.0:
        raise RuntimeError(
            f"Invalid global total sum of squares: {total_sum_squares}"
        )

    #----------------------------------------------------------------------------
    # // STEP 4: Broadcast aggregate sum_of_sqrs to all clients for apply scaling
    #---------------------------------------------------------------------------- 
    replies = broadcast.send(
        "pca::apply_scaling",
        arrays=aggregate_results,
    )

    tabdata_scaled_shapes: list[tuple[int, int]] = []
    for reply in replies:
        shape = np.asarray(
            reply.content["arrays"]["tabdata_scaled_shape"].numpy(),
            dtype=np.int64,
        ).reshape(-1)
        if shape.size != 2:
            raise RuntimeError(
                f"Client returned an invalid scaled-data shape: {shape}"
            )
        tabdata_scaled_shapes.append((int(shape[0]), int(shape[1])))
    print("tabdata_scaled_shapes:", tabdata_scaled_shapes)

    scaled_feature_counts = {shape[0] for shape in tabdata_scaled_shapes}
    if len(scaled_feature_counts) != 1:
        raise RuntimeError(
            "Clients retained different feature counts after preprocessing: "
            f"{tabdata_scaled_shapes}"
        )
    n_features = scaled_feature_counts.pop()
    if n_features < k:
        raise ValueError(
            f"Only {n_features} variable features remain, fewer than k={k}"
        )
    log(
        INFO,
        "Preprocessing retained %s globally aligned variable features",
        n_features,
    )

    #------------------------------------------------------------------------------
    # // STEP 5: Start power iteration; Server generates initial random H matrix
    #------------------------------------------------------------------------------
    print("Server initializes a random global H matrix .....")

    rng = np.random.default_rng(rc.random_seed)
    H_global = rng.standard_normal((n_features, k))
    
    print(type(H_global))
    print("Initial H:", H_global.shape)
  
    # // Iterative federated H updates 
    for rnd in range(rc.n_iter):
        print(f"\n========== Iteration {rnd+1} ==========")
        # Send current global H to every client
        h_sum = aggregate(
            "pca::iter",
            arrays={"H_GLOBAL": H_global},
            clipping_range=rc.secagg_clipping_range_power,
        )
        # // Aggregate local H matrices received from all clients
        stage, H_global = aggregator.aggregate_h([h_sum])
        print("Next stage:", stage)
        print("Aggregated H:", H_global.shape)

    #------------------------------
    # // STEP 6: Reduced covariance
    #------------------------------ 
    print(f"\n========== Iteration {rnd+1} ==========")

    # // Receive reduce covariance matrices
    cov_sum = aggregate(
        "pca::reduced",
        arrays={"H_GLOBAL": H_global},
        clipping_range=rc.secagg_clipping_range_redcov,
    )
    # // Add up the reduced covariance matrices element-wise and compute a SVD
    u_global = aggregator.aggregate_randomized([cov_sum])

    print("U global shape:", u_global.shape)
    #print(u_global[:5, :5])
    
    print("Finished SVD; Broadcasting u to clients...")
    
    # // Send u_global result to all clients and wait for all client responses 
    #-----------------------------------------
    # // STEP 7: Starts Gram-Schmidt Algorithm 
    #-----------------------------------------
    
    # Project the reduced left singular vectors back into each client's
    # sample space. The clients return their contributions to ||g_0||^2.
    norm_sum = aggregate(
        "pca::compute_final_h",
        arrays={"U_GLOBAL": u_global},
        config={"CURRENT_VECTOR": 0},
        clipping_range=rc.secagg_clipping_range_gram_schmidt,
    )

    singular_values: list[float] = []
    for current_vector in range(k):
        global_norm, _ = aggregator.aggregate_eigenvector_norms([norm_sum])
        singular_values.append(global_norm)
        print(
            f"Gram-Schmidt column {current_vector + 1}/{k}: "
            f"global norm={global_norm:.12g}"
        )

        # Every client divides its local block by the same global norm.
        broadcast.send(
            "pca::normalise_g_column",
            arrays={
                "GLOBAL_EIGENVECTOR_NORM": np.asarray(
                    [global_norm],
                    dtype=np.float64,
                )
            },
            config={"CURRENT_VECTOR": current_vector},
        )

        next_vector = current_vector + 1
        if next_vector >= k:
            break

        # Sum Q_s.T @ g_s across clients, subtract the resulting global
        # projection locally, and aggregate the next squared norm.
        conorm_sum = aggregate(
            "pca::compute_local_conorm",
            config={"CURRENT_VECTOR": next_vector},
            clipping_range=rc.secagg_clipping_range_gram_schmidt,
        )
        global_conorms = aggregator.aggregate_conorms([conorm_sum])
        norm_sum = aggregate(
            "pca::compute_local_norm",
            arrays={"GLOBAL_CONORMS": global_conorms},
            config={"CURRENT_VECTOR": next_vector},
            clipping_range=rc.secagg_clipping_range_gram_schmidt,
        )

    if len(singular_values) != k:
        raise RuntimeError(
            f"Expected {k} singular values, obtained {len(singular_values)}"
        )

    final_stats = aggregate(
        "pca::finalise_g_update_h",
        arrays={
            "SINGULAR_VALUES": np.asarray(
                singular_values,
                dtype=np.float64,
            )
        },
        clipping_range=rc.secagg_clipping_range_power,
    )

    if not isinstance(final_stats, dict):
        raise RuntimeError(
            "Final Gram-Schmidt aggregation must return H_LOCAL and LOCAL_G_GRAM"
        )

    global_g_gram = np.asarray(
        final_stats["LOCAL_G_GRAM"],
        dtype=np.float64,
    )
    expected_identity = np.eye(k, dtype=np.float64)
    g_orthonormality_error = float(
        np.linalg.norm(global_g_gram - expected_identity)
    )
    print(
        "Global G orthonormality error: "
        f"{g_orthonormality_error:.6e}"
    )
    if g_orthonormality_error > rc.g_orthonormality_tolerance:
        raise RuntimeError(
            "Distributed Gram-Schmidt failed: "
            f"||sum_s(G_s.T @ G_s) - I||={g_orthonormality_error:.6e}, "
            f"tolerance={rc.g_orthonormality_tolerance:.6e}"
        )

    #------------------------------------------------
    # // STEP 8: Perform aggregate local h and finish
    #------------------------------------------------
    global_H_matrix = aggregator.aggregate_h2([final_stats["H_LOCAL"]])

    # ------------------------------------------------------------------
    # Final Rayleigh-Ritz refinement in the orthonormal H subspace.
    # Each client keeps Z_s = A_s.T @ H locally and contributes only the
    # small k-by-k matrix Z_s.T @ Z_s to the secure sum.
    # ------------------------------------------------------------------
    global_ritz_gram = aggregate(
        "pca::compute_ritz_gram",
        arrays={"H_GLOBAL": global_H_matrix},
        clipping_range=rc.secagg_clipping_range_redcov,
    )
    if isinstance(global_ritz_gram, dict):
        raise RuntimeError(
            "Rayleigh-Ritz aggregation must return one k-by-k matrix"
        )

    ritz_rotation, refined_singular_values = (
        aggregator.compute_ritz_rotation(global_ritz_gram)
    )
    global_H_matrix = global_H_matrix @ ritz_rotation
    print(
        "Rayleigh-Ritz singular values: "
        f"{refined_singular_values}"
    )

    refined_stats = aggregate(
        "pca::apply_ritz_rotation",
        arrays={
            "RITZ_ROTATION": ritz_rotation,
            "SINGULAR_VALUES": refined_singular_values,
        },
        clipping_range=rc.secagg_clipping_range_power,
    )
    if not isinstance(refined_stats, dict):
        raise RuntimeError(
            "Rayleigh-Ritz finalization must return H_LOCAL and LOCAL_G_GRAM"
        )

    refined_g_gram = np.asarray(
        refined_stats["LOCAL_G_GRAM"],
        dtype=np.float64,
    )
    refined_g_error = float(
        np.linalg.norm(refined_g_gram - expected_identity)
    )
    print(
        "Refined global G orthonormality error: "
        f"{refined_g_error:.6e}"
    )
    if refined_g_error > rc.g_orthonormality_tolerance:
        raise RuntimeError(
            "Rayleigh-Ritz G normalization failed: "
            f"||sum_s(G_s.T @ G_s) - I||={refined_g_error:.6e}, "
            f"tolerance={rc.g_orthonormality_tolerance:.6e}"
        )

    reconstructed_h = np.asarray(
        refined_stats["H_LOCAL"],
        dtype=np.float64,
    )
    target_h = global_H_matrix * refined_singular_values.reshape(1, -1)
    residual_denominator = max(
        float(np.linalg.norm(target_h)),
        np.finfo(np.float64).eps,
    )
    svd_residual = float(
        np.linalg.norm(reconstructed_h - target_h)
        / residual_denominator
    )
    print(
        "Final relative SVD residual ||A G - H Sigma|| / ||H Sigma||: "
        f"{svd_residual:.6e}"
    )
    if svd_residual > rc.svd_residual_tolerance:
        raise RuntimeError(
            "Randomized SVD subspace has not sufficiently converged: "
            f"residual={svd_residual:.6e}, "
            f"tolerance={rc.svd_residual_tolerance:.6e}"
        )
            
    replies = broadcast.send(
        "pca::get_h_and_compute_projections",
        arrays={
            "H_GLOBAL": global_H_matrix,
            "TOTAL_SUM_SQUARES": np.asarray(
                [total_sum_squares],
                dtype=np.float64,
            ),
        },
        config={
            "TOTAL_SAMPLES": int(total_samples),
            "SHARE_PC_SCORES": rc.share_pc_scores,
        },
    )

    score_errors = []
    for reply in replies:
        if "metrics" not in reply.content:
            raise RuntimeError("Client did not return PC-score validation metrics")
        score_errors.append(
            float(reply.content["metrics"]["PC_SCORE_RELATIVE_ERROR"])
        )

    maximum_score_error = max(score_errors)
    print(
        "Maximum local PC-score consistency error: "
        f"{maximum_score_error:.6e}"
    )
    if maximum_score_error > rc.pc_score_tolerance:
        raise RuntimeError(
            "Final singular triplets are not sufficiently converged: "
            f"maximum local score error={maximum_score_error:.6e}, "
            f"tolerance={rc.pc_score_tolerance:.6e}"
        )

    if rc.share_pc_scores:
        score_list = []
        pooled_sample_ids: list[str] = []
        for reply in replies:
            score_list.append(
                reply.content["arrays"]["PC_SCORES"].numpy()
            )
            pooled_sample_ids.extend(
                str(sample_id)
                for sample_id in reply.content["config"]["SAMPLE_IDS"]
            )

        if len(set(pooled_sample_ids)) != len(pooled_sample_ids):
            raise RuntimeError(
                "Sample IDs must be unique when pooling PC scores"
            )

        final = aggregator.pool_pc_scores(score_list)
        print(
            "Explicitly sharing pooled PC scores: "
            f"shape={final['PC_SCORES'].shape}"
        )
        replies = broadcast.send(
            "pca::share_pc_scores",
            arrays={"PC_SCORES": final["PC_SCORES"]},
            config={"SAMPLE_IDS": pooled_sample_ids},
        )
    else:
        print("Local PC scores remain at their originating clients")
    
    finished_clients = 0
    for reply in replies:
        if "metrics" in reply.content:
            if reply.content["metrics"].get("FINISHED") == 1.0:
                finished_clients +=1
    
    if finished_clients == rc.expected_clients:
        stage = "terminal"
        print("COMPLETED")
    else:
        raise RuntimeError(
            f"Only {finished_clients}/{rc.expected_clients} "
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
    partition_ids: list[int] = []

    for reply in replies:
        metadata = reply.content["metadata"]
        hashes.append(str(metadata["feature_hash"]))
        feature_counts.append(int(metadata["n_features"]))
        try:
            partition_ids.append(
                int(reply.content["config"]["_partition_id"])
            )
        except KeyError as exc:
            raise RuntimeError(
                "Feature-validation reply is missing _partition_id"
            ) from exc

    if len(hashes) != expected_clients:
        raise RuntimeError(
            f"Feature validation received {len(hashes)}/{expected_clients} clients"
        )
    if len(set(partition_ids)) != expected_clients:
        raise RuntimeError(
            "Expected unique client partition IDs, received "
            f"{partition_ids}. Client state may be shared between SuperNodes."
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
